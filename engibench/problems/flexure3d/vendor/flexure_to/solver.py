"""Forward solve and the pyadjoint gradient (Q1P0 + Schur).

The hard-won numerics are settled empirically, not re-derived: the mixed Q1P0
residual, ``material.constitutive``, the ``schur_u`` block-Schur preset
(``--disp-pc gamg``) and the ``reset_cache`` fix each cost a run or more to get
right, and each is here in the form that converged.

One cycle's forward is *taped live* every cycle and only ``.derivative()`` is
called — exactly the path the n=4 gradient validation exercised. Both
alternatives (tape once then ``jhat(rho_value)``, or leave pyadjoint's
per-solver caches in place) diverged, which is why only the live-tape path is
implemented.

With ``Config.load_ramp == "adaptive"`` the forward is *two-pass* :
an untaped adaptive probe discovers the load schedule for this design, then the
tape replays that fixed schedule, so the adjoint is valid. A probe that cannot
reach the full load raises :class:`RampFailure`, which the loop rescues
design-only.

Interface
---------
``build_motions`` / ``Motion`` / ``solid_reference`` / ``record`` / ``gradient``.
``record`` writes the filtered+projected density into the control, runs the
probe, tapes all configured motions on the schedule it found, and returns a
:class:`Record` carrying the objective and constraint
:class:`ReducedFunctional`s, the per-motion ``alpha``, the schedules and the
filter derivative for the chain rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from . import material, optimizer
from .config import MOTIONS, TRANSLATIONS, Config


def solver_parameters(config: Config):
    """The ``schur_u --disp-pc gamg`` preset for the Q1P0 mixed problem.

    Field 0 is the element-local DG0 pressure (Jacobi), field 1 the CG1
    displacement / Schur complement (``displacement_pc``, default gamg). A
    non-symmetric Newton Jacobian needs fgmres.
    """
    disp = {"ksp_type": "preonly", "pc_type": config.displacement_pc}
    if config.displacement_pc == "hypre":
        disp["pc_hypre_type"] = "boomeramg"
    return {
        "snes_type": "newtonls",
        "snes_rtol": config.newton_rtol,
        "snes_atol": 0.0,
        "snes_stol": 0.0,
        "snes_max_it": config.newton_max_it,
        "mat_type": "nest",
        "ksp_type": "fgmres",
        "ksp_rtol": config.linear_rtol,
        "ksp_max_it": config.linear_max_it,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "schur",
        "pc_fieldsplit_schur_fact_type": config.schur_fact,
        "pc_fieldsplit_schur_precondition": config.schur_precond,
        "fieldsplit_0_": {"ksp_type": "preonly", "pc_type": "jacobi"},
        "fieldsplit_1_": disp,
    }


def motion_load(config: Config, name, cycle=None):
    """Prescribed amplitude of a motion: mm for translations, rad for rotations.

    A translation may override its amplitude per motion
    (``Config.translation_load_by_motion``) and/or ramp it across
    cycles (``Config.translation_load_ramp``). With
    ``cycle=None`` the *full* (target) amplitude is returned — what the solid
    reference and the stiffness scaling use. With a cycle, a ramped motion
    returns that cycle's prescribed amplitude. mutable ceiling is
    loop state and is passed explicitly through ``record(loads=...)``.
    """
    if name in TRANSLATIONS:
        if cycle is None:
            return config.translation_load_for(name)
        return config.translation_load_of_cycle(name, cycle)
    return config.rotation_load_rad


def motion_scale(config: Config, name):
    """Full-load amplitude of a motion (solid reference and stiffness scaling)."""
    return motion_load(config, name)


def motion_full_load(config: Config, name):
    """The motion's full target amplitude (the ceiling's upper bound)."""
    return config.motion_full_load(name)


class RampFailure(RuntimeError):
    """An untaped adaptive ramp could not reach its full load.

    Raised by :meth:`Motion.forward_adaptive` (through :func:`record`) so the
    loop can rescue the design. ``motion`` names the failing motion; ``frac`` is
    the largest load fraction reached (``0.0`` = the first increment failed);
    ``cause`` is the last solver exception whose halving did not recover.
    """

    def __init__(self, motion, frac, cause=None):
        detail = "" if cause is None else " (last: %s: %s)" % (
            type(cause).__name__, str(cause)[:160])
        super().__init__(
            "ramp did not reach full load on %r (reached frac=%.4g)%s"
            % (motion, frac, detail))
        self.motion = motion
        self.frac = float(frac)
        self.cause = cause


class Motion:
    """One prescribed motion: its own state, residual, SE form and solver.

    The rigid top-face kinematics are the Dirichlet data ``u = unit_expr * load``
    on ``W.sub(1)`` (the displacement block); the bottom face is encastred.
    """

    def __init__(self, config: Config, model, name):
        from firedrake import (DirichletBC, Function, Identity,
                               NonlinearVariationalProblem,
                               NonlinearVariationalSolver, TestFunctions,
                               assemble, det, diff, dot, dx, grad, inner,
                               split, sym, tr, transpose, variable)

        self.name = name
        self.config = config
        self.mesh = model.mesh
        self.W = model.W
        self.rho = model.rho

        self.w = Function(model.W, name="w_%s" % name)
        self.w_prev = Function(model.W, name="w_prev_%s" % name)
        p, u = split(self.w)
        q, v = TestFunctions(model.W)
        Id = Identity(3)

        dxm = dx(degree=config.quadrature_degree)
        self.dxm = dxm

        # geometric (large-strain kinematics) and material (the Yeoh
        # Ie**2/Ie**3 response) nonlinearity are two independent switches. The
        # isochoric strain energy is `psi_iso(Ie)`, with `Ie` the (finite or
        # small-strain) isochoric first-invariant gap and the response polynomial
        # set by the material switch; the momentum residual is its derivative
        # with respect to the strain measure. The two pure quadrants reduce
        # exactly to the linear and finite-strain limits the switches select:
        #   (geo on,  mat on ) -> the inherited finite-strain Yeoh
        #   (geo off, mat off) -> linear elasticity: psi_iso = C10 Ie with
        #                         Ie = 2|eps_dev|^2 gives C10*2|eps_dev|^2 =
        #                         mu |eps_dev|^2 (mu = 2 C10), with the same
        #                         bulk term and pressure constraint.
        C10, C20, C30, kappa = material.constitutive(config, self.rho)
        if not config.material_nonlinear:
            # Material nonlinearity off: keep only the first-order (C10) term of
            # the isochoric response; drop Ie**2 / Ie**3.
            C20 = 0.0
            C30 = 0.0

        def _psi_iso(Ie):
            return C10 * Ie + C20 * Ie ** 2 + C30 * Ie ** 3

        if config.geometric_nonlinear:
            # Large-strain kinematics: F = I + grad u, J = det F, isochoric split.
            F = variable(Id + grad(u))
            Jdet = det(F)
            C = dot(transpose(F), F)
            I1_bar = Jdet ** (-2.0 / 3.0) * tr(C)
            Ie = I1_bar - 3.0
            psi_iso = _psi_iso(Ie)
            psi_mech = psi_iso + p * (Jdet - 1.0)
            Pk = diff(psi_mech, F)
            self.R = (inner(Pk, grad(v))
                      + inner(Jdet - 1.0 - p / kappa, q)) * dxm
            self.SE = (psi_iso + 0.5 * kappa * (Jdet - 1.0) ** 2) * dxm
        else:
            # Small-strain kinematics: eps = sym(grad u); the isochoric invariant
            # gap is Ie = 2|eps_dev|^2 (its small-strain limit), the volumetric
            # strain is tr(eps), and the momentum stress is d(psi_iso)/d(eps).
            eps = variable(sym(grad(u)))
            tr_eps = tr(eps)
            eps_dev = eps - (tr_eps / 3.0) * Id
            Ie = 2.0 * inner(eps_dev, eps_dev)
            psi_iso = _psi_iso(Ie)
            psi_mech = psi_iso + p * tr_eps
            sig = diff(psi_mech, eps)
            self.R = (inner(sig, grad(v))
                      + inner(tr_eps - p / kappa, q)) * dxm
            self.SE = (psi_iso + 0.5 * kappa * tr_eps ** 2) * dxm
        self._assemble = assemble

        self.u_top = Function(model.V, name="u_top_%s" % name)
        self.u_top.assign(0.0)
        self.bcs = [
            DirichletBC(model.W.sub(1), (0.0, 0.0, 0.0), (model.bottom_id,)),
            DirichletBC(model.W.sub(1), self.u_top, (model.top_id,)),
        ]
        problem = NonlinearVariationalProblem(self.R, self.w, bcs=self.bcs)
        self.solver = NonlinearVariationalSolver(
            problem, solver_parameters=solver_parameters(config))

    def unit_expr(self):
        """Unit-magnitude rigid-face displacement (translation 1 mm, rotation 1 rad)."""
        from firedrake import SpatialCoordinate, as_vector

        X = SpatialCoordinate(self.mesh)
        a = X[0] - self.config.cube_size_mm / 2.0
        b = X[1] - self.config.cube_size_mm / 2.0
        c = X[2] - self.config.cube_size_mm / 2.0
        if self.name == "tx":
            return as_vector([-1.0, 0.0, 0.0])
        if self.name == "ty":
            return as_vector([0.0, -1.0, 0.0])
        if self.name == "tz":
            return as_vector([0.0, 0.0, -1.0])
        if self.name == "rx":
            return as_vector([0.0, -c, b])
        if self.name == "ry":
            return as_vector([c, 0.0, -a])
        if self.name == "rz":
            return as_vector([-b, a, 0.0])
        raise ValueError(self.name)

    def set_load(self, scale, frac):
        self.u_top.interpolate(self.unit_expr() * (scale * frac))

    def forward_schedule(self, scale, fracs):
        """Fixed schedule from a zero state; returns ``(assemble(SE), iters)``.

        ``fracs`` are the load fractions to step through (each in ``(0, 1]``).
        This is what the tape records: a fixed, design-independent sequence.
        The pyadjoint per-solver cache is reset **between increments** so every
        annotated solve builds a fresh ``forward_nlvs`` clone against the current
        tape — matching the untaped probe, which does a fresh unannotated solve
        per increment. Without it the first increment's clone is reused for the
        rest of the replay, the solve signature changes between records at
        increment granularity, and later annotated solves can hit the 0-iteration
        ``DIVERGED_LINEAR_SOLVE``. The recorded tape values are unchanged:
        ``_ad_annotate_solve`` rebinds ``solver._ad_solvers`` to a fresh dict,
        so each already-added block keeps the clone it was built with.
        """
        self.w.assign(0.0)
        self.w_prev.assign(0.0)
        iters = 0
        for frac in fracs:
            self.reset_cache()
            self.set_load(scale, frac)
            self.w.assign(self.w_prev)
            self.solver.solve()
            iters += int(self.solver.snes.getIterationNumber())
            self.w_prev.assign(self.w)
        return self._assemble(self.SE), iters

    def forward(self, scale, steps):
        """Fixed ``steps``-increment schedule (the solid reference and ``fixed``)."""
        return self.forward_schedule(
            scale, [k / float(steps) for k in range(1, steps + 1)])

    def forward_grid(self, scale, n_inc, stride):
        """Untaped solid sweep for the ``W0`` reference grid.

        One load continuation from 0 to ``scale`` in ``n_inc`` equal increments,
        recording the assembled strain energy every ``stride``-th increment —
        so a single sweep yields the reference at the ``n_inc/stride`` grid
        loads (``scale * k/stride`` for ``k = 1..``). The full solid cube's
        reference is a fixed solid solve (verified invariant to the step count),
        so the continuation reads the same value as a fresh solve at that load.
        Returns ``([(load, SE), ...], iters)``.
        """
        from firedrake.adjoint import stop_annotating

        with stop_annotating():
            self.w.assign(0.0)
            self.w_prev.assign(0.0)
            out = []
            iters = 0
            for i in range(1, int(n_inc) + 1):
                self.reset_cache()
                self.set_load(scale, i / float(n_inc))
                self.w.assign(self.w_prev)
                self.solver.solve()
                iters += int(self.solver.snes.getIterationNumber())
                self.w_prev.assign(self.w)
                if i % int(stride) == 0:
                    out.append((float(scale) * i / float(n_inc),
                                float(self._assemble(self.SE))))
            return out, iters

    def forward_adaptive(self, scale, dt0, dt_min, dt_max, grow):
        """Untaped adaptive ramp: walk ``0 -> scale``, halving on failure.

        Returns ``(fracs, SE, iters, response)``, where ``fracs`` are the load
        fractions that *solved* (so the taped replay can reuse them) and
        ``response`` is the **per-increment force response** — a list of
        ``(frac, W)`` pairs with the cumulative strain energy ``W`` assembled at
        each increment that solved. Its slope ``dW/d(scale*frac)`` is the
        reaction force at the driven face, so the curve is the force-displacement
        response of this motion for this design. Raises :class:`RampFailure` when
        an increment below ``dt_min`` still fails: the design cannot reach the full
        load and the loop must rescue it.

        Runs with annotation OFF (``stop_annotating``) — the probe is a lookahead
        and must never land on the tape. The per-increment ``SE`` assemblies are
        cheap scalar evaluations and add nothing to the tape, so capturing the
        response here cannot perturb the design gradient.
        """
        from firedrake.adjoint import stop_annotating

        with stop_annotating():
            self.w.assign(0.0)
            self.w_prev.assign(0.0)
            fracs = []
            response = []
            frac = 0.0
            dt = float(dt0)
            iters = 0
            last = None
            se = self._assemble(self.SE)
            while frac < 1.0 - 1e-12:
                target = min(frac + dt, 1.0)
                self.set_load(scale, target)
                self.w.assign(self.w_prev)
                try:
                    self.solver.solve()
                except Exception as exc:                             # noqa: BLE001
                    last = exc
                    dt *= 0.5
                    if dt < dt_min:
                        raise RampFailure(self.name, frac, last)
                    continue
                iters += int(self.solver.snes.getIterationNumber())
                self.w_prev.assign(self.w)
                frac = target
                fracs.append(frac)
                se = float(self._assemble(self.SE))
                response.append((frac, se))
                dt = min(dt * grow, dt_max)
            return fracs, se, iters, response

    def reset_cache(self):
        """fix: drop pyadjoint's per-solver caches between cycles.

        ``clear_tape()`` clears the tape blocks but leaves ``solver._ad_solvers``
        / ``_ad_adj_cache`` holding a clone built against a stale tape, which is
        what made the second annotated solve diverge.
        """
        try:
            self.solver._ad_solvers = {"forward_nlvs": None, "adjoint_lvs": None,
                                       "recompute_count": 0}
            self.solver._ad_adj_cache = {}
        except Exception:                                            # noqa: BLE001
            pass


def build_motions(config: Config, model) -> Dict[str, Motion]:
    """One independent :class:`Motion` per prescribed motion (all six)."""
    return {name: Motion(config, model, name) for name in MOTIONS}


# Ceiling for the resolution-aware solid reference : the inherited
# per-motion schedule doubles on a convergence failure up to this count. A
# generous ceiling (base 14 -> 28/56/112/224/448) so a coarser-than-needed
# inherited schedule can never kill a run at startup.
REFERENCE_MAX_STEPS = 448


def _reference_forward(motion, scale, steps):
    """One unannotated solid-reference solve at a fixed step count.

    Returns a small record so :func:`_cascade_reference` can report every W0 it
    saw, including the step counts that did not converge.
    """
    import time

    motion.reset_cache()
    t = time.time()
    try:
        W, iters = motion.forward(scale, steps)
    except Exception as exc:                                     # noqa: BLE001
        return {"steps": int(steps), "ok": False,
                "err": "%s: %s" % (type(exc).__name__, str(exc)[:160]),
                "sec": round(time.time() - t, 1)}
    return {"steps": int(steps), "ok": True, "SE": float(W),
            "iters": int(iters), "sec": round(time.time() - t, 1)}


def _cascade_reference(motion, scale, base_steps,
                       max_steps=REFERENCE_MAX_STEPS):
    """Cascade the solid-reference step count until this motion converges.

    the fixed schedule is resolution- and motion-dependent (at n=60
    the two translations `DIVERGED_DTOL` on the inherited 14 while `tz` needs
    56), so a fixed count cannot be right for every mesh and motion. Start from
    the config's per-motion count and double on a convergence failure; the first
    count that solves is the resolution-aware choice. Returns
    ``(W0, chosen_steps, attempts)``, where ``attempts`` records every W0 seen
    (so the step-count sensitivity is visible even when a coarse count fails).
    """
    steps = int(base_steps)
    attempts = []
    while True:
        rec = _reference_forward(motion, scale, steps)
        attempts.append(rec)
        if rec["ok"]:
            return rec["SE"], steps, attempts
        if steps >= max_steps:
            raise RuntimeError(
                "solid reference for %s did not converge up to %d steps: %s"
                % (motion.name, steps, rec.get("err")))
        steps *= 2


def solid_reference(model, report_path=None, invariance_check=False,
                    loads=None):
    """Six full-density solves at the run's own loads -> ``{name: W0}`` (mJ).

    ``alpha_j = W_j / W_j^0`` is normalised against these, so ``alpha = 1`` on
    the solid cube. Runs unannotated (no tape).

    ``loads`` overrides the per-motion amplitude (mm/rad); ``None`` uses each
    motion's full target (``motion_scale``). The loop passes its mutable
    ceilings so the reference follows the load the design is evaluated at.

    the schedule is resolution/motion-aware. Each motion's inherited
    per-motion count is cascaded (doubling on a convergence failure) until it
    solves, and the chosen count is written back into
    ``config.load_steps_by_motion`` so any later fixed-schedule consumer (the
    taped replay under ``--load-ramp fixed``; the adaptive replay uses the
    probe's own fractions) matches the reference. With ``invariance_check`` each
    motion is also solved at the next-finer count and the relative ``W0``
    difference recorded — a reference is a fixed solid solve, so finer steps
    must not move it. A JSON report (per-motion attempts, W0, sensitivity) is
    written to ``report_path`` on rank 0 when given.
    """
    import json

    from firedrake.adjoint import stop_annotating

    config = model.config
    model.set_rho_grid(np.ones(model.n_cells))
    for motion in model.motions.values():
        motion.reset_cache()
    report = {"n": config.n,
              "geometric_nonlinear": bool(config.geometric_nonlinear),
              "material_nonlinear": bool(config.material_nonlinear),
              "compliant_dofs": list(config.compliant_dofs),
              "invariance_check": bool(invariance_check),
              "loads": (None if loads is None
                        else {m: float(loads[m]) for m in MOTIONS}),
              "motions": {}}
    with stop_annotating():
        W0 = {}
        for name, motion in model.motions.items():
            scale = (float(loads[name]) if loads is not None
                     else motion_scale(config, name))
            base = config.load_steps_for(name)
            W, steps, attempts = _cascade_reference(motion, scale, base)
            entry = {"base_steps": base, "steps": steps, "W0": float(W),
                     "load": float(scale), "attempts": attempts}
            if steps != base:
                config.load_steps_by_motion[name] = steps
            if invariance_check:
                fine = min(steps * 2, REFERENCE_MAX_STEPS)
                if fine > steps:
                    Wf, fsteps, fattempts = _cascade_reference(
                        motion, scale, fine)
                    entry.update(fine_steps=fsteps, W0_fine=float(Wf),
                                 fine_attempts=fattempts,
                                 rel_diff=abs(Wf - W) / max(abs(Wf), 1e-300))
            W0[name] = float(W)
            report["motions"][name] = entry
    for motion in model.motions.values():
        motion.reset_cache()
    if any(not np.isfinite(w) or w <= 0.0 for w in W0.values()):
        raise RuntimeError("bad solid reference %s" % W0)

    from mpi4py import MPI
    if MPI.COMM_WORLD.rank == 0:
        for name in MOTIONS:
            entry = report["motions"][name]
            msg = "[ref] %s: base=%d -> steps=%d W0=%.4g mJ" % (
                name, entry["base_steps"], entry["steps"], entry["W0"])
            if "rel_diff" in entry:
                msg += " (fine %d: W0=%.4g, rel=%.2e)" % (
                    entry["fine_steps"], entry["W0_fine"], entry["rel_diff"])
            print(msg, flush=True)
        if report_path:
            with open(report_path, "w") as fh:
                json.dump(report, fh, indent=2)
    return W0


def w0_at(grid, name, load):
    """Read ``W0`` off the tabulated reference grid at a ceiling load.

    The ceiling only ever moves in whole grid steps, so the read is exact. A
    missing point is a bug (the grid covers ``step..full`` for every motion).
    """
    entry = grid[name]
    target = float(load)
    for l, w in zip(entry["loads"], entry["W0"]):
        if abs(l - target) <= 1e-9 * max(1.0, abs(target)):
            return float(w)
    raise KeyError(
        "no W0 grid point for %s at load %.6g (grid: %.6g..%.6g in %d points)"
        % (name, target, entry["loads"][0], entry["loads"][-1],
           len(entry["loads"])))


def solid_reference_grid(model, report_path=None):
    """Tabulate the full solid cube's ``W0`` on the per-motion load grid.

    The chosen α reference: **no interpolation** — the full-cube
    reference is tabulated at startup on a 0.25 mm / 0.01 rad grid covering each
    motion's full target, and the loop is driven so every ceiling it reaches is a
    grid point, so ``alpha_j = W_j / W0_j`` is read off exactly at the cycle's own
    load, each motion normalised at its own ceiling.

    One untaped load continuation per motion, from 0 to the full target, with a
    step count that is a multiple of the grid count so every grid load is an
    increment, recording ``W0`` at each. A grid solve that fails cascades the
    step count (×2, discipline). Returns
    ``{name: {"loads": [...], "W0": [...], "steps": int, "iters": int}}`` and
    writes the table to ``report_path`` on rank 0.
    """
    import json

    from firedrake.adjoint import stop_annotating

    config = model.config
    model.set_rho_grid(np.ones(model.n_cells))
    for motion in model.motions.values():
        motion.reset_cache()
    grid: Dict[str, dict] = {}
    with stop_annotating():
        for name, motion in model.motions.items():
            full = float(motion_full_load(config, name))
            step = float(config.w0_grid_step(name))
            ngrid = int(round(full / step))
            if ngrid < 1 or abs(ngrid * step - full) > 1e-9 * max(1.0, full):
                raise ValueError(
                    "W0 grid step %.6g does not divide %s's full load %.6g"
                    % (step, name, full))
            base = config.load_steps_for(name)
            n_inc = max(1, int(math.ceil(base / float(ngrid)))) * ngrid
            while True:
                try:
                    entries, iters = motion.forward_grid(full, n_inc,
                                                         n_inc // ngrid)
                    break
                except Exception as exc:                             # noqa: BLE001
                    if n_inc >= REFERENCE_MAX_STEPS:
                        raise RuntimeError(
                            "W0 grid for %s did not converge up to %d steps "
                            "(%s: %s)" % (name, n_inc, type(exc).__name__,
                                          str(exc)[:160]))
                    n_inc *= 2
            loads = [float(l) for l, _ in entries]
            ws = [float(w) for _, w in entries]
            if any(not np.isfinite(w) or w <= 0.0 for w in ws):
                raise RuntimeError("bad W0 grid for %s: %s" % (name, ws))
            grid[name] = {"loads": loads, "W0": ws, "steps": int(n_inc),
                          "iters": int(iters)}
    for motion in model.motions.values():
        motion.reset_cache()
    report = {"n": config.n,
              "grid_trans_mm": float(config.w0_grid_trans_mm),
              "grid_rot_rad": float(config.w0_grid_rot_rad),
              "motions": grid}
    from mpi4py import MPI
    if MPI.COMM_WORLD.rank == 0:
        for name in MOTIONS:
            g = grid[name]
            print("[ref-grid] %s: %d points %.4g..%.4g, steps=%d, "
                  "W0=%.4g..%.4g mJ"
                  % (name, len(g["loads"]), g["loads"][0], g["loads"][-1],
                     g["steps"], g["W0"][0], g["W0"][-1]), flush=True)
        if report_path:
            with open(report_path, "w") as fh:
                json.dump(report, fh, indent=2)
    return grid


@dataclass
class Record:
    """One taped cycle: the reduced functionals and the filter state."""
    objective_rf: object
    constraint_rfs: Dict[str, object]
    alpha: Dict[str, float]
    J_obj: float
    rho_filt: np.ndarray
    rho_phys: np.ndarray
    dproj: np.ndarray
    iters: int = 0
    tags: Dict[str, float] = field(default_factory=dict)
    schedules: Dict[str, list] = field(default_factory=dict)
    # per-motion force response ``[(frac, W_cumulative), ...]`` from the
    # untaped adaptive probe; empty for the ``fixed`` ramp (no probe solve).
    responses: Dict[str, list] = field(default_factory=dict)
    # the per-motion prescribed amplitude this cycle was solved at
    # (the loop's mutable ceiling).
    loads: Dict[str, float] = field(default_factory=dict)


def record(model, x, beta, cycle=1, loads=None, reset_cache=True):
    """Tape one six-motion forward at design ``x`` and build the reduced functionals.

    The density is ``filtering.filter_project(x, H, hs, beta)``; returns a
    :class:`Record`. ``loads`` is the per-motion prescribed amplitude; ``None``
    falls back to the config's load for ``cycle``. The forward is solved at that
    physical load, so ``alpha`` is normalised against ``model.W0`` at the same
    load. ``reset_cache`` applies
    :meth:`Motion.reset_cache` after the tape is taken (it clears the stale
    per-cycle caches; on by default).
    """
    from firedrake.adjoint import (Control, ReducedFunctional,
                                   continue_annotation)
    from pyadjoint import pause_annotation
    from pyadjoint.tape import get_working_tape

    from . import filtering

    config = model.config
    if model.W0 is None:
        raise RuntimeError("solid_reference(model) must run before record(...)")

    def _load(name):
        if loads is not None:
            return float(loads[name])
        return motion_load(config, name, cycle)

    rho_filt, rho_phys, dproj = filtering.filter_project(
        x, model.H, model.hs, beta, config.heaviside_eta)
    model.set_rho_grid(rho_phys)

    # Pass 1 — the untaped probe: discover this design's load schedule. The
    # adaptive ramp lives here, off the tape (pyadjoint cannot record a
    # varying-increment sweep). ``fixed`` skips it and uses the uniform
    # ``k / steps`` schedule.
    schedules: Dict[str, list] = {}
    responses: Dict[str, list] = {}
    for name, motion in model.motions.items():
        if reset_cache:
            motion.reset_cache()
        if config.load_ramp == "adaptive":
            fracs, _, _, response = motion.forward_adaptive(
                _load(name), config.ramp_dt0,
                config.ramp_dt_min, config.ramp_dt_max, config.ramp_grow)
        else:
            steps = config.load_steps_for(name)
            fracs = [k / float(steps) for k in range(1, steps + 1)]
            response = []
        schedules[name] = fracs
        responses[name] = response

    # Pass 2 — the taped replay of that fixed schedule: the tape sees a fixed,
    # design-independent sequence, so the adjoint is valid.
    get_working_tape().clear_tape()
    continue_annotation()
    try:
        Wm = {}
        iters = 0
        for name, motion in model.motions.items():
            Wm[name], it = motion.forward_schedule(
                _load(name), schedules[name])
            iters += it

        alpha = {name: float(Wm[name]) / model.W0[name] for name in MOTIONS}
        Wm_norm = {name: Wm[name] / model.W0[name] for name in MOTIONS}
        J_obj = optimizer.se_objective(config, Wm_norm)
        J_con = {d: Wm_norm[d] for d in config.compliant_dofs}

        objective_rf = ReducedFunctional(J_obj, Control(model.rho))
        constraint_rfs = {d: ReducedFunctional(J_con[d], Control(model.rho))
                          for d in config.compliant_dofs}
    except Exception:                                                # noqa: BLE001
        # Leave the annotation/cache state clean so the rescue can retry.
        pause_annotation()
        if reset_cache:
            for motion in model.motions.values():
                motion.reset_cache()
        raise
    pause_annotation()
    if reset_cache:
        for motion in model.motions.values():
            motion.reset_cache()
    return Record(objective_rf=objective_rf, constraint_rfs=constraint_rfs,
                  alpha=alpha, J_obj=float(J_obj), rho_filt=rho_filt,
                  rho_phys=rho_phys, dproj=dproj, iters=iters,
                  schedules=schedules, responses=responses,
                  loads={m: _load(m) for m in MOTIONS})


def gradient(record):
    """The objective's pyadjoint gradient ``dJ/drho`` (a DG0 Function)."""
    return record.objective_rf.derivative()


def constraint_gradient(record, dof):
    """The ``alpha_dof`` constraint's pyadjoint gradient ``dalpha/drho``."""
    return record.constraint_rfs[dof].derivative()
