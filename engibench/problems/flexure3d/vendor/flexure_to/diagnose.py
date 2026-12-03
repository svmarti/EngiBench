"""Regime diagnostics: the FD gradient check and the homogeneous
objective/constraint collinearity.

Two cheap, self-contained measurements, both run at the initial design before a
loop is spent:

* ``--validate-fd`` — validate the taped pyadjoint gradient ``dJ/dx`` (and the
  active constraint gradient) against a central finite difference of the
  objective / constraint, in the chosen regime. A worst relative error above
  ``--fd-tol`` is a hard failure: the caller exits non-zero so a broken gradient
  never reaches a loop.
* ``--diag`` — report ``cos(grad J, grad g)`` at a homogeneous design (the
  regime discriminator). Nonlinear ≈ −0.98 there; away from −1 is the opening
  the linear regime would give.

Both are run modes of ``flexure_to.cli`` (``--diag`` / ``--validate-fd``) so the
emitted, cache-safe ``run_to.sbatch`` launches them unchanged; see
:func:`flexure_to.cli.main`. Run inside the Firedrake container from the
worktree root::

    python3 -m flexure_to.cli run examples/fast/run.yaml --diag --out runs/diag
"""

from __future__ import annotations

import json
import os

import numpy as np

from . import filtering, solver
from .config import MOTIONS, Config
from .model import Model


def design_gradients(model, x, beta, loads=None):
    """Evaluate the objective + constraint at design ``x`` and return design grads.

    Returns ``(rec, dJ_dx, dg_dx)`` where ``dg_dx`` is keyed by compliant DOF and
    every gradient is design-level (the filter/projection chain rule applied),
    exactly as :func:`flexure_to.loop.run` computes them. ``loads`` is the
    per-motion prescribed amplitude; ``None`` uses each motion's full target.
    """
    config = model.config
    rec = solver.record(model, x, beta, loads=loads, reset_cache=True)
    dJ_drho = solver.gradient(rec)
    dJ_dx = filtering.chain_rule(
        model.dof_to_grid(np.asarray(dJ_drho.dat.data_ro)), rec.dproj,
        model.H, model.hs)
    dg_dx = {}
    for d in config.compliant_dofs:
        dg_drho = solver.constraint_gradient(rec, d)
        dg_dx[d] = filtering.chain_rule(
            model.dof_to_grid(np.asarray(dg_drho.dat.data_ro)), rec.dproj,
            model.H, model.hs)
    return rec, dJ_dx, dg_dx


def collinearity(config: Config, model, x, beta, loads=None):
    """``cos(grad J, grad g)`` per compliant DOF at design ``x``.

    Reports both the design-level and the physical-density-level cosine (the
    latter differs only through the filter/projection chain rule). Pure numpy
    once the gradients are in hand.
    """
    rec, dJ_dx, dg_dx = design_gradients(model, x, beta, loads=loads)
    out = {"alpha": {m: float(rec.alpha[m]) for m in MOTIONS},
           "J_obj": float(rec.J_obj),
           "rho_mean": float(np.mean(rec.rho_phys)),
           "rho_std": float(np.std(rec.rho_phys)),
           "cos_design": {}, "cos_density": {}}
    dJ_drho = np.asarray(solver.gradient(rec).dat.data_ro)
    for d in config.compliant_dofs:
        denom = float(np.linalg.norm(dJ_dx)) * float(np.linalg.norm(dg_dx[d]))
        out["cos_design"][d] = (float(np.dot(dJ_dx, dg_dx[d]) / denom)
                                if denom > 0.0 else float("nan"))
        dg_drho = np.asarray(solver.constraint_gradient(rec, d).dat.data_ro)
        denom_r = (float(np.linalg.norm(dJ_drho))
                   * float(np.linalg.norm(dg_drho)))
        out["cos_density"][d] = (float(np.dot(dJ_drho, dg_drho) / denom_r)
                                 if denom_r > 0.0 else float("nan"))
    return out


def fd_check(config: Config, model, x, beta, tol=5e-2, n_dirs=3, h=1e-3,
             seed=1, loads=None):
    """Central-difference validation of the taped gradient at design ``x``.

    Finite-differences the objective (and the active ``alpha`` constraint) along
    ``n_dirs`` seeded random unit directions in design space, and compares with
    the adjoint directional derivative ``<grad, v>``. Returns a result dict with
    the worst relative error per functional and ``passed`` (``worst <= tol``).
    ``loads`` is the per-motion prescribed amplitude.

    The default ``tol`` is 5 %: a tighter bound is dominated by the Newton
    solve's own residual noise at ``h = 1e-3``, not by a wrong gradient. The
    result keeps the raw ``fd``, ``adjoint`` and ``rel_err`` of every direction
    beside the verdict, so a failure can be diagnosed instead of just reported.
    """
    n = x.size
    rng = np.random.default_rng(seed)
    _, dJ_dx, dg_dx = design_gradients(model, x, beta, loads=loads)

    obj_rows, con_rows = [], []
    for _ in range(int(n_dirs)):
        # The design lives in grid order and is replicated across ranks, so the
        # same seeded direction is used everywhere without any dof map.
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v)
        rec_p = solver.record(model, x + h * v, beta, loads=loads,
                              reset_cache=True)
        rec_m = solver.record(model, x - h * v, beta, loads=loads,
                              reset_cache=True)
        fd_obj = (float(rec_p.J_obj) - float(rec_m.J_obj)) / (2.0 * h)
        adj_obj = float(np.dot(dJ_dx, v))
        denom = max(abs(fd_obj), abs(adj_obj), 1e-30)
        obj_rows.append({"fd": fd_obj, "adjoint": adj_obj,
                         "rel_err": abs(fd_obj - adj_obj) / denom})
        for d in config.compliant_dofs:
            fd_g = (float(rec_p.alpha[d]) - float(rec_m.alpha[d])) / (2.0 * h)
            adj_g = float(np.dot(dg_dx[d], v))
            denom_g = max(abs(fd_g), abs(adj_g), 1e-30)
            con_rows.append({"dof": d, "fd": fd_g, "adjoint": adj_g,
                             "rel_err": abs(fd_g - adj_g) / denom_g})

    worst_obj = max(r["rel_err"] for r in obj_rows)
    worst_con = max(r["rel_err"] for r in con_rows) if con_rows else 0.0
    worst = max(worst_obj, worst_con)
    return {"h": float(h), "n_dirs": int(n_dirs), "seed": int(seed),
            "objective": obj_rows, "constraint": con_rows,
            "worst_objective_rel_err": worst_obj,
            "worst_constraint_rel_err": worst_con,
            "worst_rel_err": worst,
            "tol": float(tol), "passed": bool(worst <= tol)}


def run_diagnostics(config: Config, args) -> int:
    """Build the model and run the requested diagnostics; return an exit code.

    Writes ``diag.json`` (collinearity) and ``gradient_validation.json`` (FD)
    into ``args.out`` on rank 0, prints a one-block summary, and returns 0
    unless an FD check was requested and failed (then 1).

    The diagnostic forces a **fixed** load schedule (``load_ramp='fixed'``:
    the FD check differences the objective at nearby designs, so the schedule
    must be identical for every evaluation or the adaptive probe's
    design-dependent fracs would inject noise). For the **linear** regime it
    also clears the per-motion override — one increment is exact there — while
    the **finite** regime keeps it (the solid `tz` reference needs its fine
    schedule to converge).
    """
    from mpi4py import MPI

    # Deterministic schedule for every evaluation (see docstring).
    overrides = {"load_ramp": "fixed"}
    if config.regime == "linear":
        overrides["load_steps_by_motion"] = {}
    config = config.with_overrides(**overrides)

    is_root = MPI.COMM_WORLD.rank == 0
    out_dir = args.out
    if is_root:
        os.makedirs(out_dir, exist_ok=True)

    model = Model(config)
    # the diagnostics run at the config's initial ceilings (the full
    # target unless ``--ceiling`` moves one), so ``--validate-fd`` validates the
    # gradient with a **moved** ceiling in place, and ``W0`` follows that load.
    ceilings = {m: config.initial_ceiling_for(m) for m in MOTIONS}
    model.W0 = solver.solid_reference(model, loads=ceilings)
    x = model.design()
    beta = float(getattr(args, "diag_beta", 0.0) or 0.0)

    if is_root:
        print("[diag] regime=%s n=%d init=%s x0=[%.4f,%.4f] beta=%.3g"
              % (config.regime, config.n, config.initial_design,
                 float(np.min(x)), float(np.max(x)), beta))
        print("[diag] ceilings (mm|rad): " + " ".join(
            "%s=%.4g" % (m, ceilings[m]) for m in MOTIONS))

    exit_code = 0
    if getattr(args, "diag", False):
        col = collinearity(config, model, x, beta, loads=ceilings)
        if is_root:
            with open(os.path.join(out_dir, "diag.json"), "w") as fh:
                json.dump({"regime": config.regime,
                           "geometric_nonlinear": config.geometric_nonlinear,
                           "material_nonlinear": config.material_nonlinear,
                           "n": config.n,
                           "initial_design": config.initial_design, "beta": beta,
                           **col}, fh, indent=2)
            print("[diag] alpha=%s" % {
                m: round(col["alpha"][m], 5) for m in MOTIONS})
            for d in col["cos_design"]:
                print("[diag] cos(grad J, grad g_%s): design=%.4f density=%.4f"
                      % (d, col["cos_design"][d], col["cos_density"][d]))

    if getattr(args, "validate_fd", False):
        fd = fd_check(config, model, x, beta,
                      tol=float(getattr(args, "fd_tol", 5e-2)),
                      n_dirs=int(getattr(args, "fd_dirs", 3)),
                      h=float(getattr(args, "fd_h", 1e-3)),
                      seed=int(getattr(args, "fd_seed", 1)),
                      loads=ceilings)
        if is_root:
            with open(os.path.join(out_dir, "gradient_validation.json"),
                      "w") as fh:
                json.dump({"regime": config.regime,
                           "geometric_nonlinear": config.geometric_nonlinear,
                           "material_nonlinear": config.material_nonlinear,
                           "n": config.n,
                           "initial_design": config.initial_design,
                           "beta": beta, **fd}, fh, indent=2)
            print("[diag] FD worst rel err: objective=%.3e constraint=%.3e "
                  "(tol %.1e) -> %s"
                  % (fd["worst_objective_rel_err"],
                     fd["worst_constraint_rel_err"], fd["tol"],
                     "PASS" if fd["passed"] else "FAIL"))
        if not fd["passed"]:
            exit_code = 1
    return exit_code
