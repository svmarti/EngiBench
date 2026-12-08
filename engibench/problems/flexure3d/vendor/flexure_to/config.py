"""The pipeline's contract: every setting and seam in one place.

``Config`` is the single source of truth. Every seam is a field switched by a
flag or by a law/design *name*, so an experiment is a line of config, not a
rewrite of the loop. The rest of ``flexure_to`` reads its values from an
instance of this class.

Deliberately pure standard library: this module imports and prints on a plain
``python3`` with neither numpy nor Firedrake, so a configuration can be built,
overridden and diffed before any container is involved.

``Config()`` *is* the reference run: single compliant DOF ``tz``, n=40, Q1P0.
A different DOF/DOC set is ``Config(compliant_dofs=("rx",))`` — config, not code.

Every field is validated in :meth:`Config.__post_init__`, so the YAML layer and
direct construction refuse the same nonsense: a non-positive mesh size, a
Poisson ratio of 0.5, a move limit above one, a misspelt DOF. The message names
the setting as a run file does (``mesh.n``) and says why. Nothing is clamped
silently: a configuration either means what it says or raises ``ValueError``.

A setting here must *do* something. Where the code has exactly one behaviour
(the Q1P0 element, the pyadjoint gradient, the tanh Heaviside, the unwired
linearity objective) there is a read-only constant on the class, not a knob —
recorded as provenance in ``summary.json``, unreachable from a run file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Tuple

ALL_DOFS: Tuple[str, ...] = ("tx", "ty", "tz", "rx", "ry", "rz")
TRANSLATIONS: Tuple[str, ...] = ("tx", "ty", "tz")
MOTIONS: Tuple[str, ...] = ALL_DOFS

#: The constitutive laws ``material.constitutive`` can dispatch to. Mirrors
#: ``material.LAWS``, which cannot be imported here (``material`` imports this
#: module); ``tests/test_validation.py`` holds the two lists together.
MATERIAL_LAWS: Tuple[str, ...] = ("yeoh",)

#: The initial designs ``model.initial_design`` can build.
INITIAL_DESIGNS: Tuple[str, ...] = ("solid", "uniform", "hollow_cube", "random")

#: The physical mirror planes ``optimise.symmetry`` may name, each mapped to the
#: array axis it reflects in the ``[z, y, x]`` grid order: ``x`` reflects axis 2,
#: ``y`` axis 1. This is the one place a plane is declared — the name tuple, the
#: helper's axis map and the generated help all follow from it. A ``z``
#: reflection is not a symmetry of the problem: the top face carries the
#: prescribed motion and the bottom face is free, so the two are not
#: interchangeable.
SYMMETRY_AXES: Dict[str, int] = {"x": 2, "y": 1}

#: The plane names ``optimise.symmetry`` accepts, derived from ``SYMMETRY_AXES``.
SYMMETRY_PLANES: Tuple[str, ...] = tuple(SYMMETRY_AXES)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
# Every rule names the setting the way a run file does (``section.field``) and
# says why the value is refused. ``Config`` never clamps: a value the pipeline
# cannot honour is an error, whether it arrived from YAML or from Python.
#
# The section prefixes mirror ``params.SECTIONS``; ``tests/test_validation.py``
# checks each message against the section its field really lives in.

#: Settings that must be a finite number strictly greater than zero.
_POSITIVE_SETTINGS: Tuple[str, ...] = (
    "mesh.cube_size_mm",
    "mesh.filter_radius",
    "material.solid_E_mpa",
    "material.void_E_mpa",
    "material.void_blend_soft_E_mpa",
    "motion.translation_load_mm",
    "motion.rotation_load_rad",
    "motion.ceiling_reduce_trans_mm",
    "motion.ceiling_reduce_rot_rad",
    "motion.w0_grid_trans_mm",
    "motion.w0_grid_rot_rad",
    "solver.rescue_move_limit",
)

#: Whole-number settings and their inclusive minimum.
_WHOLE_SETTINGS: Tuple[Tuple[str, int], ...] = (
    ("mesh.n", 2),
    ("motion.ceiling_reduce_budget", 0),
    ("optimise.n_cycles", 1),
    ("solver.rescue_max_attempts", 0),
    ("solver.quadrature_degree", 1),
    ("solver.newton_max_it", 1),
    ("solver.linear_max_it", 1),
    ("solver.load_steps", 1),
)


def _number(dotted: str, value: Any) -> float:
    """``value`` as a float; refuse bools, non-numbers and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "%s must be a number, got %s (%r)"
            % (dotted, type(value).__name__, value))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s must be finite, got %r" % (dotted, value))
    return number


def _whole(dotted: str, value: Any, minimum: int) -> int:
    """``value`` as an int; refuse bools, fractions and anything below ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "%s must be an integer, got %s (%r)"
            % (dotted, type(value).__name__, value))
    if float(value) != int(value):
        raise ValueError(
            "%s must be a whole number, got %r" % (dotted, value))
    number = int(value)
    if number < minimum:
        raise ValueError("%s must be >= %d, got %d" % (dotted, minimum, number))
    return number


def _interval(dotted: str, value: Any, low: float, high: float, *,
              low_open: bool, high_open: bool, reason: str = "") -> float:
    """Refuse ``value`` outside ``[low, high]`` (each end open or closed).

    ``reason`` is appended to the sentence when the bound needs explaining.
    """
    number = _number(dotted, value)
    below = number <= low if low_open else number < low
    above = number >= high if high_open else number > high
    if below or above:
        raise ValueError(
            "%s must satisfy %g %s x %s %g%s, got %r"
            % (dotted, low, "<" if low_open else "<=",
               "<" if high_open else "<=", high,
               (": " + reason) if reason else "", value))
    return number


@dataclass(frozen=True)
class Config:
    # ------------------------------------------------------------------
    # Problem and load set
    # ------------------------------------------------------------------
    cube_size_mm: float = 40.0
    n: int = 40
    # Seam 8 — the DOF/DOC set. Compliant DOFs are the design's free
    # directions; the DOC set is derived (their complement), never stored.
    compliant_dofs: Tuple[str, ...] = ("tz",)
    translation_load_mm: float = 7.0
    # Per-motion override of the prescribed translation (mm), the load-axis
    # analogue of ``load_steps_by_motion``. A DOF absent from the map uses
    # ``translation_load_mm``; rotations are untouched.
    # uses ``{"tz": 4.0}`` to lower the `tz` motion's own load while tx/ty stay
    # at 7 mm. This *is* a problem change (a smaller design point) — a run that
    # sets it is a load-axis probe, not the 7 mm control.
    translation_load_by_motion: Dict[str, float] = field(default_factory=dict)
    # Load continuation across cycles. Maps a
    # translation DOF -> ``(start_mm, n_ramp_cycles)``: cycle 1 prescribes
    # ``start_mm``, the amplitude grows **linearly** to ``translation_load_for``
    # at cycle ``n_ramp_cycles`` and holds there. Empty = off (the inherited
    # constant load). This *is* the problem's load schedule (not a path control);
    # the prescribed motion at a cycle is the physical load the forward solve
    # sees that cycle. ports the machinery but runs it **held** (no
    # ramp): its load lever is the mutable ceiling below, not an upward ramp.
    translation_load_ramp: Dict[str, Tuple[float, int]] = field(default_factory=dict)
    rotation_load_rad: float = 0.4
    # ------------------------------------------------------------------
    # Adaptive load ceiling.
    # The prescribed motions start at the standard stroke and a *mutable*
    # per-motion ceiling ratchets DOWN as the forward solve fails; it is never
    # restored within a run. ``initial_ceiling`` seeds it per motion and wins
    # over the standard stroke (used to stage a moved ceiling for the FD
    # check). ``ceiling_step`` is the reduction step (0.25 mm / 0.01 rad, finer
    # than the inherited ``load_reduction_step_*`` 0.5 mm / 0.02 rad) and the
    # budget is inherited ``max_load_reductions`` (10). The ceiling is runtime
    # loop state, not a config law — these fields only fix the step, the budget,
    # the floor and the start.
    initial_ceiling: Dict[str, float] = field(default_factory=dict)
    # The standard cycle-1 stroke. A motion starts here rather than at its full
    # target, so a bare run begins on the measured-safe floor and the compliant
    # DOF climbs toward the target instead of starting at it. 0 restores "begin
    # at the full target"; the value is capped at the motion's own target, so a
    # probe shorter than the standard start begins at its own target. An
    # explicit ``initial_ceiling`` entry still wins per motion.
    initial_ceiling_trans_mm: float = 2.0
    initial_ceiling_rot_rad: float = 0.1
    ceiling_reduce_trans_mm: float = 0.25
    ceiling_reduce_rot_rad: float = 0.01
    ceiling_reduce_budget: int = 10
    # A per-motion floor below which the
    # ceiling never falls, so a run's stop is the floor rather than the
    # reduction budget. 0.0 disables the floor (the ceiling may fall to one
    # whole step above zero, behaviour). ``ceiling_floor`` picks
    # the mm or rad value by motion class. The default is the standard starting
    # stroke: a reduction may not take a motion below the measured-safe floor
    # it started on. Equal to the target is allowed — the motion is then at its
    # floor by definition and simply cannot reduce.
    ceiling_floor_trans_mm: float = 2.0
    ceiling_floor_rot_rad: float = 0.1
    # Upward climb: the mirror of the reduction. From
    # the cycle after ``ceiling_climb_start`` the compliant DOF's ceiling rises
    # one step per cycle toward its full target and freezes at the last-good
    # stroke the first time that motion walls. The DOCs never climb (they sit on
    # their initial ceiling). ``0.0`` disables the climb and reproduces the
    # reduction-only behaviour exactly. The step must be a whole multiple of the
    # ``W0`` grid step so every climbed ceiling is still an exact grid point.
    ceiling_climb_trans_mm: float = 0.25
    ceiling_climb_rot_rad: float = 0.01
    ceiling_climb_start: int = 15
    # ``W0`` reference grid : the full solid cube's reference is
    # tabulated at startup on this grid so every ceiling the run ever reaches is
    # a grid point and α is read off exactly (a per-motion forward solve at each
    # point). The default grid follows the ceiling step: 0.25 mm / 0.01 rad
    # covers 0→7 mm and 0→0.4 rad on the full target.
    w0_grid_trans_mm: float = 0.25
    w0_grid_rot_rad: float = 0.01
    # Seam 9's continuation. ``adaptive`` (the intent) runs an *untaped*
    # probe that walks 0 -> load, halving on failure, then replays the schedule
    # it found inside the tape (pyadjoint cannot tape a varying-increment sweep,
    # so the adaptivity must live outside it). ``fixed`` is the inherited constant schedule
    # (``load_steps_for``) kept for reproducibility.
    load_ramp: str = "adaptive"

    # ------------------------------------------------------------------
    # Strain-energy constraints
    # ------------------------------------------------------------------
    # SE_constraints = [0.05]*6, indexed by ALL_DOFS; only the compliant DOFs'
    # constraints are active. Handed to the optimizer *unnegated* (optimizer.py).
    se_constraints: Tuple[float, ...] = (0.05,) * 6

    # ------------------------------------------------------------------
    # Material
    # ------------------------------------------------------------------
    # Seam 9 — constitutive law. "yeoh" is the inherited third-order isochoric
    # Yeoh with the perturbed-Lagrangian bulk term.
    material_law: str = "yeoh"
    # Physics nonlinearities, two independent switches . **Geometric** is the large-strain
    # kinematics (`F = I + grad u`, `J = det F`, the isochoric split);
    # **material** is the Yeoh `Ie**2`/`Ie**3` response terms. The Q1P0 carrier
    # is kept in every quadrant (the DG0 pressure stays a field). The two pure
    # quadrants are exactly the old regimes:
    #   (True,  True)  == `--regime finite`  (the inherited finite-strain Yeoh)
    #   (False, False) == `--regime linear`  (small-strain linear elasticity, 04)
    # and the two mixed quadrants are the new work:
    #   (True,  False) == finite kinematics, first-order (C10-only) response
    #   (False, True)  == small-strain kinematics, the Yeoh `Ie` series
    # See `solver.Motion`; `regime` is a read-only provenance label over the pair.
    geometric_nonlinear: bool = True
    material_nonlinear: bool = True
    solid_E_mpa: float = 21.0            # FiberFlex 40D, print-effective
    poissons_ratio: float = 0.48         # physical (solid-phase) Poisson ratio
    yeoh_c20_ratio: float = -0.25
    yeoh_c30_ratio: float = 0.04
    # Seam 6 — void modulus, a parameter. Raised to the lowest printable E
    # (no voids) in a later experiment.
    void_E_mpa: float = 0.004
    # Seam 1 — void-nu blend: a compressible void (nu = 0.1) fades to the solid
    # Poisson ratio and the C20/C30 terms fade in over E_void..E_soft.
    void_nu_blend: bool = True
    void_poissons_ratio: float = 0.1
    void_blend_soft_E_mpa: float = 2.8   # top of the void->solid blend

    # ------------------------------------------------------------------
    # Filter and projection
    # ------------------------------------------------------------------
    filter_radius: float = 3.0           # cone filter r_min, in elements
    # Seam 2 — projection. The smooth Heaviside of `filtering.heaviside` is the
    # only projection the pipeline has: beta <= 0 is the identity and beta > 0
    # the sharp step, so there is no projection *name* to choose. `eta` is the
    # shape parameter that does vary, and it is a setting.
    heaviside_eta: float = 0.5
    # Seam 7 — beta ramp: 0 -> beta_end_value linearly over cycles
    # [start_fraction, end_fraction] * n_cycles (40 -> 76 of 80).
    beta_ramp: bool = True
    beta_end_value: float = 16.0
    beta_start_fraction: float = 40.0 / 80.0
    beta_end_fraction: float = 76.0 / 80.0

    # ------------------------------------------------------------------
    # Objective
    # ------------------------------------------------------------------
    # The objective is fixed: J = -sum(alpha_DOC), normalised against the six
    # solid reference energies, with the compliant DOFs' strain-energy caps as
    # the constraints (``se_constraints``). Seam 3 — the linearity (force-shape)
    # objective — is implemented in `optimizer.py` but needs per-frame SE on the
    # tape, which the endpoint ReducedFunctional does not carry, so it is not
    # wired in and exposes no setting (see `Config.linearity_objective`).

    # ------------------------------------------------------------------
    # Initial design
    # ------------------------------------------------------------------
    # Seam 5 — initial design. "solid" is the inherited feasible start.
    initial_design: str = "solid"
    initial_design_params: Dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    n_cycles: int = 80
    mma_a0: float = 1.0
    mma_c: float = 1000.0
    move_limit: float = 0.2
    x_min: float = 0.001
    # Symmetry planes: every cycle, after the MMA update and before the
    # snapshot, the design variable is replaced by its average over the group
    # generated by the named **physical** mirror planes (see
    # `filtering.symmetry_project`). Empty = off (the inherited, unmodified
    # problem); `[x]`, `[y]` or `[x, y]` restrict the design to the invariant
    # subspace of those planes. A design-space restriction, not a problem change:
    # the objective, the constraints, the filter and the beta schedule are
    # untouched, and a design that is already invariant passes through unchanged.
    symmetry: Tuple[str, ...] = ()

    # ------------------------------------------------------------------
    # Solver: pyadjoint gradient; Q1P0 + Schur, locked by the map
    # ------------------------------------------------------------------
    # The element and the gradient backend are not settings: `model.Model` builds
    # exactly one mixed space and `solver` differentiates one way. They are
    # read-only constants on the class, quoted into `summary.json`/`meta.md`.
    #
    # Q1P0 mixed order is W = Q * V (DG0 pressure first, CG1 displacement), the
    # ordering the Schur preset and Slate SCPC both require. field 0 is the
    # Jacobi-preconditioned DG0 pressure; field 1 is the displacement block the
    # `schur_u` preset hands to `displacement_pc` .
    displacement_pc: str = "gamg"
    schur_fact: str = "full"
    schur_precond: str = "selfp"
    quadrature_degree: int = 6
    newton_rtol: float = 1e-6
    newton_max_it: int = 50
    linear_rtol: float = 1e-8
    linear_max_it: int = 300
    # Fixed load increments per motion in the *taped* forward: pyadjoint cannot
    # tape an adaptive sweep, so the continuation is a fixed schedule (14, the
    # value measured at n=40) with the per-cycle load lever in the loop.
    load_steps: int = 14
    # Per-motion override of that fixed schedule. At n=40 the fully solid cube's
    # `tz` reference diverges on 14 increments (fails at 5.0 mm) and needs 56,
    # while the other five motions converge on 14 (diagnostic 15087751). Used by
    # the solid reference and the taped forward alike, so alpha_tz is normalised
    # at the same schedule it is evaluated on.
    load_steps_by_motion: Dict[str, int] = field(
        default_factory=lambda: {"tz": 56})
    # Adaptive taped-ramp parameters . The untaped probe starts at
    # ``ramp_dt0`` of the load, halves on failure down to ``ramp_dt_min``, and
    # grows by ``ramp_grow`` after a success up to ``ramp_dt_max``. The taped
    # replay reuses the fractions the probe found.
    ramp_dt0: float = 0.125
    ramp_dt_min: float = 1.0 / 4096.0
    ramp_dt_max: float = 0.25
    ramp_grow: float = 1.5
    # Design-only rescue . On a full-load failure the design is
    # bisected toward the last-good design (the previous accepted iterate) up to
    # ``rescue_max_attempts`` times; a rescue never changes the load. After a
    # successful rescue the MMA move limit is capped at ``rescue_move_limit``.
    rescue_max_attempts: int = 4
    rescue_move_limit: float = 0.05
    # Path control (NOT a problem change): cap the per-cycle drop of the *design*
    # volume fraction. When an MMA step would remove more than this, the whole
    # step is shrunk toward the previous design (direction kept, length reduced),
    # so the design cannot free-fall into an unsolvable near-void skeleton before
    # the β window. ``0.0`` = OFF (the inherited, unmodified problem). Ported from
    # the previous implementation's ``max_vf_drop_per_cycle`` (used in
    # ``to_loop_functions.py``); the aggregate guard the per-cell MMA move limit
    # (``move_limit``) cannot provide for a *uniform* thinning. It changes the
    # trajectory only — the stated problem's optimum is unchanged — so any run
    # that sets it is a labelled fix probe, never the control.
    max_vf_drop_per_cycle: float = 0.0
    # Seam 5's random design takes its seed from `initial_design_params["seed"]`
    # (see `model.initial_design`), not from a field: there is exactly one RNG
    # draw in the pipeline and one place to set it.

    def _get(self, dotted: str) -> Any:
        """The value of one setting by its run-file label (``mesh.n`` -> ``n``)."""
        return getattr(self, dotted.split(".", 1)[1])

    def __post_init__(self) -> None:
        # --- every number is a number, and positive / whole where it must be --
        for dotted in _POSITIVE_SETTINGS:
            if _number(dotted, self._get(dotted)) <= 0.0:
                raise ValueError(
                    "%s must be greater than 0, got %r"
                    % (dotted, self._get(dotted)))
        for dotted, minimum in _WHOLE_SETTINGS:
            _whole(dotted, self._get(dotted), minimum)

        # --- mesh: the Heaviside and its ramp --------------------------------
        _interval("mesh.heaviside_eta", self.heaviside_eta, 0.0, 1.0,
                  low_open=True, high_open=True,
                  reason="the threshold must sit inside the density range (0, 1)")
        if _number("mesh.beta_end_value", self.beta_end_value) <= 1.0:
            raise ValueError(
                "mesh.beta_end_value must be > 1, got %r: a sharpness of 1 is no "
                "sharper than the identity projection" % (self.beta_end_value,))
        beta_start = _interval("mesh.beta_start_fraction",
                               self.beta_start_fraction, 0.0, 1.0,
                               low_open=True, high_open=False)
        beta_end = _interval("mesh.beta_end_fraction", self.beta_end_fraction,
                             0.0, 1.0, low_open=True, high_open=False)
        if beta_start > beta_end:
            raise ValueError(
                "mesh.beta_start_fraction must be <= mesh.beta_end_fraction, got "
                "%.3f > %.3f" % (beta_start, beta_end))

        # --- material: the law, the names, the Poisson ratios ----------------
        if self.material_law not in MATERIAL_LAWS:
            raise ValueError(
                "material.material_law must be one of %s, got %r"
                % (list(MATERIAL_LAWS), self.material_law))
        _interval("material.poissons_ratio", self.poissons_ratio, -1.0, 0.5,
                  low_open=True, high_open=True,
                  reason="0.5 is incompressible, kappa = E/(3(1-2nu)) is infinite")
        _interval("material.void_poissons_ratio", self.void_poissons_ratio,
                  -1.0, 0.5, low_open=True, high_open=True,
                  reason="0.5 is incompressible, kappa = E/(3(1-2nu)) is infinite")
        if self.void_E_mpa > self.solid_E_mpa:
            raise ValueError(
                "material.void_E_mpa must be <= material.solid_E_mpa, got %g > %g"
                % (self.void_E_mpa, self.solid_E_mpa))
        if self.void_blend_soft_E_mpa <= self.void_E_mpa:
            raise ValueError(
                "material.void_blend_soft_E_mpa must be > material.void_E_mpa "
                "(it is the top of the void-to-solid blend), got %g <= %g"
                % (self.void_blend_soft_E_mpa, self.void_E_mpa))

        # --- motion: the DOF set, the loads, the ceilings --------------------
        if not self.compliant_dofs:
            raise ValueError("motion.compliant_dofs must name at least one DOF")
        unknown = [d for d in self.compliant_dofs if d not in ALL_DOFS]
        if unknown:
            raise ValueError(
                "motion.compliant_dofs: unknown DOF(s) %s; valid: %s"
                % (unknown, list(ALL_DOFS)))
        duplicates = sorted({d for d in self.compliant_dofs
                             if list(self.compliant_dofs).count(d) > 1})
        if duplicates:
            raise ValueError(
                "motion.compliant_dofs names %s twice; each DOF may appear once"
                % duplicates)
        if self.load_ramp not in ("adaptive", "fixed"):
            raise ValueError(
                "motion.load_ramp must be 'adaptive' or 'fixed', got %r"
                % (self.load_ramp,))
        bad_load = [d for d in self.translation_load_by_motion
                    if d not in TRANSLATIONS]
        if bad_load:
            raise ValueError(
                "motion.translation_load_by_motion keys must be translations %s; "
                "got %s" % (list(TRANSLATIONS), bad_load))
        for d, val in self.translation_load_by_motion.items():
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(
                    "motion.translation_load_by_motion[%r] must be finite and "
                    "> 0, got %r" % (d, val))
        bad_ramp = [d for d in self.translation_load_ramp
                    if d not in TRANSLATIONS]
        if bad_ramp:
            raise ValueError(
                "motion.translation_load_ramp keys must be translations %s; "
                "got %s" % (list(TRANSLATIONS), bad_ramp))
        for d, (start, n_ramp) in self.translation_load_ramp.items():
            full = self.translation_load_for(d)
            if not (math.isfinite(start) and 0.0 < start <= full):
                raise ValueError(
                    "motion.translation_load_ramp[%r] start must be finite and "
                    "in (0, %g], got %r" % (d, full, start))
            if int(n_ramp) < 1:
                raise ValueError(
                    "motion.translation_load_ramp[%r] needs n_ramp_cycles >= 1, "
                    "got %r" % (d, n_ramp))
        bad_ceil = [d for d in self.initial_ceiling if d not in ALL_DOFS]
        if bad_ceil:
            raise ValueError(
                "motion.initial_ceiling keys must be DOFs %s; got %s"
                % (list(ALL_DOFS), bad_ceil))
        for d, val in self.initial_ceiling.items():
            full = self.motion_full_load(d)
            if not (math.isfinite(val) and 0.0 < val <= full):
                raise ValueError(
                    "motion.initial_ceiling[%r] must be finite and in (0, %g], "
                    "got %r" % (d, full, val))
        if (self.initial_ceiling_trans_mm < 0.0
                or self.initial_ceiling_rot_rad < 0.0):
            raise ValueError(
                "motion.initial_ceiling_trans_mm / initial_ceiling_rot_rad must "
                "be >= 0 (0 begins at the full target), got %g mm / %g rad"
                % (self.initial_ceiling_trans_mm, self.initial_ceiling_rot_rad))
        if self.ceiling_floor_trans_mm < 0.0 or self.ceiling_floor_rot_rad < 0.0:
            raise ValueError(
                "motion.ceiling_floor_trans_mm / ceiling_floor_rot_rad must be "
                ">= 0 (0 disables the floor), got %g mm / %g rad"
                % (self.ceiling_floor_trans_mm, self.ceiling_floor_rot_rad))
        for d in ALL_DOFS:
            floor = self.ceiling_floor(d)
            full = self.motion_full_load(d)
            if floor > full:
                raise ValueError(
                    "%s must be <= the full load of %s (%g), got %g"
                    % ("motion.ceiling_floor_trans_mm" if d in TRANSLATIONS
                       else "motion.ceiling_floor_rot_rad", d, full, floor))

        # the upward climb. Steps are >= 0 (0 = climb off); when on,
        # the start cycle is >= 1 and each step must be a whole multiple of that
        # motion class's W0 grid step, so a climbed ceiling is still read exactly.
        if (self.ceiling_climb_trans_mm < 0.0
                or self.ceiling_climb_rot_rad < 0.0):
            raise ValueError(
                "motion.ceiling_climb_trans_mm / ceiling_climb_rot_rad must be "
                ">= 0 (0 disables the climb), got %g mm / %g rad"
                % (self.ceiling_climb_trans_mm, self.ceiling_climb_rot_rad))
        if self.ceiling_climb_enabled:
            _whole("motion.ceiling_climb_start", self.ceiling_climb_start, 1)
            for name, step, grid in (
                    ("translation", self.ceiling_climb_trans_mm,
                     self.w0_grid_trans_mm),
                    ("rotation", self.ceiling_climb_rot_rad,
                     self.w0_grid_rot_rad)):
                if step <= 0.0:
                    continue
                ratio = float(step) / float(grid)
                if abs(ratio - round(ratio)) > 1e-9:
                    raise ValueError(
                        "%s (%g) must be a whole multiple of %s (%g), so every "
                        "climbed ceiling stays a W0 grid point; set the step to "
                        "a multiple or set it to 0 to disable the climb"
                        % ("motion.ceiling_climb_trans_mm" if name == "translation"
                           else "motion.ceiling_climb_rot_rad", step,
                           "motion.w0_grid_trans_mm" if name == "translation"
                           else "motion.w0_grid_rot_rad", grid))

        # --- optimise: the MMA bounds, the design, the caps ------------------
        _interval("optimise.move_limit", self.move_limit, 0.0, 1.0,
                  low_open=True, high_open=False,
                  reason="one MMA step cannot move a cell to the other bound")
        _interval("optimise.x_min", self.x_min, 0.0, 0.5,
                  low_open=False, high_open=True,
                  reason="the lower bound must leave density in the design")
        if self.initial_design not in INITIAL_DESIGNS:
            raise ValueError(
                "optimise.initial_design must be one of %s, got %r"
                % (list(INITIAL_DESIGNS), self.initial_design))
        if len(self.se_constraints) != len(ALL_DOFS):
            raise ValueError(
                "optimise.se_constraints must have one value per DOF (%d), got %d"
                % (len(ALL_DOFS), len(self.se_constraints)))
        for index, cap in enumerate(self.se_constraints):
            if not (math.isfinite(cap) and cap > 0.0):
                raise ValueError(
                    "optimise.se_constraints[%d] must be finite and > 0, got %r"
                    % (index, cap))
        if self.max_vf_drop_per_cycle < 0.0:
            raise ValueError(
                "optimise.max_vf_drop_per_cycle must be >= 0 (0 disables it), "
                "got %.3g" % self.max_vf_drop_per_cycle)
        if isinstance(self.symmetry, str) or not isinstance(
                self.symmetry, (tuple, list)):
            raise ValueError(
                "optimise.symmetry must be a list of plane names, e.g. [x, y], "
                "got %s (%r)"
                % (type(self.symmetry).__name__, self.symmetry))
        unknown = [p for p in self.symmetry if p not in SYMMETRY_PLANES]
        if unknown:
            raise ValueError(
                "optimise.symmetry: unknown plane(s) %s; valid planes: %s (the "
                "top and bottom faces differ, so z is not a symmetry plane)"
                % (unknown, list(SYMMETRY_PLANES)))
        duplicates = sorted({p for p in self.symmetry
                             if list(self.symmetry).count(p) > 1})
        if duplicates:
            raise ValueError(
                "optimise.symmetry names %s twice; each plane may appear once"
                % duplicates)

        # --- solver: the ramp and the per-motion schedule --------------------
        dt0 = _interval("solver.ramp_dt0", self.ramp_dt0, 0.0, 1.0,
                        low_open=True, high_open=False)
        dt_min = _interval("solver.ramp_dt_min", self.ramp_dt_min, 0.0, 1.0,
                           low_open=True, high_open=False)
        dt_max = _interval("solver.ramp_dt_max", self.ramp_dt_max, 0.0, 1.0,
                           low_open=True, high_open=False)
        if not dt_min <= dt0 <= dt_max:
            raise ValueError(
                "solver.ramp_dt_min must be <= solver.ramp_dt0 <= "
                "solver.ramp_dt_max, got %.3g / %.3g / %.3g"
                % (self.ramp_dt_min, self.ramp_dt0, self.ramp_dt_max))
        if _number("solver.ramp_grow", self.ramp_grow) <= 1.0:
            raise ValueError(
                "solver.ramp_grow must be > 1, got %r: a growth factor of 1 never "
                "grows a successful load step" % (self.ramp_grow,))
        bad_steps = [d for d in self.load_steps_by_motion if d not in ALL_DOFS]
        if bad_steps:
            raise ValueError(
                "solver.load_steps_by_motion keys must be DOFs %s; got %s"
                % (list(ALL_DOFS), bad_steps))
        for d, steps in self.load_steps_by_motion.items():
            _whole("solver.load_steps_by_motion[%r]" % d, steps, 1)

    @property
    def doc(self) -> Tuple[str, ...]:
        """The stiff (degree-of-constraint) set: the complement of the compliant set."""
        return tuple(d for d in ALL_DOFS if d not in self.compliant_dofs)

    # ------------------------------------------------------------------
    # Fixed behaviour, quoted as provenance (not settings)
    # ------------------------------------------------------------------
    # These three are not settings: the code has exactly one mixed element, one
    # gradient backend and one (unwired) seam-3 objective, so no value of theirs
    # could select anything. They are constants, so a run file cannot claim
    # otherwise, and `summary.json` / `meta.md` still record what the code did.

    @property
    def element(self) -> str:
        """The mixed element of every run: Q1P0 (DG0 pressure + CG1 displacement).

        ``model.Model`` builds this one space; there is nothing to select.
        """
        return "q1p0"

    @property
    def gradient(self) -> str:
        """The gradient backend of every run: pyadjoint on the taped solve."""
        return "pyadjoint"

    @property
    def linearity_objective(self) -> bool:
        """Always ``False``: seam 3 is not wired into the taped loop.

        The force-shape *maths* exists in ``optimizer.py`` (``get_curve``,
        ``shape_objective``), but wiring it into a cycle needs per-frame strain
        energy on the tape, which the endpoint ``ReducedFunctional`` does not
        carry. With no wiring there is nothing a weight or a target curve could
        do, so those settings are gone as well. The constant keeps
        ``loop.run``'s guard and :meth:`seams` total.
        """
        return False

    @property
    def regime(self) -> str:
        """Read-only provenance label for the ``(geometric, material)`` pair.

        The two pure labels keep names (``finite`` / ``linear``); the
        mixed quadrants get their own so a run dir, ``summary.json`` or log line
        is unambiguous after split the single switch.
        """
        if self.geometric_nonlinear and self.material_nonlinear:
            return "finite"
        if not self.geometric_nonlinear and not self.material_nonlinear:
            return "linear"
        return "geo-only" if self.geometric_nonlinear else "mat-only"

    @property
    def active_se_constraints(self) -> Dict[str, float]:
        """The SE cap of each active DOF (the compliant set), keyed by DOF name."""
        return {d: self.se_constraints[ALL_DOFS.index(d)] for d in self.compliant_dofs}

    def load_steps_for(self, name: str) -> int:
        """Fixed taped-schedule length for one motion: ``load_steps`` or its override."""
        return int(self.load_steps_by_motion.get(name, self.load_steps))

    def translation_load_for(self, name: str) -> float:
        """Full prescribed translation of one motion: ``translation_load_mm`` or
        its per-motion override. This is the *target* amplitude; the cycle's
        actual amplitude is :meth:`translation_load_of_cycle` (or, for the
        adaptive ceiling, the loop's mutable value)."""
        return float(self.translation_load_by_motion.get(name,
                                                         self.translation_load_mm))

    def translation_load_of_cycle(self, name: str, cycle: int) -> float:
        """Prescribed translation of one motion at a cycle (load continuation).

        ``translation_load_for`` except where a ramp is configured: cycle 1 is
        the ramp's ``start_mm``, the amplitude grows linearly to the full value
        at cycle ``n_ramp_cycles`` and holds there. Rotations and unramped
        translations are constant.
        """
        full = self.translation_load_for(name)
        spec = self.translation_load_ramp.get(name)
        if spec is None:
            return full
        start, n_ramp = spec
        if n_ramp <= 1 or cycle >= n_ramp:
            return full
        if cycle <= 1:
            return float(start)
        frac = (cycle - 1) / float(n_ramp - 1)
        return float(start) + (full - float(start)) * frac

    def motion_full_load(self, name: str) -> float:
        """The motion's full target amplitude: mm for translations, rad for rotations."""
        return (self.translation_load_for(name) if name in TRANSLATIONS
                else float(self.rotation_load_rad))

    def ceiling_step(self, name: str) -> float:
        """One adaptive-ceiling reduction step: 0.25 mm / 0.01 rad (the default)."""
        return (float(self.ceiling_reduce_trans_mm) if name in TRANSLATIONS
                else float(self.ceiling_reduce_rot_rad))

    def ceiling_floor(self, name: str) -> float:
        """The lowest ceiling one motion may fall to.

        ``ceiling_floor_trans_mm`` / ``ceiling_floor_rot_rad`` by motion class;
        ``0.0`` means no floor (the ceiling stops one whole step above zero).
        """
        return (float(self.ceiling_floor_trans_mm) if name in TRANSLATIONS
                else float(self.ceiling_floor_rot_rad))

    def ceiling_climb_step(self, name: str) -> float:
        """One upward climb step for a motion; 0.0 = climb off."""
        return (float(self.ceiling_climb_trans_mm) if name in TRANSLATIONS
                else float(self.ceiling_climb_rot_rad))

    @property
    def ceiling_climb_enabled(self) -> bool:
        """True when either climb step is set; the default (0/0) is off."""
        return (self.ceiling_climb_trans_mm > 0.0
                or self.ceiling_climb_rot_rad > 0.0)

    def w0_grid_step(self, name: str) -> float:
        """The ``W0`` reference-grid spacing for one motion (mm or rad)."""
        return (float(self.w0_grid_trans_mm) if name in TRANSLATIONS
                else float(self.w0_grid_rot_rad))

    def initial_ceiling_for(self, name: str) -> float:
        """Cycle-1 ceiling of one motion.

        An explicit ``initial_ceiling`` entry wins. Otherwise the motion starts
        at its class's standard stroke (2.0 mm / 0.10 rad), capped at its own
        target; a standard stroke of 0 means "begin at the full target".
        """
        if name in self.initial_ceiling:
            return float(self.initial_ceiling[name])
        full = self.motion_full_load(name)
        standard = (self.initial_ceiling_trans_mm if name in TRANSLATIONS
                    else self.initial_ceiling_rot_rad)
        if float(standard) <= 0.0:
            return full
        return min(float(standard), full)

    def seams(self) -> Dict[str, object]:
        """The seams as a ``name -> current value`` mapping.

        Three of them are locked, so their value is the constant the code
        applies: seam 2's Heaviside is the only projection, seam 3 is not wired,
        and seam 4 (void removal) is off — the soft void stays active.
        """
        return {
            "void_nu_blend": self.void_nu_blend,
            "projection": "tanh",
            "linearity_objective": self.linearity_objective,
            "void_removal": False,
            "initial_design": self.initial_design,
            "void_E_mpa": self.void_E_mpa,
            "beta_ramp": self.beta_ramp,
            "dof_doc_set": self.compliant_dofs,
            "material_law": self.material_law,
        }

    def with_overrides(self, **kwargs) -> "Config":
        """A copy with ``kwargs`` replaced (e.g. ``compliant_dofs=("rx",)``)."""
        return replace(self, **kwargs)
