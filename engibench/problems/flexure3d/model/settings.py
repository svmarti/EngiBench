"""The physical setup of the problem, as settings of flexure_to.

The dataset was generated with these settings, and `simulate` uses the same ones, so a
stored design reproduces its stored response. This module needs only the standard
library, because the scripts that generated the dataset run it without EngiBench.
"""

from __future__ import annotations

import json
import math
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

MOTIONS = ("tx", "ty", "tz", "rx", "ry", "rz")
"""The prescribed motions of the top face: translations along and rotations about x, y and z."""

SWAP_XY = {"tx": "ty", "ty": "tx", "rx": "ry", "ry": "rx"}
"""What becomes of a motion when x and y are exchanged; tz and rz stay."""

TRANSFORMS = ("mirror_x", "mirror_y", "mirror_z", "swap_xy")
"""The symmetries of the cube under which a response is known without a solve (`symmetry.py`)."""

CUBE_SIZE_MM = 40.0
TRANSLATION_MM = 2.0
ROTATION_RAD = 0.1
"""The size of the cube and the amplitudes of the prescribed motions."""

FILTER_RADIUS_MM = 4.0
"""Physical filter radius; flexure_to wants it in elements, so it scales with n."""

INACTIVE_CAP = 0.05
"""Filler for the caps of the stiff motions (flexure_to's default; not active)."""

LINEAR_MAX_IT = 1000
"""Iterations after which a linear solve counts as failed.

A design with thin parts can need more than flexure_to's default of 300, and an
optimisation ends when a solve fails. The pilot and block 1 of the dataset ran with 300. A
run that finished with it never reached the limit, so it would be the same with this one.
"""

PRODUCTION_SETTINGS: dict[str, Any] = {
    "material.preset": "fibreflex40d",
    # Every motion is loaded to the same fixed amplitude in every cycle: the
    # target equals flexure_to's cycle-1 load, and the climb is off.
    "motion.translation_load_mm": TRANSLATION_MM,
    "motion.rotation_load_rad": ROTATION_RAD,
    "motion.ceiling_climb_trans_mm": 0.0,
    "motion.ceiling_climb_rot_rad": 0.0,
    # Load reductions after a failed solve stay enabled; the row counts them.
    "motion.ceiling_reduce_trans_mm": 0.5,
    "motion.ceiling_reduce_rot_rad": 0.02,
    "motion.ceiling_floor_trans_mm": 0.0,
    "motion.ceiling_floor_rot_rad": 0.0,
    "motion.w0_grid_rot_rad": 0.02,
    "solver.linear_max_it": LINEAR_MAX_IT,
}
"""The decided settings that differ from flexure_to 1.5.2's defaults, for every regime."""

LINEAR_SETTINGS: dict[str, Any] = {
    "material.geometric_nonlinear": False,
    "material.material_nonlinear": False,
    # One load increment per motion. The response is proportional to the load,
    # so flexure_to's five increments give the same result for more time. It
    # still halves the increment when a solve fails.
    "solver.ramp_dt0": 1.0,
    "solver.ramp_dt_max": 1.0,
}
"""The settings of the linear regime: small strains and a linear material."""

BINARY_SOLVER_SETTINGS: dict[str, Any] = {"solver.linear_rtol": 1e-6}
"""The linear solver for a field that holds only 0 and 1.

flexure_to uses this tolerance for its own solve of a thresholded design, because the one
for continuous fields, 1e-8, is out of reach there.
"""

SECTIONS = ("mesh", "material", "motion", "optimise", "solver")


def filter_radius(n: int) -> float:
    """The filter radius in elements."""
    return FILTER_RADIUS_MM * n / CUBE_SIZE_MM


def load(motion: str) -> float:
    """The amplitude of a motion, in mm or rad."""
    return TRANSLATION_MM if motion.startswith("t") else ROTATION_RAD


def simulation_settings(n: int, *, binary: bool) -> dict[str, Any]:
    """The settings to solve a given design with `n` elements per edge, as dotted keys.

    The compliant motion, its cap and the filter belong to an optimisation and have no
    effect on the solve.
    """
    return {
        "mesh.n": n,
        "mesh.filter_radius": filter_radius(n),
        "motion.compliant_dofs": ["tz"],
        "optimise.se_constraints": [INACTIVE_CAP] * len(MOTIONS),
        **LINEAR_SETTINGS,
        **PRODUCTION_SETTINGS,
        # When a solve fails, a smaller load does not help in the linear regime. One
        # halving is the least that flexure_to does; its default is twelve.
        "solver.ramp_dt_min": 0.5,
        **(BINARY_SOLVER_SETTINGS if binary else {}),
    }


def run_file(settings: Mapping[str, Any], comment: str) -> str:
    """A flexure_to run file (YAML). Settings that are not listed keep flexure_to's defaults."""
    lines = [f"# {comment}"]
    for section in SECTIONS:
        entries = {key.partition(".")[2]: value for key, value in settings.items() if key.startswith(section + ".")}
        if entries:
            lines.append(f"{section}:")
            lines.extend(f"  {name}: {yaml_value(value)}" for name, value in entries.items())
    return "\n".join(lines) + "\n"


def yaml_value(value: Any) -> str:
    """One value in YAML flow style, as flexure_to's YAML 1.1 loader reads it back."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"a setting must be finite, got {value!r}")
        text = repr(value)
        # YAML 1.1 reads 1e-06 as text: the mantissa needs a decimal point.
        mantissa, exponent, power = text.partition("e")
        return f"{mantissa}.0e{power}" if exponent and "." not in mantissa else text
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(yaml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(str(key))}: {yaml_value(item)}" for key, item in value.items()) + "}"
    raise ValueError(f"cannot write {value!r} into a run file")
