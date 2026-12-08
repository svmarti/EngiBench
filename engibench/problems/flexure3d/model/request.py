"""What an optimisation is asked for, as settings of flexure_to.

flexure_to makes the stiff motions as stiff as possible while the alphas of the compliant
ones stay below their caps. The dataset was generated with the same settings, by tools that are
not part of EngiBench: tag `flexure3d-dataset-v0` of https://github.com/svmarti/EngiBench.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, TYPE_CHECKING

import numpy as np

from engibench.problems.flexure3d.model.settings import filter_radius
from engibench.problems.flexure3d.model.settings import INACTIVE_CAP
from engibench.problems.flexure3d.model.settings import LINEAR_SETTINGS
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import PRODUCTION_SETTINGS
from engibench.problems.flexure3d.model.source import host_module

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

INITIAL_DESIGNS = ("solid", "random")
"""The starts that the dataset has."""

MIN_DENSITY = 1e-3
"""The lowest value of flexure_to's design variable."""


def optimization_settings(
    n: int, caps: Mapping[str, float], *, n_cycles: int, initial_design: str, seed: int
) -> dict[str, Any]:
    """The settings of an optimisation, as dotted keys. `caps` names the compliant motions."""
    settings: dict[str, Any] = {
        "mesh.n": n,
        "mesh.filter_radius": filter_radius(n),
        "motion.compliant_dofs": [m for m in MOTIONS if m in caps],
        "optimise.se_constraints": [caps.get(m, INACTIVE_CAP) for m in MOTIONS],
        "optimise.n_cycles": n_cycles,
        "optimise.initial_design": initial_design,
        **LINEAR_SETTINGS,
        **PRODUCTION_SETTINGS,
    }
    if initial_design == "random":
        settings["optimise.initial_design_params"] = {"seed": float(seed)}
    return settings


def starting_density(n: int, *, initial_design: str, seed: int) -> npt.NDArray[np.float64]:
    """The density that flexure_to starts from, shape (n, n, n)."""
    config = SimpleNamespace(initial_design=initial_design, initial_design_params={"seed": float(seed)})
    return np.asarray(host_module("model").initial_design(config, n)).reshape((n, n, n))


def request_of_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of `Flexure3D.Config` that ask for the design of a dataset row again.

    The caps of the request are the targets of its compliant motions. The other targets are the
    alphas that the design has: the optimiser does not use them, but its objective does. Where
    the 0/1 design has no complete response (one flagged row), they are the alphas of the
    continuous design.
    """
    compliant = tuple(m for m in MOTIONS if row[f"compliant_{m}"])
    return {
        **{f"alpha_{m}": float(row[f"cap_{m}"]) if m in compliant else _alpha_of_design(row, m) for m in MOTIONS},
        "n": len(row["optimal_design"]),
        "compliant": compliant,
        "n_cycles": int(row["cycles_requested"]),
        "initial_design": str(row["initial_design"]),
        "seed": int(row["seed"] or 0),
        "ranks": int(row["ranks"]),
    }


def _alpha_of_design(row: Mapping[str, Any], motion: str) -> float:
    """The alpha of the 0/1 design of a row, or of its continuous design where the first is missing."""
    for column in (f"alpha_{motion}", f"alpha_continuous_{motion}"):
        value = row.get(column)
        if value is not None and np.isfinite(value):
            return float(value)
    raise ValueError(f"row {row.get('sample_id', '?')} has no alpha for {motion}")
