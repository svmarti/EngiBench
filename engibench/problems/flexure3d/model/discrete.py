"""From a density to the 0/1 design that would be printed, and its print check.

Both are flexure_to's own functions, the ones that made the discrete designs of the
dataset. They keep the cells with a density of at least the cutoff, add cells where
two solids touch only along an edge or at a corner, and remove every part that does not
connect the bottom face with the top face. A design that has been through this comes
back unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import numpy as np

from engibench.problems.flexure3d.model.settings import CUBE_SIZE_MM
from engibench.problems.flexure3d.model.source import host_module

if TYPE_CHECKING:
    import numpy.typing as npt


@dataclass(frozen=True)
class DiscreteDesign:
    """The printable version of a density."""

    design: npt.NDArray[np.float32]
    """Array of the shape of the density with only 0 and 1. All 0 if nothing is left."""

    printable: bool
    """Whether the design passes flexure_to's print check."""

    failed_checks: tuple[str, ...]
    """The names of the checks it fails."""


def discretize(density: npt.NDArray[Any], cutoff: float) -> DiscreteDesign:
    """Threshold a density at `cutoff`, repair it as the exporter does, and check it for printing."""
    evaluate, export = host_module("evaluate"), host_module("export")
    try:
        geometry = evaluate.exported_geometry(density, cutoff, pitch=CUBE_SIZE_MM / density.shape[0])
    except ValueError as error:
        if "empty" not in str(error):
            raise
        return DiscreteDesign(np.zeros(density.shape, dtype=np.float32), printable=False, failed_checks=("empty",))
    gate = export.printability_gate(geometry).to_dict()
    # The exporter works in the order x, y, z; designs are stored as z, y, x.
    design = np.transpose(np.asarray(geometry.solid), (2, 1, 0)).astype(np.float32)
    failed = tuple(name for name, check in gate["checks"].items() if not check["ok"])
    return DiscreteDesign(design, printable=bool(gate["ok"]), failed_checks=failed)
