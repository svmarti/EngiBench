"""The symmetries of the problem, applied to designs and to responses.

The cube is fixed at the bottom and driven at the top, and every motion is
prescribed about the cube's centre. In the linear regime, a design mirrored in x,
y or z therefore has the same six alphas, and swapping x with y also swaps tx
with ty and rx with ry. `reevaluate.py` checks this with a solve.

Designs are arrays of shape `(n, n, n)` with axis 0 = z, 1 = y, 2 = x, the order
of flexure_to's `rho_grid`. The names are those of `sample_spec.TRANSFORMS`.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

from engibench.problems.flexure3d.model.settings import SWAP_XY

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

_MIRROR_AXIS = {"mirror_x": 2, "mirror_y": 1, "mirror_z": 0}


def transform_design(design: npt.NDArray[Any], name: str) -> npt.NDArray[Any]:
    """The image of a design."""
    if name == "swap_xy":
        return design.transpose(0, 2, 1)
    return np.flip(design, _MIRROR_AXIS[name])


def transform_response(values: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The response the image must have, from the one of the original (motion -> value)."""
    if name == "swap_xy":
        return {motion: values[SWAP_XY.get(motion, motion)] for motion in values}
    if name not in _MIRROR_AXIS:
        raise KeyError(name)
    return dict(values)


def self_correlation(design: npt.NDArray[Any], name: str) -> float:
    """Correlation of a design with its image: 1 for a symmetric design, NaN for a uniform one."""
    a, b = design.ravel(), transform_design(design, name).ravel()
    if np.ptp(a) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
