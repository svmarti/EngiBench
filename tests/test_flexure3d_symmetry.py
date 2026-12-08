import math

import numpy as np
import pytest

from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import TRANSFORMS
from engibench.problems.flexure3d.model.symmetry import self_correlation
from engibench.problems.flexure3d.model.symmetry import transform_design
from engibench.problems.flexure3d.model.symmetry import transform_response


def test_a_marked_cell_moves_as_the_names_say() -> None:
    design = np.zeros((4, 4, 4))
    z, y, x = 0, 1, 3
    design[z, y, x] = 1.0  # axis 0 is z, 1 is y, 2 is x
    moved = {name: tuple(int(i[0]) for i in np.nonzero(transform_design(design, name))) for name in TRANSFORMS}
    assert moved == {"mirror_x": (0, 1, 0), "mirror_y": (0, 2, 3), "mirror_z": (3, 1, 3), "swap_xy": (0, 3, 1)}


def test_only_the_swap_changes_the_response() -> None:
    values = {m: float(i) for i, m in enumerate(MOTIONS)}
    for name in ("mirror_x", "mirror_y", "mirror_z"):
        assert transform_response(values, name) == values
    assert transform_response(values, "swap_xy") == {"tx": 1.0, "ty": 0.0, "tz": 2.0, "rx": 4.0, "ry": 3.0, "rz": 5.0}
    with pytest.raises(KeyError):
        transform_response(values, "rotate")


@pytest.mark.parametrize("name", TRANSFORMS)
def test_each_transform_undoes_itself(name: str) -> None:
    design = np.random.default_rng(0).random((5, 5, 5))
    np.testing.assert_array_equal(transform_design(transform_design(design, name), name), design)
    assert self_correlation(design, name) < 0.9  # noqa: PLR2004
    assert self_correlation(design + transform_design(design, name), name) == pytest.approx(1.0)


def test_a_uniform_design_has_no_correlation() -> None:
    assert math.isnan(self_correlation(np.ones((4, 4, 4)), "mirror_x"))
