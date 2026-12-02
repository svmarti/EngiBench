"""Three-dimensional compliant mechanism (flexure) with a prescribed stiffness response."""

import dataclasses
from dataclasses import dataclass
from typing import Annotated, Any

from gymnasium import spaces
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from engibench.constraint import bounded
from engibench.constraint import check_field_constraints
from engibench.constraint import Criticality
from engibench.constraint import greater_than
from engibench.constraint import IMPL
from engibench.constraint import THEORY
from engibench.core import ObjectiveDirection
from engibench.core import Problem
from engibench.core import SimulationResult
from engibench.problems.flexure3d.model.discrete import DiscreteDesign
from engibench.problems.flexure3d.model.discrete import discretize
from engibench.problems.flexure3d.model.runner import failed_solve
from engibench.problems.flexure3d.model.runner import FlexureRunner
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.utils.upcast import upcast

DATASET_ID = "svmarti/flexure_3d_v0"
"""The dataset on the Hugging Face Hub."""

CONTAINER_IMAGE = "firedrakeproject/firedrake:2026.4.2"
"""The stock Firedrake image."""

TargetAlpha = Annotated[
    float,
    greater_than(0.0).category(THEORY),
    bounded(upper=1.0).category(THEORY),
    bounded(lower=0.01, upper=0.98).warning().category(IMPL),
]
"""A target for one motion. The dataset covers about 0.01 to 0.98."""


def alpha_error(alpha: dict[str, float], target: dict[str, float]) -> float:
    """Mean over the six motions of `abs(alpha - target) / target`.

    A motion without a result (NaN) counts with the largest deviation that a design can
    have from its target. An alpha lies between 0 and 1, so no solved design is worse
    than one that could not be solved.
    """
    worst = {m: max(1.0, 1.0 / target[m] - 1.0) for m in MOTIONS}
    return float(
        np.mean([worst[m] if np.isnan(alpha[m]) else min(abs(alpha[m] / target[m] - 1.0), worst[m]) for m in MOTIONS])
    )


@dataclass
class Flexure3DSimulationResult(SimulationResult):
    """The objective and the response that it comes from."""

    alpha: dict[str, float]
    """Stiffness of the six motions relative to the solid cube; NaN where the solve failed."""

    stiffness: dict[str, float]
    """Stiffness in N/mm (tx, ty, tz) and N mm/rad (rx, ry, rz); NaN where the solve failed."""

    solve_complete: bool
    """Whether all six motions have a result."""

    failure: str
    """Why a motion has no result; empty if `solve_complete`."""

    solid_fraction: float
    """Mean density of the design that was solved."""

    printable: bool
    """Whether the thresholded design passes the print check."""

    failed_print_checks: tuple[str, ...]
    """The print checks that it fails."""


class Flexure3D(Problem[npt.NDArray]):
    r"""Design a flexure that has a given stiffness in each of six motions.

    A flexure is one piece of elastic material that lets two bodies move against each
    other by bending. Here it fills a cube of 40 mm, whose bottom face is fixed and whose
    top face is moved as a rigid body: by a translation in x, y or z (`tx`, `ty`, `tz`)
    or by a rotation about the same axes through the centre of the cube (`rx`, `ry`, `rz`).

    **Design:** the density of `n x n x n` cubic elements, from 0 (empty) to 1 (solid).
    Axis 0 is z (from the fixed to the moved face), axis 1 is y and axis 2 is x.

    **Conditions:** the target response. `alpha_<motion>` is the stiffness in this motion
    over that of the solid cube: 1 is as stiff as the cube, 0.1 is ten times softer. A
    useful flexure is soft in one to three motions and stiff in the others.

    **Objective:** `alpha_error`, the mean over the six motions of
    `abs(alpha - target) / target`. A design that cannot be solved gets the largest error
    that is possible for its target, not an exception (see :func:`alpha_error`).

    **Simulation:** linear elasticity with flexure_to, a Firedrake code. By default the
    design is first turned into the 0/1 design that would be printed: it is thresholded,
    contacts along edges and corners are filled, and parts without a connection between
    the two faces are removed. With `discrete=False` the density is solved as it is.

    Needs a container runtime and flexure_to
    (see :mod:`engibench.problems.flexure3d.model.source`).
    """

    version = 0
    objectives: tuple[tuple[str, ObjectiveDirection], ...] = (("alpha_error", ObjectiveDirection.MINIMIZE),)

    @dataclass
    class Conditions:
        """The target response.

        The defaults are the response of the dataset row `rx-c10`, a hinge that is ten
        times softer in the rotation about x than the solid cube.
        """

        alpha_tx: TargetAlpha = 0.556468
        """Target for the translation in x"""
        alpha_ty: TargetAlpha = 0.818027
        """Target for the translation in y"""
        alpha_tz: TargetAlpha = 0.469046
        """Target for the translation in z"""
        alpha_rx: TargetAlpha = 0.0993031
        """Target for the rotation about x"""
        alpha_ry: TargetAlpha = 0.542672
        """Target for the rotation about y"""
        alpha_rz: TargetAlpha = 0.555984
        """Target for the rotation about z"""

    conditions = Conditions()
    design_space = spaces.Box(low=0.0, high=1.0, shape=(32, 32, 32), dtype=np.float32)
    dataset_id = DATASET_ID
    container_id = CONTAINER_IMAGE

    @dataclass
    class Config(Conditions):
        """The target response and the settings of the simulation."""

        n: Annotated[int, bounded(lower=4).category(IMPL), bounded(lower=16, upper=48).warning().category(IMPL)] = 32
        """Number of elements per edge of the cube. The dataset has 32."""
        discrete: bool = True
        """Solve the thresholded and repaired 0/1 design instead of the density itself"""
        cutoff: Annotated[float, bounded(lower=1e-3, upper=1.0).category(IMPL)] = 0.5
        """Cells with at least this density are solid in the discrete design."""
        ranks: Annotated[int, bounded(lower=1).category(IMPL)] = 4
        """Number of MPI processes"""

    config: Config

    def __init__(
        self, seed: int = 0, *, dataset: Any | None = None, runner: FlexureRunner | None = None, **kwargs: Any
    ) -> None:
        """Initialize the problem.

        Args:
            seed: The random seed for the problem.
            dataset: Optional in-memory dataset, used instead of the one on the Hub.
            runner: Optional solver, for another time limit or other folders.
            kwargs: Arguments are passed to :class:`Flexure3D.Config`.
        """
        super().__init__(seed=seed)
        self.config = self.Config(**kwargs)
        self._raise_config_errors(self.config)
        self.conditions = upcast(self.config)
        n = self.config.n
        self.design_space = spaces.Box(low=0.0, high=1.0, shape=(n, n, n), dtype=np.float32)
        self._runner = runner if runner is not None else FlexureRunner(CONTAINER_IMAGE)
        if dataset is not None:
            self._dataset = dataset

    def reset(self, seed: int | None = None) -> None:
        """Reset the random number generator."""
        super().reset(seed)

    def simulate_verbose(self, design: npt.NDArray, config: dict[str, Any] | None = None) -> Flexure3DSimulationResult:
        """Solve the six motions and compare the response with the target.

        Args:
            design: The density, an array of shape `(n, n, n)` with values from 0 to 1.
            config: Overrides for fields of :class:`Flexure3D.Config`.

        Returns:
            The objective, the six alphas and stiffnesses, and the print check. A design
            that cannot be solved gives a result with `solve_complete=False`.
        """
        resolved = dataclasses.replace(self.config, **(config or {}))
        self._raise_config_errors(resolved)
        density = self._checked_design(design, resolved.n)
        printed = discretize(density, resolved.cutoff)
        solved = printed.design if resolved.discrete else density
        if solved.any():
            solve = self._runner.solve(solved, binary=bool(np.isin(solved, (0.0, 1.0)).all()), ranks=resolved.ranks)
        else:
            solve = failed_solve("the design is empty" + (" after thresholding" if resolved.discrete else ""))
        target = {m: getattr(resolved, f"alpha_{m}") for m in MOTIONS}
        return Flexure3DSimulationResult(
            objective_values=np.array([alpha_error(solve.alpha, target)]),
            alpha=solve.alpha,
            stiffness=solve.stiffness,
            solve_complete=solve.complete,
            failure=solve.failure,
            solid_fraction=float(solved.mean()),
            printable=printed.printable,
            failed_print_checks=printed.failed_checks,
        )

    def discretize(self, design: npt.NDArray, cutoff: float | None = None) -> DiscreteDesign:
        """The 0/1 design that `simulate` solves with `discrete=True`, and its print check."""
        return discretize(self._checked_design(design, len(design)), self.config.cutoff if cutoff is None else cutoff)

    def random_design(
        self, dataset_split: str = "train", design_key: str = "optimal_design"
    ) -> tuple[npt.NDArray[np.float32], int]:
        """Sample a design from the dataset.

        Args:
            dataset_split: The split to sample from.
            design_key: `optimal_design` for a discrete design, or `optimal_design_continuous`.

        Returns:
            The design and its index in the split.
        """
        split = self.dataset[dataset_split]
        index = int(self.np_random.integers(0, len(split)))
        return np.asarray(split[index][design_key], dtype=np.float32), index

    def render(self, design: npt.NDArray, *, open_window: bool = False) -> Figure:
        """Show the three slices through the middle of the cube.

        Args:
            design: The density.
            open_window: Whether to open a window with the figure.

        Returns:
            The figure.
        """
        half = len(design) // 2
        slices = (
            ("from above, at mid-height", "x", "y", design[half]),
            ("from the front, at mid-depth", "x", "z", design[:, half]),
            ("from the side, at mid-width", "y", "z", design[:, :, half]),
        )
        figure, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
        for ax, (title, horizontal, vertical, values) in zip(axes, slices, strict=True):
            image = ax.imshow(values, cmap="Greys", vmin=0.0, vmax=1.0, origin="lower")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(horizontal)
            ax.set_ylabel(vertical)
        figure.colorbar(image, ax=axes, label="density", shrink=0.9)
        if open_window:
            plt.show()
        return figure

    @staticmethod
    def _raise_config_errors(config: Config) -> None:
        errors = check_field_constraints(config).by_criticality(Criticality.Error)
        if errors:
            raise ValueError(str(errors))

    @staticmethod
    def _checked_design(design: npt.NDArray, n: int) -> npt.NDArray[np.float32]:
        density = np.asarray(design, dtype=np.float32)
        if density.shape != (n, n, n):
            raise ValueError(f"A design must have the shape {(n, n, n)}, got {density.shape}.")
        if not np.isfinite(density).all() or density.min() < 0.0 or density.max() > 1.0:
            raise ValueError("The values of a design must lie between 0 and 1.")
        return density


if __name__ == "__main__":
    problem = Flexure3D(seed=0)
    random_design, _ = problem.random_design()
    print(problem.simulate_verbose(random_design))
    problem.render(random_design, open_window=True)
