"""Three-dimensional compliant mechanism (flexure) with a prescribed stiffness response."""

from collections.abc import Mapping, Sequence
import dataclasses
from dataclasses import dataclass
from typing import Annotated, Any
import warnings

from gymnasium import spaces
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from engibench.constraint import bounded
from engibench.constraint import check_field_constraints
from engibench.constraint import constraint
from engibench.constraint import Criticality
from engibench.constraint import greater_than
from engibench.constraint import IMPL
from engibench.constraint import THEORY
from engibench.core import ObjectiveDirection
from engibench.core import OptiStep
from engibench.core import Problem
from engibench.core import SimulationResult
from engibench.problems.flexure3d.model import source
from engibench.problems.flexure3d.model.discrete import DiscreteDesign
from engibench.problems.flexure3d.model.discrete import discretize
from engibench.problems.flexure3d.model.request import INITIAL_DESIGNS
from engibench.problems.flexure3d.model.request import MIN_DENSITY
from engibench.problems.flexure3d.model.request import optimization_settings
from engibench.problems.flexure3d.model.request import request_of_row
from engibench.problems.flexure3d.model.request import starting_density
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
"""A target for one motion. The dataset covers about 0.01 to 0.98; below 0.02 it has few designs."""


@constraint(categories=IMPL)
def compliant_set(value: Sequence[str]) -> None:
    """Check the names of the compliant motions."""
    assert not isinstance(value, str), f"{value!r} is a text; give a tuple of motions"
    assert value, "no compliant motion"
    assert set(value) <= set(MOTIONS), f"{value} has motions that are not in {MOTIONS}"
    assert len(set(value)) == len(value), f"{value} has a motion twice"
    assert len(value) < len(MOTIONS), "at least one motion must stay stiff"


@constraint(categories=IMPL)
def known_start(value: str) -> None:
    """Check the name of the starting design."""
    assert value in INITIAL_DESIGNS, f"{value!r} ∉ {INITIAL_DESIGNS}"


def alpha_error(alpha: Mapping[str, float], target: Mapping[str, float]) -> float:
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
    """Whether the thresholded and repaired design passes the print check."""

    failed_print_checks: tuple[str, ...]
    """The print checks that it fails."""

    grey_fraction: float
    """Share of cells of the given design with a density between 0.2 and 0.8."""

    thresholded_fraction: float
    """Share of cells that the thresholding changes: those with a density other than 0 and 1."""

    repaired_fraction: float
    """Share of cells that the repair changes after the thresholding.

    If it is large, the design that was solved with `discrete=True` is not the one that was
    given: random noise becomes a nearly solid body that passes the print check.
    """

    flexure_to: str
    """The version of flexure_to, and whether it is the copy in EngiBench."""


@dataclass
class Flexure3DOptiStep(OptiStep):
    """One cycle of the optimisation. `step` is its number, starting with 1."""

    alpha: dict[str, float] = dataclasses.field(default_factory=dict)
    """The alphas of the continuous density of this cycle."""


@dataclass
class Flexure3DOptimizationResult:
    """The design of an optimisation and how it came about."""

    design: npt.NDArray[np.float32]
    """The design: the thresholded and repaired one, or the density with `discrete=False`."""

    density: npt.NDArray[np.float32]
    """The continuous density of the last recorded cycle."""

    history: list[Flexure3DOptiStep]
    """One entry for every recorded cycle."""

    finished: bool
    """Whether the optimisation did all its cycles or converged before."""

    failure: str
    """Why it ended early; empty if `finished`."""

    flexure_to: str
    """The version of flexure_to, and whether it is the copy in EngiBench."""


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
    useful flexure is soft in some motions and stiff in the others.

    **Objective:** `alpha_error`, the mean over the six motions of
    `abs(alpha - target) / target`. A design that cannot be solved gets the largest error
    that is possible for its target, not an exception (see the function `alpha_error`).

    **Simulation:** linear elasticity with flexure_to, a Firedrake code. By default the
    design is first turned into the 0/1 design that would be printed: it is thresholded,
    contacts along edges and corners are filled, and parts without a connection between
    the two faces are removed. With `discrete=False` the density is solved as it is.

    **Optimization:** topology optimisation with flexure_to, about 8 CPU-hours per design.

    Simulating and optimising need a container runtime and scipy.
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
        """The target response and the settings of the simulation and the optimisation."""

        n: Annotated[int, bounded(lower=4).category(IMPL), bounded(lower=16, upper=48).warning().category(IMPL)] = 32
        """Number of elements per edge of the cube. The dataset has 32."""
        discrete: bool = True
        """Solve, or return from `optimize`, the thresholded and repaired 0/1 design instead of the density itself"""
        cutoff: Annotated[float, bounded(lower=1e-3, upper=1.0).category(IMPL)] = 0.5
        """Cells with at least this density are solid in the discrete design."""
        ranks: Annotated[int, bounded(lower=1).category(IMPL)] = 4
        """Number of MPI processes. The dataset was made with 16."""
        compliant: Annotated[tuple[str, ...], compliant_set] = ("rx",)
        """Optimisation: the motions that shall be soft. Their targets are upper limits for the optimiser."""
        n_cycles: Annotated[int, bounded(lower=1).category(IMPL)] = 80
        """Optimisation: number of cycles"""
        initial_design: Annotated[str, known_start] = "solid"
        """Optimisation: what it starts from without a starting point, `solid` or `random`"""
        seed: int = 0
        """Optimisation: the seed of the random start"""

    config: Config

    def __init__(
        self, seed: int = 0, *, dataset: Any | None = None, runner: FlexureRunner | None = None, **kwargs: Any
    ) -> None:
        """Initialize the problem.

        Args:
            seed: The random seed for the problem, and for a random start of `optimize`.
            dataset: Optional in-memory dataset, used instead of the one on the Hub.
            runner: Optional solver, for another time limit or other folders.
            kwargs: Arguments are passed to :class:`Flexure3D.Config`.
        """
        super().__init__(seed=seed)
        self.config = self.Config(seed=seed, **kwargs)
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

        For many designs, :meth:`simulate_batch` is faster.

        Args:
            design: The density, an array of shape `(n, n, n)` with values from 0 to 1.
            config: Overrides for fields of :class:`Flexure3D.Config`.

        Returns:
            The objective, the six alphas and stiffnesses, the print check, and how much the
            thresholding and the repair change. A design that cannot be solved gives a result
            with `solve_complete=False`.
        """
        (result,) = self.simulate_batch([design], config)
        return result

    def simulate_batch(
        self,
        designs: Sequence[npt.NDArray],
        config: dict[str, Any] | None = None,
        targets: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[Flexure3DSimulationResult]:
        """Solve many designs in one container.

        The results are the ones of :meth:`simulate_verbose`, up to the tolerance of the solver,
        without the start of the container for every design. A design that cannot be solved has no
        effect on the others.

        Args:
            designs: The densities, each an array of shape `(n, n, n)` with values from 0 to 1.
            config: Overrides for fields of :class:`Flexure3D.Config`, for all designs.
            targets: One target per design, if they differ: the conditions `alpha_tx` to
                `alpha_rz`. What a target leaves out is taken from the configuration.

        Returns:
            One result per design, in the same order.
        """
        resolved = self._resolve(config)
        goals = self._goals(resolved, targets, len(designs))
        densities = [self._checked_design(design, resolved.n) for design in designs]
        printed = [discretize(density, resolved.cutoff) for density in densities]
        fields = [p.design for p in printed] if resolved.discrete else densities
        empty = "the design is empty" + (" after thresholding" if resolved.discrete else "")
        solved = iter(self._runner.solve([field for field in fields if field.any()], ranks=resolved.ranks))
        flexure_to = source.description()
        results = []
        for field, p, goal in zip(fields, printed, goals, strict=True):
            solve = next(solved) if field.any() else failed_solve(empty)
            results.append(
                Flexure3DSimulationResult(
                    objective_values=np.array([alpha_error(solve.alpha, goal)]),
                    alpha=solve.alpha,
                    stiffness=solve.stiffness,
                    solve_complete=solve.complete,
                    failure=solve.failure,
                    solid_fraction=float(field.mean()),
                    printable=p.printable,
                    failed_print_checks=p.failed_checks,
                    grey_fraction=p.grey_fraction,
                    thresholded_fraction=p.thresholded_fraction,
                    repaired_fraction=p.repaired_fraction,
                    flexure_to=flexure_to,
                )
            )
        return results

    def optimize(
        self, starting_point: npt.NDArray | None = None, config: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.float32], list[Flexure3DOptiStep]]:
        """Optimise a flexure with compliant motions below given limits.

        The optimiser makes the motions in `compliant` at most as stiff as their targets and
        all others as stiff as possible. It does not use the targets of the others, but the
        objective in the history measures all six. The dataset was made in the same way:
        :meth:`config_of_row` gives the configuration of a row.

        **Cost:** a run with the default settings takes about 30 minutes with 16 ranks, which is
        8 CPU-hours, and up to 24 GB of memory. It can therefore not be used to improve
        every design of a generator, as some metrics for other problems do. Evaluate such
        designs by simulating them.

        **History:** one step per cycle, with the objective of that cycle's continuous density.
        The returned design is thresholded, so its objective differs; `simulate` computes it.
        The density is blurred in the first half of the cycles and becomes sharper after that.

        Args:
            starting_point: The density to start from, an array of shape `(n, n, n)` with values
                from 0 to 1. It is only a start: the optimiser's filter of 4 mm blurs it in the
                first cycle, and a run from here is not comparable with one of the dataset. With
                None, the run starts from `initial_design` (and `seed`) of the configuration.
            config: Overrides for fields of :class:`Flexure3D.Config`.

        Returns:
            The design of the last cycle and the history. With `discrete=True` the design is
            thresholded and repaired. A run that ends early is returned with what it reached
            and a warning; :meth:`optimize_verbose` also says why.
        """
        result = self.optimize_verbose(starting_point, config)
        if not result.finished:
            warnings.warn(
                f"The optimisation ended after {len(result.history)} cycles and is not finished: {result.failure}",
                RuntimeWarning,
                stacklevel=2,
            )
        return result.design, result.history

    def optimize_verbose(
        self, starting_point: npt.NDArray | None = None, config: dict[str, Any] | None = None
    ) -> Flexure3DOptimizationResult:
        """Optimise as :meth:`optimize` does, and return more about it.

        Args:
            starting_point: As for :meth:`optimize`.
            config: Overrides for fields of :class:`Flexure3D.Config`.

        Returns:
            The design, its continuous density, the history, and whether the run is finished. If
            not even the first cycle could be solved, the design is the one the run started from.
        """
        resolved = self._resolve(config)
        (goal,) = self._goals(resolved, None, 1)
        start = None
        if starting_point is not None:
            start = np.maximum(self._checked_design(starting_point, resolved.n), MIN_DENSITY)
        settings = optimization_settings(
            resolved.n,
            {m: goal[m] for m in resolved.compliant},
            n_cycles=resolved.n_cycles,
            initial_design=resolved.initial_design,
            seed=resolved.seed,
        )
        run = self._runner.optimize(settings, ranks=resolved.ranks, start=start)
        density = run.density if run.density is not None else start
        if density is None:
            density = starting_density(resolved.n, initial_design=resolved.initial_design, seed=resolved.seed)
        continuous = np.clip(density, 0.0, 1.0).astype(np.float32)
        return Flexure3DOptimizationResult(
            design=discretize(density, resolved.cutoff).design if resolved.discrete else continuous,
            density=continuous,
            history=[
                Flexure3DOptiStep(obj_values=np.array([alpha_error(alpha, goal)]), step=cycle, alpha=alpha)
                for cycle, alpha in enumerate(run.cycles, start=1)
            ],
            finished=not run.failure,
            failure=run.failure,
            flexure_to=source.description(),
        )

    @staticmethod
    def config_of_row(row: Mapping[str, Any]) -> dict[str, Any]:
        """The configuration with which `optimize` repeats the optimisation of a dataset row.

        Two runs of the same request differ a little, because rounding errors grow from cycle
        to cycle. The number of ranks is the one of the dataset, 16; with another one the
        difference can be larger.

        Args:
            row: A row of the dataset.

        Returns:
            Fields of :class:`Flexure3D.Config`: compliant motions, their caps as targets, the
            response of the row as the other targets, the start, and the number of ranks.
        """
        return request_of_row(row)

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

    def _resolve(self, config: dict[str, Any] | None) -> Config:
        resolved = dataclasses.replace(self.config, **(config or {}))
        self._raise_config_errors(resolved)
        return resolved

    def _goals(self, config: Config, targets: Sequence[Mapping[str, Any]] | None, number: int) -> list[dict[str, float]]:
        """The target of every design by motion."""
        if targets is None:
            configs = [config] * number
        else:
            if len(targets) != number:
                raise ValueError(f"There are {number} designs, but {len(targets)} targets.")
            unknown = sorted({key for target in targets for key in target} - set(self.conditions_keys))
            if unknown:
                raise ValueError(f"A target has the keys {self.conditions_keys}, but these were given too: {unknown}.")
            configs = [dataclasses.replace(config, **target) for target in targets]
            for changed in configs:
                self._raise_config_errors(changed)
        return [{m: getattr(c, f"alpha_{m}") for m in MOTIONS} for c in configs]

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
