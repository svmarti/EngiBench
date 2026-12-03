"""Tests of the Flexure3D problem without a container.

The thresholding and the settings are tested with the copy of flexure_to in the package. The
container is replaced by a function. `test_the_script_*` run the script that solves the designs
inside the container, with stand-ins for Firedrake and for the solves themselves.
"""

from collections.abc import Callable, Iterator
import csv
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace
from typing import Any

import matplotlib as mpl
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pytest

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model import runner as runner_module
from engibench.problems.flexure3d.model import solve_designs
from engibench.problems.flexure3d.model import source
from engibench.problems.flexure3d.model.request import MIN_DENSITY
from engibench.problems.flexure3d.model.request import optimization_settings
from engibench.problems.flexure3d.model.request import starting_density
from engibench.problems.flexure3d.model.runner import FlexureRunner
from engibench.problems.flexure3d.model.runner import OPTIMIZATION_STARTED
from engibench.problems.flexure3d.model.runner import SolverRunError
from engibench.problems.flexure3d.model.settings import LINEAR_MAX_IT
from engibench.problems.flexure3d.model.settings import load
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import run_file
from engibench.problems.flexure3d.model.settings import simulation_settings
from engibench.problems.flexure3d.model.symmetry import transform_design
from engibench.problems.flexure3d.model.symmetry import transform_response
from engibench.problems.flexure3d.v0 import alpha_error
from engibench.utils import container
from tests.problem_policies import problem_id
from tests.problem_policies import problem_test_policy

mpl.use("Agg")
pytest.importorskip("scipy")

ALPHA = {"tx": 0.5, "ty": 0.8, "tz": 0.4, "rx": 0.1, "ry": 0.6, "rz": 0.5}
TARGET: dict[str, Any] = {f"alpha_{m}": a for m, a in ALPHA.items()}
W0: dict[str, float] = next(
    entry["energies"]
    for entry in json.loads(runner_module.SHIPPED_ENERGIES.read_text(encoding="utf-8"))
    if entry["settings"]["mesh.n"] == 32  # noqa: PLR2004
)
"""The strain energies of the solid cube with n = 32."""

Execute = Callable[[Path, list[str]], None]


def forget_flexure_to() -> None:
    for name in [name for name in sys.modules if name.split(".")[0] == "flexure_to"]:
        del sys.modules[name]


@pytest.fixture(autouse=True)
def _clean_up(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test uses the copy in the package, whatever the environment says."""
    monkeypatch.delenv(source.SOURCE_VARIABLE, raising=False)
    forget_flexure_to()
    yield
    forget_flexure_to()
    plt.close("all")


def design(n: int = 32, density: float = 0.8) -> npt.NDArray[np.float32]:
    """A density with three quarters of the cells above the cutoff."""
    out = np.full((n, n, n), density, dtype=np.float32)
    out[:, :, : n // 4] = 0.3
    return out


def write_result(folder: Path, k: int, energies: dict[str, float | None]) -> None:
    """What the script in the container writes for one design."""
    failures = {m: {"message": "did not\nconverge"} for m, w in energies.items() if w is None}
    (folder / f"result-{k:04d}.json").write_text(json.dumps({"W": energies, "failures": failures}), encoding="utf-8")


class Solver:
    """Stands in for the container: answers every design, and keeps what it was given.

    Every design gets the alphas `alpha`, times its mean density if `scaled`. `crash` names the
    designs, by their position in all calls, at which the container ends with this error and log.
    """

    def __init__(
        self,
        alpha: dict[str, float | None] | None = None,
        *,
        solid: float = 1.0,
        scaled: bool = False,
        crash: Callable[[npt.NDArray[np.float64], int], tuple[Exception, str] | None] = lambda _design, _position: None,
    ) -> None:
        self.alpha, self.solid, self.scaled, self.crash = alpha or dict(ALPHA), solid, scaled, crash
        self.calls: list[npt.NDArray[np.float64]] = []
        self.tasks: list[dict[str, Any]] = []
        self.settings: list[dict[str, str]] = []

    @property
    def designs(self) -> list[npt.NDArray[np.float64]]:
        """All designs but the solid cube, in the order of their solves."""
        return [d for call in self.calls for d in call if not (d == 1.0).all()]

    def __call__(self, folder: Path, _argv: list[str]) -> None:
        with np.load(folder / "designs.npz") as data:
            self.calls.append(data["designs"])
        self.tasks.append(json.loads((folder / "task.json").read_text(encoding="utf-8")))
        self.settings.append(
            {name: (folder / f"{name}.yaml").read_text(encoding="utf-8") for name in ("density", "binary")}
        )
        log = folder / "run.log"
        log.write_text("[0] starting\n", encoding="utf-8")
        for k, field in enumerate(self.calls[-1]):
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"{solve_designs.STARTED} {k}: ...\n")
            end = self.crash(field, k)
            if end is not None:
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(end[1])
                raise end[0]
            if (field == 1.0).all():
                write_result(folder, k, {m: self.solid * w for m, w in W0.items()})
            else:
                scale = float(field.mean()) if self.scaled else 1.0
                write_result(folder, k, {m: None if a is None else scale * a * W0[m] for m, a in self.alpha.items()})


def make_runner(tmp_path: Path, execute: Execute, **options: Any) -> FlexureRunner:
    return FlexureRunner("image", energies_dir=tmp_path / "energies", work_dir=tmp_path, execute=execute, **options)


def failed(code: int) -> RuntimeError:
    return RuntimeError(f"Container command failed with exit code {code}:\n...")


# ---------------------------------------------------------------- the copy of flexure_to
def test_the_copy_of_flexure_to_is_unchanged() -> None:
    lines = (source.COPY / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = {name: digest for digest, name in (line.split("  ") for line in lines)}
    found = {
        path.relative_to(source.COPY).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.COPY.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    for ours in (".gitattributes", "SHA256SUMS", "SOURCE.md"):
        found.pop(ours, None)  # an installed package has no .gitattributes
    assert found == expected


def test_the_copy_is_used_unless_the_environment_names_another_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (source.source_dir(), source.version()) == (source.COPY, "1.5.2")
    assert source.description() == "1.5.2 (the copy in EngiBench)"
    assert (source.source_dir() / "flexure_to" / "mpi_rank_cache.sh").is_file()
    monkeypatch.setenv(source.SOURCE_VARIABLE, str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"no flexure_to/cli\.py"):
        source.source_dir()
    (tmp_path / "flexure_to").mkdir()
    (tmp_path / "flexure_to" / "cli.py").write_text("", encoding="utf-8")
    (tmp_path / "flexure_to" / "__init__.py").write_text('__version__ = "9"\n', encoding="utf-8")
    with pytest.raises(ImportError, match="already imported"):
        source.version()
    forget_flexure_to()
    assert source.description() == "9 (FLEXURE_TO_FIXTURES_DIR)"


# ---------------------------------------------------------------- the objective
def test_the_objective_is_the_mean_relative_deviation() -> None:
    target = {"tx": 0.5, "ty": 0.8, "tz": 0.4, "rx": 0.2, "ry": 0.6, "rz": 0.25}
    assert alpha_error(target, target) == 0.0
    assert alpha_error({**target, "rx": 0.1, "rz": 0.5}, target) == pytest.approx((0.5 + 1.0) / 6)


def test_a_missing_motion_counts_with_the_largest_possible_deviation() -> None:
    target = dict.fromkeys(MOTIONS, 0.5) | {"rx": 0.1, "tx": 0.8}
    # An alpha lies in [0, 1]: rx = 1 is nine targets too stiff, the others can miss by one target.
    missing = alpha_error(dict.fromkeys(MOTIONS, math.nan), target)
    assert missing == pytest.approx((9 + 5 * 1) / 6)
    assert all(alpha_error(dict.fromkeys(MOTIONS, a), target) <= missing for a in (0.0, 0.3, 1.0))


# ---------------------------------------------------------------- simulate
def test_simulate_solves_the_thresholded_design(tmp_path: Path) -> None:
    solver = Solver()
    problem = Flexure3D(runner=make_runner(tmp_path, solver))
    result = problem.simulate_verbose(design(), {**TARGET, "alpha_rx": 0.2})
    assert result.objective_values == pytest.approx([0.5 / 6])
    assert result.alpha == pytest.approx(ALPHA)
    assert result.stiffness["tz"] == pytest.approx(2 * 0.4 * W0["tz"] / 2.0**2)
    assert result.stiffness["rx"] == pytest.approx(2 * 0.1 * W0["rx"] / 0.1**2)
    assert (result.solve_complete, result.failure, result.printable, result.failed_print_checks) == (True, "", True, ())
    assert (result.solid_fraction, result.grey_fraction, result.thresholded_fraction) == (0.75, 0.25, 1.0)
    assert (result.repaired_fraction, result.flexure_to) == (0.0, "1.5.2 (the copy in EngiBench)")
    (solved,) = solver.designs
    np.testing.assert_array_equal(solved, design() >= 0.5)  # noqa: PLR2004
    assert solver.tasks[0]["binary"] == [True, True]  # the solid cube and the design
    assert "linear_rtol: 1.0e-06" in solver.settings[0]["binary"]
    assert problem.simulate(design(), TARGET) == pytest.approx([0.0])


def test_simulate_solves_the_density_itself_if_asked(tmp_path: Path) -> None:
    solver = Solver()
    problem = Flexure3D(runner=make_runner(tmp_path, solver), discrete=False)
    result = problem.simulate_verbose(design())
    np.testing.assert_array_equal(solver.designs[0], design())
    assert solver.tasks[0]["binary"] == [True, False]
    assert "linear_rtol" not in solver.settings[0]["density"]
    assert result.solid_fraction == pytest.approx(0.675)
    assert result.printable  # the check is always one of the thresholded design


def test_the_cutoff_decides_what_is_solid(tmp_path: Path) -> None:
    result = Flexure3D(runner=make_runner(tmp_path, Solver())).simulate_verbose(design(), {"cutoff": 0.2})
    assert (result.solid_fraction, result.printable, result.failed_print_checks) == (1.0, False, ("solid_fraction",))


@pytest.mark.parametrize("config", [{}, {"discrete": False}])
def test_an_empty_design_is_a_result_and_not_an_error(config: dict[str, Any], tmp_path: Path) -> None:
    solver = Solver()
    problem = Flexure3D(runner=make_runner(tmp_path, solver), **config)
    result = problem.simulate_verbose(np.zeros((32, 32, 32), dtype=np.float32))
    assert not solver.calls  # no container
    assert (result.solve_complete, result.printable, result.solid_fraction) == (False, False, 0.0)
    assert "empty" in result.failure
    assert all(math.isnan(a) for a in result.alpha.values())
    assert np.isfinite(result.objective_values).all()


def test_a_result_shows_how_much_a_design_was_rewritten() -> None:
    noise = np.random.default_rng(0).random((32, 32, 32), dtype=np.float32)
    discrete = Flexure3D().discretize(noise)
    # The repair turns noise into a nearly solid body, which passes the print check.
    assert discrete.printable
    assert discrete.design.mean() > 0.8  # noqa: PLR2004
    assert discrete.grey_fraction == pytest.approx(0.6, abs=0.01)
    assert discrete.repaired_fraction == pytest.approx(float(np.mean(discrete.design != (noise >= 0.5))))  # noqa: PLR2004
    assert discrete.repaired_fraction > 0.3  # noqa: PLR2004
    again = Flexure3D().discretize(discrete.design)
    assert (again.grey_fraction, again.thresholded_fraction, again.repaired_fraction) == (0.0, 0.0, 0.0)


def test_bad_input_is_an_error(tmp_path: Path) -> None:
    problem = Flexure3D(runner=make_runner(tmp_path, Solver()))
    with pytest.raises(ValueError, match="shape"):
        problem.simulate(design(16))
    with pytest.raises(ValueError, match="between 0 and 1"):
        problem.simulate(design() * 2)
    with pytest.raises(ValueError, match="between 0 and 1"):
        problem.simulate(np.full((32, 32, 32), np.nan))
    with pytest.raises(ValueError, match="alpha_tx"):
        problem.simulate(design(), {"alpha_tx": 0.0})
    with pytest.raises(ValueError, match="alpha_rz"):
        Flexure3D(alpha_rz=1.2)


# ---------------------------------------------------------------- many designs
def test_a_batch_uses_one_container_and_keeps_the_order(tmp_path: Path) -> None:
    solver = Solver(scaled=True)
    problem = Flexure3D(runner=make_runner(tmp_path, solver), discrete=False)
    densities = [design(density=d) for d in (0.9, 0.6, 0.7)]
    batch = [densities[0], np.zeros_like(densities[0]), densities[1], densities[2]]
    results = problem.simulate_batch(batch)
    assert len(solver.calls) == 1
    assert [r.solve_complete for r in results] == [True, False, True, True]
    assert "empty" in results[1].failure
    for density, result in zip(densities, (results[0], *results[2:]), strict=True):
        single = problem.simulate_verbose(density)
        for name in (f.name for f in fields(result)):
            np.testing.assert_equal(getattr(result, name), getattr(single, name), err_msg=name)
    # The solid cube is solved once, to check the reference energies.
    assert [len(call) for call in solver.calls] == [4, 1, 1, 1]
    assert problem.simulate_batch([]) == []


def test_every_design_of_a_batch_can_have_its_own_target(tmp_path: Path) -> None:
    problem = Flexure3D(runner=make_runner(tmp_path, Solver()), **TARGET)
    results = problem.simulate_batch([design()] * 3, targets=[TARGET, {"alpha_rx": 0.2}, {**TARGET, "alpha_tx": 1.0}])
    assert [float(r.objective_values[0]) for r in results] == pytest.approx([0.0, 0.5 / 6, 0.5 / 6])
    with pytest.raises(ValueError, match="3 designs, but 1 targets"):
        problem.simulate_batch([design()] * 3, targets=[TARGET])
    with pytest.raises(ValueError, match="ranks"):
        problem.simulate_batch([design()], targets=[{"ranks": 3}])
    with pytest.raises(ValueError, match="alpha_rx"):
        problem.simulate_batch([design()], targets=[{"alpha_rx": 3.0}])


BAD = 0.6
"""The density of the design that ends the solver in the tests below."""


def is_bad(field: npt.NDArray[np.float64]) -> bool:
    return bool(field.max() == np.float32(BAD))


@pytest.mark.parametrize(
    ("error", "log", "failure", "containers"),
    [
        (failed(1), "Timeout (0:00:10)!\nThread 0x1 (most recent call first):\n", "not solved within 10 s", 2),
        (failed(124), "", "not solved within 10 s", 2),
        (failed(137), "", "not solved within 10 s", 2),
        (TimeoutError("timed out"), "", "not solved within 10 s", 2),
        # A crash can come from the designs before, so the design is tried once more on its own.
        (failed(139), "Segmentation fault\n", "ended without a result: Segmentation fault", 3),
    ],
)
def test_a_design_that_ends_the_solver_does_not_stop_the_others(
    error: Exception, log: str, failure: str, containers: int, tmp_path: Path
) -> None:
    solver = Solver(crash=lambda field, _position: (error, log) if is_bad(field) else None)
    runner = make_runner(tmp_path, solver, timeout=10.0)
    solves = runner.solve([design(density=d) for d in (0.9, BAD, 0.7)], ranks=4)
    assert [s.complete for s in solves] == [True, False, True]
    assert failure in solves[1].failure
    assert all(math.isnan(v) for v in (*solves[1].alpha.values(), *solves[1].stiffness.values()))
    assert len(solver.calls) == containers
    assert not list(tmp_path.glob("engibench-flexure3d-*"))


def test_a_design_that_fails_because_of_the_ones_before_is_solved(tmp_path: Path) -> None:
    solver = Solver(crash=lambda _field, position: (failed(137 + 2), "out of memory\n") if position == 2 else None)  # noqa: PLR2004
    solves = make_runner(tmp_path, solver).solve([design(density=d) for d in (0.9, 0.6, 0.7, 0.8)], ranks=4)
    assert all(s.complete for s in solves)
    assert [len(call) for call in solver.calls] == [5, 3, 1]  # the first with the solid cube


def test_a_motion_that_fails_is_marked(tmp_path: Path) -> None:
    solve, other = make_runner(tmp_path, Solver({**ALPHA, "rx": None})).solve([design(), design()], ranks=4)
    assert not solve.complete
    assert solve.failure == "rx: did not converge"
    assert math.isnan(solve.alpha["rx"])
    assert math.isnan(solve.stiffness["rx"])
    assert solve.alpha["tx"] == pytest.approx(ALPHA["tx"])
    assert not other.complete


def test_a_solver_that_does_not_start_is_an_error(tmp_path: Path) -> None:
    def execute(folder: Path, _argv: list[str]) -> None:
        (folder / "run.log").write_text("mpiexec: not enough slots\n", encoding="utf-8")
        raise failed(1)

    runner = make_runner(tmp_path, execute)
    with pytest.raises(SolverRunError, match="not enough slots"):
        runner.solve([design()], ranks=64)
    assert runner.last_folder is not None
    assert (runner.last_folder / "task.json").is_file()  # kept to find the reason


def test_a_solid_cube_that_cannot_be_solved_is_an_error(tmp_path: Path) -> None:
    solver = Solver(crash=lambda _field, position: (failed(1), "Segmentation fault\n") if position == 0 else None)
    with pytest.raises(SolverRunError, match="Segmentation fault"):
        make_runner(tmp_path, solver).solve([design()], ranks=4)
    assert len(solver.calls) == 1


# ---------------------------------------------------------------- the reference energies
def test_the_energies_of_the_default_mesh_are_shipped(tmp_path: Path) -> None:
    runner = make_runner(tmp_path, Solver())
    solve = runner.solve([design()], ranks=4)[0]
    assert runner.energies_source == "package"
    assert solve.energy["tx"] / solve.alpha["tx"] == pytest.approx(427.82327769)


def test_other_energies_are_solved_once(tmp_path: Path) -> None:
    solver = Solver(solid=2.0)
    runner = make_runner(tmp_path, solver)
    assert runner.solve([design(10)], ranks=4)[0].alpha["tz"] == pytest.approx(0.2)
    assert (runner.energies_source, [len(call) for call in solver.calls]) == ("solved", [2])
    # Another runner finds them on the disk, and checks them.
    runner = make_runner(tmp_path, solver)
    runner.solve([design(10)], ranks=4)
    assert (runner.energies_source, len(solver.calls[-1])) == ("cache", 2)
    runner.solve([design(10)], ranks=4)
    assert (runner.energies_source, len(solver.calls[-1])) == ("cache", 1)
    # They belong to this mesh only.
    runner.solve([design(12)], ranks=4)
    assert runner.energies_source == "solved"


def test_energies_of_another_setup_are_noticed(tmp_path: Path) -> None:
    with pytest.raises(SolverRunError, match="another setup"):
        make_runner(tmp_path, Solver(solid=1.01)).solve([design()], ranks=4)


# ---------------------------------------------------------------- the container
def test_the_container_gets_the_source_the_designs_and_a_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def run(argv: list[str], image: str, **options: Any) -> None:
        mounts = {target: Path(host) for host, target in options["mounts"]}
        folders = sorted(path.name for path in mounts["/flexure/cache"].iterdir())
        calls.append({**options, "image": image, "mounts": mounts, "cache": folders, "line": argv[-1]})
        assert (mounts["/flexure/work"] / "solve_designs.py").is_file()
        Solver()(mounts["/flexure/work"], argv)

    monkeypatch.setattr(container, "run", run)
    runner = FlexureRunner("image", timeout=600.0, work_dir=tmp_path)
    runner.solve([design()], ranks=3)
    runner.solve([design()] * 2, ranks=3)
    first, second = calls
    assert first["image"] == "image"
    assert first["mounts"]["/flexure/src"] == source.COPY
    assert first["cache"] == ["home", "pyop2", "tempdir", "tsfc", "xdg"]
    assert first["env"]["PYTHONPATH"] == "/flexure/src"
    assert first["env"]["TMPDIR"] == "/flexure/cache/tempdir"
    # The solver's own limits end first, then `timeout`, then the one of the container.
    assert "timeout --kill-after=30 3000 mpiexec -n 3 " in second["line"]
    assert second["timeout"] > 3000.0  # noqa: PLR2004
    # The compiled kernels are kept for the next solve, the working folder is not.
    assert second["mounts"]["/flexure/cache"] == first["mounts"]["/flexure/cache"]
    assert second["mounts"]["/flexure/work"] != first["mounts"]["/flexure/work"]
    assert not first["mounts"]["/flexure/work"].exists()


def test_all_ranks_of_a_solve_find_the_same_kernels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If only some ranks have a kernel already, Firedrake waits forever for the others."""
    ranks_with_kernels: list[int] = []
    crash: list[tuple[Exception, str]] = []

    def run(argv: list[str], _image: str, **options: Any) -> None:
        mounts = {target: Path(host) for host, target in options["mounts"]}
        kernels = mounts["/flexure/cache"] / "tempdir"
        ranks_with_kernels.append(len(list(kernels.iterdir())))
        for rank in range(int(argv[2].split("mpiexec -n ")[1].split()[0])):
            (kernels / f"pyop2_rank_{rank}").mkdir(exist_ok=True)
        Solver(crash=lambda _field, _position: crash.pop() if crash else None)(mounts["/flexure/work"], argv)

    monkeypatch.setattr(container, "run", run)
    runner = FlexureRunner("image", work_dir=tmp_path)
    for ranks in (4, 16, 4, 16):
        assert runner.solve([design()], ranks=ranks)[0].complete
    assert ranks_with_kernels == [0, 0, 4, 16]
    # A solve that was stopped may have left the ranks with different kernels.
    crash.append((failed(1), "Timeout (0:30:00)!\n"))
    assert not runner.solve([design()], ranks=16)[0].complete
    for ranks in (16, 4):
        assert runner.solve([design()], ranks=ranks)[0].complete
    assert ranks_with_kernels[4:] == [16, 0, 4]


def test_the_command_goes_through_mpiexec_with_a_time_limit() -> None:
    shell, option, line = runner_module.command(["python3", "a script.py"], 3, 1234567.5)
    assert (shell, option) == ("bash", "-c")
    assert line == (
        "exec timeout --kill-after=30 1234567.5 mpiexec -n 3 bash /flexure/src/flexure_to/mpi_rank_cache.sh "
        "python3 'a script.py' >/flexure/work/run.log 2>&1"
    )


def test_the_run_file_states_the_settings() -> None:
    yaml = pytest.importorskip("yaml")
    settings = simulation_settings(32, binary=True)
    read = yaml.safe_load(run_file(settings, "comment"))
    assert {f"{section}.{key}": value for section, entries in read.items() for key, value in entries.items()} == settings


# ---------------------------------------------------------------- the script inside the container
class Motion:
    """Stands in for flexure_to's solver of one motion: the energy is a formula of the density."""

    made: int = 0

    def __init__(self, config: Any, model: Any, name: str) -> None:
        type(self).made += 1
        self.config, self.model, self.name = config, model, name

    def reset_cache(self) -> None:
        """Nothing to do here."""

    def forward_adaptive(self, scale: float, *_steps: float) -> tuple[list[float], float, int, list[tuple[float, float]]]:
        assert scale == load(self.name)
        if self.name == "ry" and self.model.density.min() < 0.0:
            raise RuntimeError("ramp did not reach full load")
        # The tolerance stands for everything that depends on the settings.
        energy = float(self.model.density.mean()) * scale + self.config.linear_rtol
        return [1.0], energy, 1, [(1.0, energy)]


class Model:
    """Stands in for flexure_to's mesh with the six solvers."""

    made: int = 0

    def __init__(self, config: Any) -> None:
        type(self).made += 1
        assert config.filter_radius < 1.0  # the filter takes longer than a solve and is not used
        self.config, self.mesh, self.W0 = config, "mesh", None
        self.motions = {m: Motion(config, self, m) for m in MOTIONS}

    def set_rho_grid(self, density: npt.NDArray[np.float64]) -> None:
        self.density = density


@pytest.fixture
def in_container(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Makes `solve_designs.main` run here. Returns the time limits that it sets."""
    for name in ("evaluate", "params", "solver", "loop", "model"):
        source.host_module(name)
    cleaned: list[Any] = []
    petsc, mpi = ModuleType("firedrake.petsc"), ModuleType("mpi4py")
    petsc.garbage_cleanup = cleaned.append  # type: ignore[attr-defined]
    world = SimpleNamespace(rank=0, size=1)
    mpi.MPI = SimpleNamespace(COMM_WORLD=world)  # type: ignore[attr-defined]
    modules = {"firedrake": ModuleType("firedrake"), "firedrake.petsc": petsc, "mpi4py": mpi}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(source.host_module("model"), "Model", Model)
    monkeypatch.setattr(
        source.host_module("solver"), "build_motions", lambda config, model: {m: Motion(config, model, m) for m in MOTIONS}
    )
    limits: list[float] = []
    monkeypatch.setattr(solve_designs, "limit", limits.append)
    monkeypatch.setattr(Motion, "made", 0)
    monkeypatch.setattr(Model, "made", 0)
    return limits


def test_the_script_gives_every_design_its_own_solvers(in_container: list[float], tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    binary, density = (design(8) >= 0.5).astype(float), design(8)  # noqa: PLR2004
    given: list[npt.NDArray[Any]] = [np.ones((8, 8, 8)), density, binary, density]
    runner_module.write_designs(tmp_path, given, [900.0, 20.0, 20.0, 20.0])
    solve_designs.main(tmp_path)
    results = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(tmp_path.glob("result-*.json"))]
    assert (Model.made, Motion.made, len(results)) == (1, 4 * 6, 4)
    for field, result in zip(given, results, strict=True):
        rtol = 1e-6 if np.isin(field, (0, 1)).all() else 1e-8
        energies = {m: float(field.mean(dtype=float)) * load(m) + rtol for m in MOTIONS}
        assert result["failures"] == {}
        assert result["W"] == pytest.approx(energies, rel=1e-12)
    assert results[1] == results[3]
    setup, last = runner_module.SETUP_LIMIT_S, solve_designs.EXIT_LIMIT_S
    assert in_container == [setup, 900.0, setup, 20.0, setup, 20.0, setup, 20.0, setup, last]


def test_the_script_and_the_runner_fit_together(
    in_container: list[float], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("yaml")

    def execute(folder: Path, _argv: list[str]) -> None:
        solve_designs.main(folder)
        (folder / "run.log").write_text(capsys.readouterr().out, encoding="utf-8")

    runner = make_runner(tmp_path, execute, timeout=30.0)
    good, bad = design(8), design(8)
    bad[0, 0, 0] = -1.0  # what the stand-in refuses to solve in ry
    first, second, third = runner.solve([good, bad, good], ranks=4)
    assert (first.alpha["tx"], first.complete) == (pytest.approx(0.675), True)
    assert (second.failure, math.isnan(second.alpha["ry"])) == ("ry: ramp did not reach full load", True)
    assert third == first
    assert runner.energies_source == "solved"


# ---------------------------------------------------------------- optimize
class Optimizer:
    """Stands in for `flexure_to run`: writes a history and snapshots for the given number of cycles."""

    def __init__(self, cycles: int, *, stopped: str | None = "n_cycles", error: Exception | None = None) -> None:
        self.cycles, self.stopped, self.error = cycles, stopped, error
        self.line, self.run_file = "", ""
        self.start: npt.NDArray[np.float64] | None = None

    def density(self, cycle: int, n: int) -> npt.NDArray[np.float64]:
        out = np.full((n, n, n), 1.0 - 0.1 * cycle)
        out[:, :, 0] = 0.2
        return out

    def __call__(self, folder: Path, argv: list[str]) -> None:
        self.line, self.run_file = argv[-1], (folder / "run.yaml").read_text(encoding="utf-8")
        if (folder / "start.npz").is_file():
            with np.load(folder / "start.npz") as data:
                self.start = data["x_grid"]
        n = int(self.run_file.split("  n: ")[1].split()[0])
        run = folder / "run"
        run.mkdir()
        (folder / "run.log").write_text(f"{OPTIMIZATION_STARTED}: ...\nlast words\n", encoding="utf-8")
        rows = []
        for cycle in range(1, self.cycles + 1):
            rows.append({"cycle": cycle, **{f"alpha_{m}": a * cycle for m, a in ALPHA.items()}})
            np.savez(run / f"cycle_{cycle:03d}.npz", rho_grid=self.density(cycle, n))
            with (run / "history.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        if self.stopped is not None:
            failure = {"cycle": self.cycles + 1, "exception": "RampFailure", "cause": "DIVERGED_LINEAR_SOLVE"}
            end_state = {"stopped": self.stopped, "failure": failure if self.stopped == "failure" else None}
            (run / "summary.json").write_text(json.dumps({"end_state": end_state}), encoding="utf-8")
        if self.error is not None:
            raise self.error


def test_optimize_returns_the_last_design_and_one_step_per_cycle(tmp_path: Path) -> None:
    optimizer = Optimizer(3)
    problem = Flexure3D(runner=make_runner(tmp_path, optimizer), n=8, n_cycles=3, **TARGET)
    best, history = problem.optimize()
    assert problem.design_space.contains(best)
    np.testing.assert_array_equal(best, optimizer.density(3, 8) >= 0.5)  # noqa: PLR2004
    assert [step.step for step in history] == [1, 2, 3]
    # The stand-in has the target in the first cycle and twice the target in the second.
    assert [float(step.obj_values[0]) for step in history[:2]] == pytest.approx([0.0, 1.0])
    assert history[1].alpha == pytest.approx({m: 2 * a for m, a in ALPHA.items()})
    assert "run /flexure/work/run.yaml --out /flexure/work/run >" in optimizer.line
    assert optimizer.start is None
    continuous, _ = problem.optimize(config={"discrete": False})
    np.testing.assert_allclose(continuous, optimizer.density(3, 8), rtol=1e-6)


def test_optimize_asks_for_the_targets_of_the_compliant_motions(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    optimizer = Optimizer(1)
    problem = Flexure3D(runner=make_runner(tmp_path, optimizer), n=8, compliant=("rz", "tx"), seed=7, **TARGET)
    problem.optimize(config={"initial_design": "random", "n_cycles": 5})
    read = yaml.safe_load(optimizer.run_file)
    assert read["motion"]["compliant_dofs"] == ["tx", "rz"]
    assert read["optimise"] == {
        "se_constraints": [ALPHA["tx"], 0.05, 0.05, 0.05, 0.05, ALPHA["rz"]],
        "n_cycles": 5,
        "initial_design": "random",
        "initial_design_params": {"seed": 7.0},
    }
    for value in ((), "rx", ("rx", "rx"), ("xx",), MOTIONS):
        with pytest.raises(ValueError, match="compliant"):
            Flexure3D(compliant=value)
    with pytest.raises(ValueError, match="initial_design"):
        Flexure3D(initial_design="hollow_cube")


def test_optimize_starts_from_the_given_design(tmp_path: Path) -> None:
    optimizer = Optimizer(1)
    problem = Flexure3D(runner=make_runner(tmp_path, optimizer), n=8)
    start = (design(8) >= 0.5).astype(np.float32)  # noqa: PLR2004
    problem.optimize(start)
    assert "--init-from /flexure/work/start.npz" in optimizer.line
    assert optimizer.start is not None
    # The optimiser's variable has a lower bound.
    np.testing.assert_array_equal(optimizer.start, np.where(start > 0, 1.0, np.float32(MIN_DENSITY)))
    with pytest.raises(ValueError, match="shape"):
        problem.optimize(design(16))


@pytest.mark.parametrize(
    ("optimizer", "cycles", "failure"),
    [
        (Optimizer(2, stopped="failure"), 2, "cycle 3 could not be solved: DIVERGED_LINEAR_SOLVE"),
        (Optimizer(2, stopped=None, error=failed(124)), 2, "stopped after the limit of 43200 s"),
        (Optimizer(2, stopped=None, error=failed(1)), 2, "the optimiser ended early: last words"),
        (Optimizer(0, stopped="failure"), 0, "cycle 1 could not be solved"),
        (Optimizer(0, stopped=None, error=TimeoutError("...")), 0, "stopped after the limit"),
    ],
)
def test_an_unfinished_optimisation_is_returned_and_marked(
    optimizer: Optimizer, cycles: int, failure: str, tmp_path: Path
) -> None:
    problem = Flexure3D(runner=make_runner(tmp_path, optimizer), n=8, discrete=False)
    with pytest.warns(RuntimeWarning, match=f"ended after {cycles} cycles"):
        best, history = problem.optimize()
    # Without a single cycle, the design is the one that the run started from.
    expected = optimizer.density(cycles, 8) if cycles else np.ones((8, 8, 8))
    np.testing.assert_allclose(best, expected, rtol=1e-6)
    assert len(history) == cycles
    result = problem.optimize_verbose()
    assert (result.finished, failure in result.failure) == (False, True)


def test_a_converged_optimisation_is_finished(tmp_path: Path) -> None:
    problem = Flexure3D(runner=make_runner(tmp_path, Optimizer(2, stopped="converged")), n=8)
    assert problem.optimize_verbose().finished


def test_a_snapshot_that_is_cut_off_is_left_out(tmp_path: Path) -> None:
    optimizer = Optimizer(3, stopped=None, error=failed(137))

    def execute(folder: Path, argv: list[str]) -> None:
        try:
            optimizer(folder, argv)
        finally:
            snapshot = folder / "run" / "cycle_003.npz"
            snapshot.write_bytes(snapshot.read_bytes()[:500])

    result = Flexure3D(runner=make_runner(tmp_path, execute), n=8).optimize_verbose()
    assert len(result.history) == 2  # noqa: PLR2004
    np.testing.assert_allclose(result.density, optimizer.density(2, 8), rtol=1e-6)


def test_an_optimiser_that_does_not_start_is_an_error(tmp_path: Path) -> None:
    def execute(folder: Path, _argv: list[str]) -> None:
        (folder / "run.log").write_text("[cli] config error: no Firedrake environment\n", encoding="utf-8")
        raise failed(2)

    with pytest.raises(SolverRunError, match="no Firedrake environment"):
        Flexure3D(runner=make_runner(tmp_path, execute), n=8).optimize()


def test_the_start_is_the_one_of_flexure_to() -> None:
    """Without a cycle, `optimize` returns the start, which flexure_to makes itself."""
    params = pytest.importorskip("yaml") and source.host_module("params")
    for start, seed in (("solid", 0), ("random", 5)):
        settings = optimization_settings(6, {"rx": 0.1}, n_cycles=1, initial_design=start, seed=seed)
        config, _ = params.resolve_mapping(settings)
        expected = source.host_module("model").initial_design(config, 6).reshape(6, 6, 6)
        np.testing.assert_array_equal(starting_density(6, initial_design=start, seed=seed), expected)


def dataset_row(**changes: Any) -> dict[str, Any]:
    """The columns of a dataset row that describe its request."""
    return {
        "optimal_design": np.ones((32, 32, 32)).tolist(),
        **TARGET,
        **{f"compliant_{m}": m in ("rx", "rz") for m in MOTIONS},
        **{f"cap_{m}": {"rx": 0.11, "rz": 0.06}.get(m) for m in MOTIONS},
        "cycles_requested": 80,
        "initial_design": "solid",
        "seed": None,
        "ranks": 16,
        **changes,
    }


def test_a_dataset_row_becomes_the_configuration_of_its_request() -> None:
    config = Flexure3D.config_of_row(dataset_row())
    assert config == {
        **TARGET,
        "alpha_rx": 0.11,
        "alpha_rz": 0.06,
        "n": 32,
        "compliant": ("rx", "rz"),
        "n_cycles": 80,
        "initial_design": "solid",
        "seed": 0,
        "ranks": 16,
    }
    assert Flexure3D(**Flexure3D.config_of_row(dataset_row(initial_design="random", seed=24476444))).config.seed == 24476444  # noqa: PLR2004


# ---------------------------------------------------------------- the rest of the problem
def test_random_design_and_render() -> None:
    rows = [{"optimal_design": (design() >= 0.5).astype(float).tolist()}, {"optimal_design": design().tolist()}]  # noqa: PLR2004
    problem = Flexure3D(seed=1, dataset={"train": rows})
    sample, index = problem.random_design()
    assert problem.design_space.contains(sample)
    np.testing.assert_array_equal(sample, np.asarray(rows[index]["optimal_design"], dtype=np.float32))
    assert isinstance(problem.render(sample), Figure)


def test_the_design_space_follows_the_mesh() -> None:
    assert Flexure3D(n=16).design_space.shape == (16, 16, 16)
    problem = Flexure3D()
    assert problem.conditions_keys == [f"alpha_{m}" for m in MOTIONS]
    assert not problem.check_constraints(design(), {})
    assert problem.check_constraints(design(), {"alpha_tx": 2.0})


def test_symmetry_of_designs_and_responses() -> None:
    x = np.arange(27).reshape(3, 3, 3)
    assert transform_design(x, "mirror_x")[0, 0, 0] == x[0, 0, 2]
    assert transform_design(x, "swap_xy")[0, 1, 2] == x[0, 2, 1]
    assert transform_response(ALPHA, "swap_xy") == {**ALPHA, "tx": 0.8, "ty": 0.5, "rx": 0.6, "ry": 0.1}


def test_shared_suite_policy() -> None:
    policy = problem_test_policy(Flexure3D)
    assert policy.slow
    assert not policy.exercise_optimization


def test_thresholding_fills_contacts_and_removes_islands() -> None:
    density = np.zeros((8, 8, 8), dtype=np.float32)
    density[:, 3:5, 3:5] = 1.0  # a column from the bottom to the top
    density[2:4, 0, 0] = 1.0  # an island
    density[4, 5, 5] = 1.0  # touches the column only along an edge
    discrete = Flexure3D(n=8).discretize(density)
    assert not discrete.design[2:4, 0, 0].any()
    assert discrete.design[4, 5, 5] == 1.0
    assert discrete.design[4, 4:6, 4:6].sum() == 3  # noqa: PLR2004 (the two cells, and one that connects them)
    assert (discrete.thresholded_fraction, discrete.repaired_fraction) == (0.0, 3 / 8**3)  # two removed, one added
    again = Flexure3D(n=8).discretize(discrete.design)
    np.testing.assert_array_equal(again.design, discrete.design)


def test_the_run_files_pass_the_check_of_flexure_to(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    runner_module.write_designs(tmp_path, [design()], [1.0])
    params = source.host_module("params")
    for name, rtol in (("binary", 1e-6), ("density", 1e-8)):
        config, _ = params.resolve(str(tmp_path / f"{name}.yaml"))
        assert (config.n, config.regime, config.linear_max_it, config.linear_rtol) == (32, "linear", LINEAR_MAX_IT, rtol)
    settings = optimization_settings(32, {"rz": 0.1, "tx": 0.2}, n_cycles=80, initial_design="random", seed=3)
    (tmp_path / "run.yaml").write_text(run_file(settings, "comment"), encoding="utf-8")
    config, _ = params.resolve(str(tmp_path / "run.yaml"))
    assert dict(config.active_se_constraints) == {"tx": 0.2, "rz": 0.1}
    assert (config.n_cycles, config.filter_radius, config.x_min) == (80, 3.2, MIN_DENSITY)


# ---------------------------------------------------------------- with the dataset of the Hub
@pytest.mark.slow
def test_reference_value_belongs_to_the_row_that_the_shared_suite_draws() -> None:
    """The shared suite solves a random row with seed 1. Another dataset means another row and another value."""
    path = Path(__file__).parent / "reference" / "simulate" / f"{problem_id(Flexure3D)}.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    problem = Flexure3D(seed=1)
    _, index = problem.random_design()
    row = problem.dataset["train"][index]
    target = {m: getattr(problem.config, f"alpha_{m}") for m in MOTIONS}
    stored = alpha_error({m: row[f"alpha_{m}"] for m in MOTIONS}, target)
    np.testing.assert_allclose(reference["performance"], [stored], rtol=reference["rtol"])


@pytest.mark.slow
def test_stored_discrete_designs_come_back_unchanged() -> None:
    problem = Flexure3D()
    for split in problem.dataset:
        for row in problem.dataset[split]:
            stored = np.asarray(row["optimal_design"], dtype=np.float32)
            discrete = problem.discretize(stored)
            np.testing.assert_array_equal(discrete.design, stored, err_msg=row["sample_id"])
            assert discrete.printable == row["gate_ok"], row["sample_id"]
            thresholded = problem.discretize(np.asarray(row["optimal_design_continuous"], dtype=np.float32))
            np.testing.assert_array_equal(thresholded.design, stored, err_msg=row["sample_id"])


@pytest.mark.slow
def test_every_row_gives_a_valid_configuration() -> None:
    problem = Flexure3D()
    for split in problem.dataset:
        for row in problem.dataset[split]:
            assert Flexure3D(**problem.config_of_row(row)).config.ranks == row["ranks"]
