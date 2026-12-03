"""Tests of the Flexure3D problem without a container.

Most tests replace flexure_to by the small stand-in below, because the real one is not
public yet, and the container by a function. The tests that need the real flexure_to are
skipped unless FLEXURE_TO_FIXTURES_DIR names a clone of TO_fixtures.
"""

from collections.abc import Callable, Iterator
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib as mpl
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pytest

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model import runner as runner_module
from engibench.problems.flexure3d.model import source
from engibench.problems.flexure3d.model.runner import FlexureRunner
from engibench.problems.flexure3d.model.runner import SolverRunError
from engibench.problems.flexure3d.model.settings import LINEAR_MAX_IT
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

REAL_SOURCE = os.environ.get(source.SOURCE_VARIABLE)
"""The real flexure_to, if there is one; the fixture `flexure_to` changes the variable."""

STAND_IN = {
    "__init__.py": '__version__ = "1.5.2"\n',
    "cli.py": "",
    "evaluate.py": """
from types import SimpleNamespace
import numpy as np
def exported_geometry(rho, cutoff, *, pitch):
    solid = np.transpose(np.asarray(rho) >= cutoff, (2, 1, 0))
    if not solid.any():
        raise ValueError("the exporter's kept set is empty; nothing to solve")
    return SimpleNamespace(solid=solid, pitch=pitch)
""",
    "export.py": """
from types import SimpleNamespace
def printability_gate(geometry):
    ok = float(geometry.solid.mean()) < 0.95
    return SimpleNamespace(to_dict=lambda: {"ok": ok, "checks": {"connectivity": {"ok": True}, "solid_fraction": {"ok": ok}}})
""",
}

ALPHA = {"tx": 0.5, "ty": 0.8, "tz": 0.4, "rx": 0.1, "ry": 0.6, "rz": 0.5}
Execute = Callable[[Path, list[str]], None]


def forget_flexure_to() -> None:
    for name in [name for name in sys.modules if name.split(".")[0] == "flexure_to"]:
        del sys.modules[name]


@pytest.fixture(autouse=True)
def _clean_up() -> Iterator[None]:
    forget_flexure_to()
    yield
    forget_flexure_to()
    plt.close("all")


@pytest.fixture
def flexure_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with the stand-in, selected by the environment variable."""
    folder = tmp_path / "source"
    (folder / "flexure_to").mkdir(parents=True)
    for name, text in STAND_IN.items():
        (folder / "flexure_to" / name).write_text(text, encoding="utf-8")
    monkeypatch.setenv(source.SOURCE_VARIABLE, str(folder))
    return folder


def design(n: int = 32) -> npt.NDArray[np.float32]:
    """A density with three quarters of the cells above the cutoff."""
    density = np.full((n, n, n), 0.8, dtype=np.float32)
    density[:, :, : n // 4] = 0.3
    return density


def report(folder: Path, alpha: dict[str, float | None], solid: float = 1.0) -> dict[str, Any]:
    """What flexure_to writes for a design with these alphas."""
    grid = json.loads((folder / "w0_grid.json").read_text(encoding="utf-8"))["motions"]
    w0 = {m: grid[m]["W0"][0] for m in MOTIONS}
    energy = {m: None if a is None else a * w0[m] for m, a in alpha.items()}
    return {
        "fields": {
            "continuum": {
                "alpha": alpha,
                "K": {m: None if w is None else 2 * w for m, w in energy.items()},
                "W": energy,
                "failures": {m: {"message": "did not\nconverge"} for m, a in alpha.items() if a is None},
            },
            "raw": {"W": {m: solid * w for m, w in w0.items()}},
        }
    }


class Solver:
    """Stands in for the container: answers every solve, and keeps what it was given."""

    def __init__(self, alpha: dict[str, float | None] | None = None, *, solid: float = 1.0) -> None:
        self.alpha, self.solid = alpha or dict(ALPHA), solid
        self.designs: list[npt.NDArray[np.float64]] = []
        self.run_files: list[str] = []

    def __call__(self, folder: Path, _argv: list[str]) -> None:
        with np.load(folder / "design.npz") as data:
            self.designs.append(data["rho_grid"])
        self.run_files.append((folder / "run.yaml").read_text(encoding="utf-8"))
        (folder / "evaluation.json").write_text(json.dumps(report(folder, self.alpha, self.solid)), encoding="utf-8")


def make_runner(tmp_path: Path, execute: Execute, **options: Any) -> FlexureRunner:
    return FlexureRunner("image", energies_dir=tmp_path / "energies", work_dir=tmp_path, execute=execute, **options)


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
@pytest.mark.usefixtures("flexure_to")
def test_simulate_solves_the_thresholded_design(tmp_path: Path) -> None:
    solver = Solver()
    problem = Flexure3D(runner=make_runner(tmp_path, solver))
    target = {f"alpha_{m}": a for m, a in ALPHA.items()}
    result = problem.simulate_verbose(design(), {**target, "alpha_rx": 0.2})
    assert result.objective_values == pytest.approx([0.5 / 6])
    assert result.alpha == ALPHA
    assert result.stiffness["tz"] == pytest.approx(2 * 0.4 * 2094.326, rel=1e-5)
    assert (result.solve_complete, result.failure, result.printable, result.failed_print_checks) == (True, "", True, ())
    assert result.solid_fraction == 0.75  # noqa: PLR2004
    (solved,) = solver.designs
    np.testing.assert_array_equal(solved, design() >= 0.5)  # noqa: PLR2004
    assert "linear_rtol: 1.0e-06" in solver.run_files[0]
    assert problem.simulate(design(), target) == pytest.approx([0.0])


@pytest.mark.usefixtures("flexure_to")
def test_simulate_solves_the_density_itself_if_asked(tmp_path: Path) -> None:
    solver = Solver()
    problem = Flexure3D(runner=make_runner(tmp_path, solver), discrete=False)
    result = problem.simulate_verbose(design())
    np.testing.assert_array_equal(solver.designs[0], design())
    assert "linear_rtol" not in solver.run_files[0]
    assert result.solid_fraction == pytest.approx(0.675)
    assert result.printable  # the check is always one of the thresholded design


@pytest.mark.usefixtures("flexure_to")
def test_the_cutoff_decides_what_is_solid(tmp_path: Path) -> None:
    solver = Solver()
    result = Flexure3D(runner=make_runner(tmp_path, solver)).simulate_verbose(design(), {"cutoff": 0.2})
    assert (result.solid_fraction, result.printable, result.failed_print_checks) == (1.0, False, ("solid_fraction",))


@pytest.mark.usefixtures("flexure_to")
@pytest.mark.parametrize("config", [{}, {"discrete": False}])
def test_an_empty_design_is_a_result_and_not_an_error(config: dict[str, Any], tmp_path: Path) -> None:
    solver = Solver()
    problem = Flexure3D(runner=make_runner(tmp_path, solver), **config)
    result = problem.simulate_verbose(np.zeros((32, 32, 32), dtype=np.float32))
    assert not solver.designs  # nothing to solve
    assert (result.solve_complete, result.printable, result.solid_fraction) == (False, False, 0.0)
    assert "empty" in result.failure
    assert all(math.isnan(a) for a in result.alpha.values())
    assert np.isfinite(result.objective_values).all()


@pytest.mark.usefixtures("flexure_to")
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


# ---------------------------------------------------------------- the solver's answers
@pytest.mark.usefixtures("flexure_to")
def test_a_motion_that_fails_is_marked(tmp_path: Path) -> None:
    def execute(folder: Path, argv: list[str]) -> None:
        Solver({**ALPHA, "rx": None})(folder, argv)
        raise RuntimeError("Container command failed with exit code 3:\n...")  # flexure_to's code for this case

    solve = make_runner(tmp_path, execute).solve(design(), binary=False, ranks=4)
    assert not solve.complete
    assert solve.failure == "rx: did not converge"
    assert math.isnan(solve.alpha["rx"])
    assert math.isnan(solve.stiffness["rx"])
    assert solve.alpha["tx"] == ALPHA["tx"]


@pytest.mark.usefixtures("flexure_to")
@pytest.mark.parametrize(
    ("error", "log", "failure"),
    [
        (
            RuntimeError("Container command failed with exit code 124:\n"),
            "[eval] field continuum: 4096 cells\n",
            "not solved within",
        ),
        (RuntimeError("Container command failed with exit code 137:\n"), "", "not solved within"),
        (TimeoutError("timed out"), "", "not solved within"),
        (RuntimeError("... exit code 1:"), "[eval] field continuum: ...\nSegmentation fault\n", "Segmentation fault"),
    ],
)
def test_a_solve_without_a_report_is_a_result(error: Exception, log: str, failure: str, tmp_path: Path) -> None:
    def execute(folder: Path, _argv: list[str]) -> None:
        (folder / "run.log").write_text(log, encoding="utf-8")
        raise error

    runner = make_runner(tmp_path, execute)
    solve = runner.solve(design(), binary=True, ranks=4)
    assert not solve.complete
    assert failure in solve.failure
    assert runner.last_folder is not None
    assert not runner.last_folder.exists()


@pytest.mark.usefixtures("flexure_to")
def test_a_solver_that_does_not_start_is_an_error(tmp_path: Path) -> None:
    def execute(folder: Path, _argv: list[str]) -> None:
        (folder / "run.log").write_text("mpiexec: not enough slots\n", encoding="utf-8")
        raise RuntimeError("exit code 1:")

    runner = make_runner(tmp_path, execute)
    with pytest.raises(SolverRunError, match="not enough slots"):
        runner.solve(design(), binary=True, ranks=64)
    assert runner.last_folder is not None
    assert (runner.last_folder / "run.yaml").is_file()  # kept to find the reason


# ---------------------------------------------------------------- the reference energies
@pytest.mark.usefixtures("flexure_to")
def test_the_energies_of_the_default_mesh_are_shipped(tmp_path: Path) -> None:
    solver = Solver()
    runner = make_runner(tmp_path, solver)
    assert runner.reference_energies(32, 4)["tx"] == pytest.approx(427.82327769)
    assert (runner.energies_source, solver.designs) == ("package", [])


def test_other_energies_are_solved_once(flexure_to: Path, tmp_path: Path) -> None:
    solver = Solver(dict(zip(MOTIONS, (3.0, 3.0, 9.0, 5.0, 5.0, 2.0), strict=True)))
    runner = make_runner(tmp_path, solver)
    energies = runner.reference_energies(10, 4)
    assert (energies["tz"], runner.energies_source) == (9.0, "solved")
    np.testing.assert_array_equal(solver.designs[0], np.ones((10, 10, 10)))
    # Another runner finds them on the disk.
    runner = make_runner(tmp_path, solver)
    assert (runner.reference_energies(10, 4), runner.energies_source, len(solver.designs)) == (energies, "cache", 1)
    # They belong to this mesh and this version of flexure_to only.
    runner.reference_energies(12, 4)
    assert (runner.energies_source, len(solver.designs)) == ("solved", 2)
    (flexure_to / "flexure_to" / "__init__.py").write_text('__version__ = "9"\n', encoding="utf-8")
    forget_flexure_to()
    runner.reference_energies(10, 4)
    assert (runner.energies_source, len(solver.designs)) == ("solved", 3)


@pytest.mark.usefixtures("flexure_to")
def test_energies_of_another_setup_are_noticed(tmp_path: Path) -> None:
    with pytest.raises(SolverRunError, match="another setup"):
        make_runner(tmp_path, Solver(solid=1.01)).solve(design(), binary=True, ranks=4)


# ---------------------------------------------------------------- the container
def test_the_container_gets_the_source_the_design_and_a_cache(
    flexure_to: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def run(argv: list[str], image: str, **options: Any) -> None:
        mounts = {target: Path(host) for host, target in options["mounts"]}
        folders = sorted(path.name for path in mounts["/flexure/cache"].iterdir())
        calls.append({**options, "image": image, "mounts": mounts, "cache": folders})
        Solver()(mounts["/flexure/work"], argv)

    monkeypatch.setattr(container, "run", run)
    runner = FlexureRunner("image", timeout=600.0, work_dir=tmp_path)
    runner.solve(design(), binary=True, ranks=3)
    runner.solve(design(), binary=True, ranks=3)
    first, second = calls
    assert first["image"] == "image"
    assert first["mounts"]["/flexure/src"] == flexure_to.resolve()
    assert first["cache"] == ["home", "pyop2", "tempdir", "tsfc", "xdg"]
    assert first["env"]["PYTHONPATH"] == "/flexure/src"
    assert first["env"]["TMPDIR"] == "/flexure/cache/tempdir"
    assert first["timeout"] > 600.0  # noqa: PLR2004 (the solver's own limit ends first)
    # The compiled kernels are kept for the next solve, the working folder is not.
    assert second["mounts"]["/flexure/cache"] == first["mounts"]["/flexure/cache"]
    assert second["mounts"]["/flexure/work"] != first["mounts"]["/flexure/work"]
    assert not first["mounts"]["/flexure/work"].exists()


@pytest.mark.usefixtures("flexure_to")
def test_all_ranks_of_a_solve_find_the_same_kernels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If only some ranks have a kernel already, Firedrake waits forever for the others."""
    ranks_with_kernels: list[int] = []
    error: Exception | None = None

    def run(argv: list[str], _image: str, **options: Any) -> None:
        mounts = {target: Path(host) for host, target in options["mounts"]}
        kernels = mounts["/flexure/cache"] / "tempdir"
        ranks_with_kernels.append(len(list(kernels.iterdir())))
        for rank in range(int(argv[2].split("mpiexec -n ")[1].split()[0])):
            (kernels / f"pyop2_rank_{rank}").mkdir(exist_ok=True)
        if error is not None:
            raise error
        Solver()(mounts["/flexure/work"], argv)

    monkeypatch.setattr(container, "run", run)
    runner = FlexureRunner("image", work_dir=tmp_path)
    for ranks in (4, 16, 4, 16):
        assert runner.solve(design(), binary=True, ranks=ranks).complete
    assert ranks_with_kernels == [0, 0, 4, 16]
    # A solve that was stopped may have left the ranks with different kernels.
    error = RuntimeError("Container command failed with exit code 124:")
    assert not runner.solve(design(), binary=True, ranks=16).complete
    error = None
    for ranks in (16, 4):
        assert runner.solve(design(), binary=True, ranks=ranks).complete
    assert ranks_with_kernels[4:] == [16, 0, 4]


def test_the_command_goes_through_mpiexec_with_a_time_limit() -> None:
    shell, option, line = runner_module.command(3, 600.0)
    assert (shell, option) == ("bash", "-c")
    assert line == (
        "exec timeout --kill-after=30 600 mpiexec -n 3 bash /flexure/src/flexure_to/mpi_rank_cache.sh "
        "python3 -m flexure_to.cli evaluate --run /flexure/work --from /flexure/work/design.npz --geometry raw --cutoff 0 "
        "--out /flexure/work/evaluation.json >/flexure/work/run.log 2>&1"
    )


def test_the_run_file_states_the_settings() -> None:
    yaml = pytest.importorskip("yaml")
    settings = simulation_settings(32, binary=True)
    read = yaml.safe_load(run_file(settings, "comment"))
    assert {f"{section}.{key}": value for section, entries in read.items() for key, value in entries.items()} == settings


def test_a_missing_source_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(source.SOURCE_VARIABLE, raising=False)
    with pytest.raises(FileNotFoundError, match="Set the environment variable FLEXURE_TO_FIXTURES_DIR"):
        Flexure3D().simulate(design())
    monkeypatch.setenv(source.SOURCE_VARIABLE, str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"no flexure_to/cli\.py"):
        source.source_dir()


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


# ---------------------------------------------------------------- with the real flexure_to
@pytest.fixture
def _real_flexure_to(monkeypatch: pytest.MonkeyPatch) -> None:
    if not REAL_SOURCE:
        pytest.skip("FLEXURE_TO_FIXTURES_DIR does not name a clone of TO_fixtures")
    pytest.importorskip("scipy")
    monkeypatch.setenv(source.SOURCE_VARIABLE, REAL_SOURCE)


@pytest.mark.usefixtures("_real_flexure_to")
def test_thresholding_fills_contacts_and_removes_islands() -> None:
    density = np.zeros((8, 8, 8), dtype=np.float32)
    density[:, 3:5, 3:5] = 1.0  # a column from the bottom to the top
    density[2:4, 0, 0] = 1.0  # an island
    density[4, 5, 5] = 1.0  # touches the column only along an edge
    discrete = Flexure3D(n=8).discretize(density)
    assert not discrete.design[2:4, 0, 0].any()
    assert discrete.design[4, 5, 5] == 1.0
    assert discrete.design[4, 4:6, 4:6].sum() == 3  # noqa: PLR2004 (the two cells, and one that connects them)
    again = Flexure3D(n=8).discretize(discrete.design)
    np.testing.assert_array_equal(again.design, discrete.design)


@pytest.mark.usefixtures("_real_flexure_to")
def test_the_run_file_passes_the_check_of_flexure_to(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    for binary in (True, False):
        runner_module.write_inputs(tmp_path, design(), dict.fromkeys(MOTIONS, 1.0), binary=binary)
        config, _ = source.host_module("params").resolve(str(tmp_path / "run.yaml"))
        assert (config.n, config.regime, config.linear_max_it) == (32, "linear", LINEAR_MAX_IT)
        assert config.linear_rtol == (1e-6 if binary else 1e-8)
        loads = {m: 2.0 if m.startswith("t") else 0.1 for m in MOTIONS}
        read = source.host_module("evaluate")._w0_from_grid(str(tmp_path), loads)  # noqa: SLF001
        assert read == dict.fromkeys(MOTIONS, 1.0)


@pytest.mark.slow
@pytest.mark.usefixtures("_real_flexure_to")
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
