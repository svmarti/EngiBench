# ruff: noqa: INP001  (a stand-alone script for one batch job, not part of a package)
"""Do `Flexure3D.simulate_batch` and `Flexure3D.optimize` work on Euler, with the copy of flexure_to?

`check_job.sh` runs this in a batch job with the Python environment that has EngiBench
installed. The designs and the expected responses are rows in the store.

Modes: `smoke` (coarse meshes, minutes), `full` (the cases of task T07), and `branch` (task T09):
a clean checkout of the branch for the pull request, installed into a fresh environment, without
the tools. It checks where EngiBench and flexure_to are imported from, simulates and optimises on
coarse meshes, and runs the slow tests of that checkout.

Results, rewritten after every check, in the folder given by --out:

    results.txt          one line per check, with a verdict
    results.json         everything about every check
    logs/<check>.log     the output of the solver
    optimization.npz     the design and the density of the optimisation
    pytest.txt           the output of the slow tests

The exit code is 0 if every check gave what is expected. A number that differs too much does not stop
the checks. A design that should be solved and is not does: a solver that hangs uses all cores of the
job until its limit, and the next ones would most likely hang too.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, TYPE_CHECKING
import warnings

import numpy as np

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model import source
from engibench.problems.flexure3d.model.request import MIN_DENSITY
from engibench.problems.flexure3d.model.runner import FlexureRunner
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import simulation_settings
from engibench.problems.flexure3d.v0 import CONTAINER_IMAGE
from engibench.problems.flexure3d.v0 import DATASET_ID

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    from engibench.problems.flexure3d.v0 import Flexure3DSimulationResult

SAME = 100.0
"""Two alphas count as the same if they differ by less than this many tolerances of the linear solver.

Two solves of the same design scatter by about the tolerance, also without any change in between.
"""
BATCH_SIZE = 20
REQUEST = "rx-c10"
"""The row whose optimisation is repeated. It repeated exactly in the pilot."""


class Unexpected(Exception):  # noqa: N818
    """A check that did not give what is expected, although the solver works."""


class Checks:
    """Runs the checks and keeps their results."""

    def __init__(self, out: Path, ranks: int, timeout: float) -> None:
        self.out, self.ranks, self.timeout = out, ranks, timeout
        (out / "logs").mkdir(parents=True, exist_ok=True)
        self.runner = FlexureRunner(
            CONTAINER_IMAGE,
            timeout=timeout,
            optimization_timeout=75 * 60.0,
            energies_dir=out / "energies",
            keep_files=True,
        )
        self.problem = Flexure3D(runner=self.runner)
        self.results: list[dict[str, Any]] = []
        self.usable = True
        """Whether every design so far that should be solved was solved."""

    def run(self, name: str, title: str, check: Callable[[dict[str, Any]], str]) -> None:
        """Run one check. It puts what it finds into the dictionary and returns a summary, or raises."""
        out: dict[str, Any] = {"check": name, "title": title}
        start = time.monotonic()
        self.runner.last_folder = None
        try:
            if self.usable:
                out["summary"], out["ok"] = check(out), True
            else:
                out["summary"], out["ok"] = "not run, because the solver failed before", False
        except Unexpected as error:
            out["summary"], out["ok"] = str(error), False
        except Exception as error:  # noqa: BLE001 (the results so far shall be written)
            out["summary"], out["ok"] = f"{type(error).__name__}: {error}", False
            self.usable = False
        out["seconds"] = time.monotonic() - start
        self.keep_log(name)
        self.results.append(out)
        self.write()
        print(self.line(out), flush=True)

    def keep_log(self, name: str) -> None:
        """Keep the output of the latest call of the solver and remove its folder."""
        folder = self.runner.last_folder
        if folder is not None and (folder / "run.log").is_file():
            shutil.copyfile(folder / "run.log", self.out / "logs" / f"{name}.log")
            for name_in_run in ("history.csv", "summary.json", "run.yaml"):
                if (folder / "run" / name_in_run).is_file():
                    shutil.copyfile(folder / "run" / name_in_run, self.out / "logs" / f"{name}_{name_in_run}")
            shutil.rmtree(folder, ignore_errors=True)

    @staticmethod
    def line(result: dict[str, Any]) -> str:
        """One check as a line of text."""
        verdict = "OK" if result["ok"] else "WRONG"
        return f"{result['check']:12s} {result['seconds']:6.0f} s  {verdict:5s}  {result['title']}: {result['summary']}"

    def write(self) -> None:
        """Write the results so far."""
        (self.out / "results.json").write_text(json.dumps(self.results, indent=2) + "\n", encoding="utf-8")
        (self.out / "results.txt").write_text("\n".join(map(self.line, self.results)) + "\n", encoding="utf-8")


def record(result: Flexure3DSimulationResult) -> dict[str, Any]:
    """A simulation result as JSON data."""
    data = {name: getattr(result, name) for name in result.__dataclass_fields__}
    return {**data, "objective_values": result.objective_values.tolist()}


def require(condition: object, message: str) -> None:
    """Stop the check if it did not give what is expected."""
    if not condition:
        raise Unexpected(message)


def require_solved(results: Sequence[Flexure3DSimulationResult]) -> None:
    """Stop all checks if a design was not solved."""
    for k, result in enumerate(results):
        if not result.solve_complete:
            raise RuntimeError(f"design {k} was not solved: {result.failure}")


def difference(alpha: dict[str, float], expected: dict[str, float]) -> float:
    """The largest relative difference of an alpha."""
    return max(abs(alpha[m] / expected[m] - 1.0) for m in MOTIONS)


def limit_of(design: npt.NDArray[Any]) -> float:
    """Up to which relative difference two alphas of this design count as the same.

    The solver's tolerance comes from the settings of `simulate`. It is 1e-6 for designs of 0 and 1
    and 1e-8 for all others.
    """
    settings = simulation_settings(len(design), binary=bool(np.isin(design, (0.0, 1.0)).all()))
    config, _ = source.host_module("params").resolve_mapping(settings)
    return SAME * float(config.linear_rtol)


def same(alpha: dict[str, float], expected: dict[str, float], design: npt.NDArray[Any], what: str) -> float:
    """The largest relative difference of an alpha. Raises if the alphas do not count as the same."""
    found, limit = difference(alpha, expected), limit_of(design)
    require(found <= limit, f"{what}: an alpha differs by {found:.1e}, more than {limit:.0e}")
    return found


def largest_difference(
    results: Sequence[Flexure3DSimulationResult],
    expected: Sequence[dict[str, float]],
    designs: Sequence[npt.NDArray[np.float32]],
) -> float:
    """Compare results with expected alphas. Raises if one is incomplete or not the same."""
    require_solved(results)
    cases = zip(results, expected, designs, strict=True)
    return max(same(result.alpha, alpha, design, f"design {k}") for k, (result, alpha, design) in enumerate(cases))


def read_row(folder: Path) -> tuple[dict[str, Any], npt.NDArray[np.float32]]:
    """The scalars and the discrete design of a row in the store."""
    scalars = json.loads((folder / "row.json").read_text(encoding="utf-8"))
    with np.load(folder / "row.npz", allow_pickle=False) as data:
        return scalars, np.asarray(data["design_discrete"], dtype=np.float32)


def alphas(scalars: dict[str, Any], response: str = "discrete") -> dict[str, float]:
    """The stored alphas of a row."""
    return {m: float(scalars[f"alpha_{response}_{m}"]) for m in MOTIONS}


def one_row_per_class(batch: Path) -> list[Path]:
    """The first usable row of every class, up to `BATCH_SIZE`."""
    found: dict[str, Path] = {}
    for path in sorted(batch.glob("*/row.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["gate_ok"] and row["evaluation_complete"] and row["discrete_solve_complete"]:
            found.setdefault(row["compliant_class"], path.parent)
    return list(found.values())[:BATCH_SIZE]


# ---------------------------------------------------------------- coarse meshes
def slotted_cube(n: int) -> npt.NDArray[np.float32]:
    """A small design without symmetry: a cube with a horizontal slot from one side."""
    design = np.ones((n, n, n), dtype=np.float32)
    design[n // 2, :, : 2 * n // 3] = 0.0
    return design


def smoke(checks: Checks, only: Sequence[str] | None = None) -> None:
    """Coarse meshes, minutes: what does not depend on the mesh. `only` names the checks to run."""
    problem, runner = checks.problem, checks.runner
    few: dict[str, Any] = {"n": 10, "ranks": min(checks.ranks, 4), "discrete": False}
    slotted = slotted_cube(10)
    grey = np.clip(slotted * 0.7 + 0.1 * np.random.default_rng(0).random(slotted.shape, dtype=np.float32), 0.0, 1.0)
    floor = np.maximum(slotted, np.float32(MIN_DENSITY))
    designs = [slotted, grey, floor, slotted.transpose(2, 0, 1)]
    solved: list[Flexure3DSimulationResult] = []

    def batch(out: dict[str, Any]) -> str:
        require(source.source_dir() == source.COPY, f"flexure_to comes from {source.source_dir()}")
        solved.extend(problem.simulate_batch(designs, few))
        out["results"] = [record(r) for r in solved]
        require_solved(solved)
        return f"{len(solved)} designs solved, reference energies {runner.energies_source}"

    def singles(out: dict[str, Any]) -> str:
        results = [problem.simulate_verbose(design, few) for design in designs]
        out["results"] = [record(r) for r in results]
        return f"largest difference of an alpha from the batch {largest_difference(results, [r.alpha for r in solved], designs):.1e}"

    def limit(out: dict[str, Any]) -> str:
        many: dict[str, Any] = {"n": 16, "ranks": checks.ranks}
        pair = [slotted_cube(16), slotted_cube(16)[::-1].copy()]
        runner.timeout = 0.2
        try:
            stopped = problem.simulate_batch(pair, many)
        finally:
            runner.timeout = checks.timeout
        out["stopped"] = [record(r) for r in stopped]
        after = problem.simulate_batch(pair, many)
        out["after"] = [record(r) for r in after]
        require_solved(after)
        failures = {r.failure for r in stopped}
        require(all("not solved within" in f for f in failures), f"a limit of 0.2 s gave {failures}")
        return "two designs stopped by a limit of 0.2 s, then both solved"

    def optimize(out: dict[str, Any]) -> str:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # what marks an unfinished run
            design, history = problem.optimize(config={"n": 10, "ranks": few["ranks"], "n_cycles": 5})
        out["objective"] = [float(step.obj_values[0]) for step in history]
        require(design.shape == (10, 10, 10) and np.isin(design, (0.0, 1.0)).all(), "the design is not a 0/1 field")
        require([step.step for step in history] == [1, 2, 3, 4, 5], f"steps {[step.step for step in history]}")
        # The first cycle has the solid cube, solved with the settings for densities.
        same(history[0].alpha, dict.fromkeys(MOTIONS, 1.0), floor, "the first cycle against the solid cube")
        return f"5 steps, objective {out['objective'][0]:.3f} to {out['objective'][-1]:.3f}"

    def warm_start(out: dict[str, Any]) -> str:
        result = problem.optimize_verbose(slotted, {**few, "n_cycles": 2})
        out["alpha"] = [step.alpha for step in result.history]
        require(result.finished, result.failure)
        # With this mesh the filter reaches no other element, so the first cycle has the given design.
        largest = same(result.history[0].alpha, solved[2].alpha, floor, "the first cycle against the given design")
        return f"the first cycle has the response of the given design, to {largest:.1e}"

    for name, what, check in (
        ("batch", "n = 10, 4 designs in one container", batch),
        ("singles", "n = 10, the same designs one by one", singles),
        ("limit", f"n = 16, {checks.ranks} ranks, stopped and then solved", limit),
        ("optimize", "n = 10, 5 cycles", optimize),
        ("warm-start", "n = 10, 2 cycles from a given design", warm_start),
    ):
        if only is None or name in only:
            checks.run(name, what, check)


# ---------------------------------------------------------------- the branch of the pull request (T09)
def branch(checks: Checks, checkout: Path) -> None:
    """A clean checkout of the branch for the pull request, installed into a fresh environment."""

    def where(out: dict[str, Any]) -> str:
        import engibench  # noqa: PLC0415

        out["python"], out["engibench"], out["flexure_to"] = sys.prefix, engibench.__file__, str(source.source_dir())
        environment = Path(sys.prefix).resolve()
        require(
            Path(engibench.__file__).resolve().is_relative_to(environment), f"EngiBench comes from {engibench.__file__}"
        )
        require(source.source_dir() == source.COPY, f"flexure_to comes from {source.source_dir()}")
        require(importlib.util.find_spec("tools") is None, "a module `tools` can be imported")
        require(not (checkout / "tools").exists(), f"{checkout} has a folder tools")
        return f"EngiBench and the copy of flexure_to {source.version()} from {environment.name}; no tools"

    checks.run("where", "the package comes from the fresh environment", where)
    smoke(checks, only=("batch", "optimize"))
    checks.run("slow-tests", "the slow tests of the checkout, with the container", slow_tests(checks, checkout / "tests"))


# ---------------------------------------------------------------- the cases of task T07
def slow_tests(checks: Checks, tests: Path) -> Callable[[dict[str, Any]], str]:
    """Run the tests of Flexure3D that need the dataset or a container."""

    def check(out: dict[str, Any]) -> str:
        names = ("test_problem_dataset[Flexure3D]", "test_python_problem_impl[Flexure3D]")
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "slow",
            "-rA",
            "-p",
            "no:cacheprovider",
            str(tests / "test_flexure3d.py"),
        ]
        command += [f"{tests / 'test_problem_implementations.py'}::{name}" for name in names]
        # The compute nodes have no internet; submit_check.sh has downloaded the dataset.
        done = subprocess.run(
            command, env={**os.environ, "HF_HUB_OFFLINE": "1"}, capture_output=True, text=True, check=False, timeout=1200
        )
        (checks.out / "pytest.txt").write_text(done.stdout + done.stderr, encoding="utf-8")
        last = (done.stdout.strip().splitlines() or ["no output"])[-1].strip("= ")
        out["exit"] = done.returncode
        require(done.returncode == 0, last)
        require("skipped" not in last, last)
        return last

    return check


def repeated_optimization(checks: Checks, store: Path) -> Callable[[dict[str, Any]], str]:
    """Run the optimisation of a stored row again and compare the designs."""
    problem = checks.problem

    def check(out: dict[str, Any]) -> str:
        scalars, design = read_row(store / "t03" / REQUEST)
        # The row as it is in the dataset, where the response of the discrete design has no suffix.
        response = {f"alpha_{m}": a for m, a in alphas(scalars).items()}
        config = problem.config_of_row({**scalars, **response, "optimal_design": design})
        out["config"] = {**config, "ranks": checks.ranks}
        result = problem.optimize_verbose(config=out["config"])
        np.savez_compressed(checks.out / "optimization.npz", design=result.design, density=result.density)
        out["objective"] = [float(step.obj_values[0]) for step in result.history]
        out["alpha_last_cycle"] = result.history[-1].alpha if result.history else None
        out["alpha_stored_continuous"] = alphas(scalars, "continuous")
        require(result.finished, result.failure)
        out["cells_that_differ"] = float(np.mean(result.design != design))
        out["difference_continuous"] = difference(result.history[-1].alpha, alphas(scalars, "continuous"))
        out["simulation"] = record(problem.simulate_verbose(result.design, {"ranks": checks.ranks}))
        out["difference_discrete"] = difference(out["simulation"]["alpha"], alphas(scalars))
        return (
            f"{len(result.history)} cycles; {out['cells_that_differ']:.2%} of the cells differ from the stored design; largest "
            f"difference of an alpha: continuous {out['difference_continuous']:.1e}, discrete {out['difference_discrete']:.1e}"
        )

    return check


def full(checks: Checks, store: Path, tests: Path) -> None:
    """The cases of the task, with stored designs."""
    problem = checks.problem
    many = {"ranks": checks.ranks}

    def stored(samples: Sequence[str], config: dict[str, Any]) -> Callable[[dict[str, Any]], str]:
        def check(out: dict[str, Any]) -> str:
            require(source.source_dir() == source.COPY, f"flexure_to comes from {source.source_dir()}")
            rows = [read_row(store / "t03" / sample) for sample in samples]
            out["samples"], results, seconds = list(samples), [], []
            for _, design in rows:
                start = time.monotonic()
                results.append(problem.simulate_verbose(design, config))
                seconds.append(time.monotonic() - start)
            out["results"], out["seconds_per_call"] = [record(r) for r in results], seconds
            largest = largest_difference(results, [alphas(scalars) for scalars, _ in rows], [design for _, design in rows])
            return f"largest difference {largest:.1e}; calls took {', '.join(f'{s:.0f}' for s in seconds)} s"

        return check

    folders = one_row_per_class(store / "block001")
    rows = [read_row(folder) for folder in folders]
    batches: dict[int, list[Flexure3DSimulationResult]] = {}

    def batch(ranks: int) -> Callable[[dict[str, Any]], str]:
        def check(out: dict[str, Any]) -> str:
            require(len(rows) == BATCH_SIZE, f"only {len(rows)} usable rows in block001")
            out["samples"] = [folder.name for folder in folders]
            targets = [{f"alpha_{m}": a for m, a in alphas(scalars).items()} for scalars, _ in rows]
            start = time.monotonic()
            designs = [design for _, design in rows]
            batches[ranks] = problem.simulate_batch(designs, {"ranks": ranks}, targets)
            seconds = time.monotonic() - start
            out["results"] = [record(r) for r in batches[ranks]]
            largest = largest_difference(batches[ranks], [alphas(scalars) for scalars, _ in rows], designs)
            rewritten = max(r.repaired_fraction + r.thresholded_fraction for r in batches[ranks])
            require(rewritten == 0.0, f"a stored design was changed in {rewritten:.1%} of its cells")
            return f"largest difference {largest:.1e}; {seconds:.0f} s, {seconds / len(rows):.1f} s per design"

        return check

    def singles(out: dict[str, Any]) -> str:
        chosen = (0, BATCH_SIZE // 2, BATCH_SIZE - 1)
        results = [problem.simulate_verbose(rows[k][1], many) for k in chosen]
        out["samples"], out["results"] = [folders[k].name for k in chosen], [record(r) for r in results]
        largest = largest_difference(
            results, [batches[checks.ranks][k].alpha for k in chosen], [rows[k][1] for k in chosen]
        )
        return f"largest difference from the batch {largest:.1e}"

    checks.run("1", "three stored designs", stored(("rx-c10", "tz-c05-rep2", "tx-ty-tz-c10"), many))
    checks.run("1-default", "rx-c10 with the default ranks", stored(("rx-c10",), {}))
    checks.run("3", f"{len(rows)} stored designs, {checks.ranks} ranks", batch(checks.ranks))
    checks.run("3-singles", "three of them one by one", singles)
    checks.run("3-default", f"{len(rows)} stored designs, default ranks", batch(Flexure3D.Config().ranks))
    checks.run("4", f"the slow tests with {DATASET_ID}", slow_tests(checks, tests))
    checks.run("2", f"the optimisation of {REQUEST} again", repeated_optimization(checks, store))


def main() -> int:
    """Run the checks; see the module text."""
    parser = argparse.ArgumentParser(description="Check Flexure3D on Euler.")
    parser.add_argument(
        "mode",
        choices=("smoke", "full", "branch"),
        help="smoke: coarse meshes; full: the cases of task T07; branch: a clean checkout (task T09)",
    )
    parser.add_argument("--checkout", type=Path, help="branch: the clean checkout of the branch, for its tests")
    parser.add_argument("--store", type=Path, required=True, help="folder with the batches t03 and block001")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    parser.add_argument("--ranks", type=int, required=True, help="MPI ranks of the checks that do not use the default")
    parser.add_argument("--timeout", type=float, default=240.0, help="limit of one design in seconds (default 240)")
    args = parser.parse_args()
    checks = Checks(args.out, args.ranks, args.timeout)
    if args.mode == "smoke":
        smoke(checks)
    elif args.mode == "branch":
        if args.checkout is None:
            parser.error("branch needs --checkout")
        branch(checks, args.checkout)
    else:
        full(checks, args.store, Path(__file__).resolve().parents[3] / "tests")
    wrong = [r["check"] for r in checks.results if not r["ok"]]
    print(f"check_problem: {len(checks.results) - len(wrong)} of {len(checks.results)} checks as expected", flush=True)
    if wrong:
        print(f"check_problem: look at {wrong}", flush=True)
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
