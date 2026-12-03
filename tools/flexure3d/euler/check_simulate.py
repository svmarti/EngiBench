# ruff: noqa: INP001  (a stand-alone script for one batch job, not part of a package)
"""Does `Flexure3D().simulate_verbose` reproduce the stored responses on Euler?

`simulate_job.sh` runs this in a batch job with the Python environment that has EngiBench
installed. The designs and the expected responses are rows of the pilot in the store.

Results, rewritten after every case, in the folder given by --out:

    results.json         everything about every case
    results.txt          the same as a table
    logs/<case>.log      flexure_to's output

The exit code is 0 if every case ran and gave what is expected. The check ends at the first
case that should be solved and is not: a solve that hangs uses all cores of the job until
its limit, and the next ones would most likely hang too.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from dataclasses import field
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import numpy.typing as npt

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model.runner import FlexureRunner
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.v0 import CONTAINER_IMAGE

TOLERANCE = 1e-4
"""Largest relative difference of an alpha that counts as reproduced. About 1e-5 is expected."""


@dataclass
class Case:
    """One call of `simulate_verbose`, and what it should give."""

    name: str
    title: str
    design: npt.NDArray[np.float32]
    config: dict[str, Any]
    alpha: dict[str, float] | None = None
    """The expected alphas, None if they are not known."""
    complete: bool | None = True
    """Whether the solve should be complete, None if either answer is fine."""
    energies: str = "package"
    """Where the reference energies should come from."""
    target: dict[str, float] = field(default_factory=dict)
    """The target; default: the expected alphas, or the default of the problem."""
    timeout: float | None = None
    """Limit of this solve in seconds, None for the limit of the check."""


def read_row(store: Path, sample: str) -> tuple[dict[str, Any], dict[str, npt.NDArray[np.float32]]]:
    """Scalars and designs of a row in the store."""
    scalars = json.loads((store / sample / "row.json").read_text(encoding="utf-8"))
    with np.load(store / sample / "row.npz", allow_pickle=False) as data:
        designs = {kind: np.asarray(data[f"design_{kind}"], dtype=np.float32) for kind in ("discrete", "continuous")}
    return scalars, designs


def slotted_cube(n: int) -> npt.NDArray[np.float32]:
    """A small design that is easy to solve: a cube with a horizontal slot from one side."""
    design = np.ones((n, n, n), dtype=np.float32)
    design[n // 2, :, : 2 * n // 3] = 0.0
    return design


def small_cases(ranks: int) -> list[Case]:
    """Coarse meshes, for what does not depend on the mesh.

    The first two have no shipped reference energies: they are solved once and then found
    again. The other two change the number of ranks and stop a solve while it compiles. Both
    made later solves hang when all solves shared one folder of compiled kernels.
    """
    few, many = {"n": 10, "ranks": min(ranks, 4)}, {"n": 16, "ranks": ranks}
    return [
        Case("small-1", "n = 10, first call", slotted_cube(10), few, energies="solved"),
        Case("small-2", "n = 10, second call", slotted_cube(10), few, energies="cache"),
        Case("small-3", "n = 16, stopped on purpose", slotted_cube(16), many, complete=None, timeout=25.0),
        Case("small-4", f"n = 16, {ranks} ranks", slotted_cube(16), many),
    ]


def full_cases(store: Path, ranks: int) -> list[Case]:
    """The cases of task T05, numbered as there."""

    def alphas(scalars: dict[str, Any], response: str) -> dict[str, float]:
        return {m: float(scalars[f"alpha_{response}_{m}"]) for m in MOTIONS}

    cases = []
    for number, sample in enumerate(("rx-c10", "tz-c05-rep2", "tx-ty-tz-c10"), start=1):
        scalars, designs = read_row(store, sample)
        cases.append(
            Case(
                str(number),
                f"{sample}, discrete design",
                designs["discrete"],
                {"ranks": ranks},
                alphas(scalars, "discrete"),
            )
        )
    scalars, designs = read_row(store, "rx-c10")
    n = int(scalars["n"])
    ones = dict.fromkeys(MOTIONS, 1.0)
    empty, noise = np.zeros((n, n, n), dtype=np.float32), np.random.default_rng(0).random((n, n, n), dtype=np.float32)
    density = {"ranks": ranks, "discrete": False}
    cases += [
        Case("4", "case 1 with the default ranks", designs["discrete"], {}, alphas(scalars, "discrete")),
        Case(
            "5",
            "rx-c10, continuous design, discrete = False",
            designs["continuous"],
            density,
            alphas(scalars, "continuous"),
        ),
        Case(
            "6",
            "rx-c10, continuous design, discrete = True",
            designs["continuous"],
            {"ranks": ranks},
            alphas(scalars, "discrete"),
        ),
        Case("7a", "empty", empty, {"ranks": ranks}, complete=False, energies=""),
        Case("7b", "empty, discrete = False", empty, density, complete=False, energies=""),
        Case("9a", "solid cube", np.ones_like(empty), {"ranks": ranks}, ones),
        Case("9b", "solid cube, discrete = False", np.ones_like(empty), density, ones),
    ]
    # What tests/test_problem_implementations.py does with the pilot dataset and seed 1:
    # default target, default ranks, and the train row with this sample id.
    scalars, designs = read_row(store, "tx-c05")
    default = {m: getattr(Flexure3D.Conditions(), f"alpha_{m}") for m in MOTIONS}
    cases.append(
        Case(
            "reference",
            "tx-c05 against the default target",
            designs["discrete"],
            {},
            alphas(scalars, "discrete"),
            target=default,
        )
    )
    # Last, because nobody knows how long they take.
    cases += [
        Case("8a", "random noise", noise, {"ranks": ranks}, complete=None),
        Case("8b", "random noise, discrete = False", noise, density, complete=None),
    ]
    return cases


def run_case(case: Case, problem: Flexure3D, runner: FlexureRunner, logs: Path) -> dict[str, Any]:
    """Simulate one case and compare. The limit of the solve is the runner's."""
    target = case.target or case.alpha or {}
    config = {**case.config, **{f"alpha_{m}": a for m, a in target.items()}}
    runner.energies_source, runner.last_folder = "", None
    out: dict[str, Any] = {"case": case.name, "title": case.title, "config": config, "problems": []}
    start = time.monotonic()
    try:
        result = problem.simulate_verbose(case.design, config)
    except Exception as error:  # noqa: BLE001 (the other cases shall still run)
        out["seconds"] = time.monotonic() - start
        out["problems"].append(f"{type(error).__name__}: {error}")
        return out
    finally:
        folder = runner.last_folder
        if folder is not None and (folder / "run.log").is_file():
            shutil.copyfile(folder / "run.log", logs / f"{case.name}.log")
            shutil.rmtree(folder, ignore_errors=True)
    out.update(
        {
            "seconds": time.monotonic() - start,
            "alpha_error": float(result.objective_values[0]),
            "alpha": result.alpha,
            "stiffness": result.stiffness,
            "solve_complete": result.solve_complete,
            "failure": result.failure,
            "solid_fraction": result.solid_fraction,
            "printable": result.printable,
            "failed_print_checks": list(result.failed_print_checks),
            "reference_energies": runner.energies_source,
        }
    )
    if case.alpha is not None and result.solve_complete:
        out["expected_alpha"] = case.alpha
        out["largest_difference"] = max(abs(result.alpha[m] / case.alpha[m] - 1.0) for m in MOTIONS)
        if not out["largest_difference"] <= TOLERANCE:
            out["problems"].append(f"an alpha differs by {out['largest_difference']:.1e}")
    if case.complete is not None and result.solve_complete != case.complete:
        out["problems"].append(result.failure or "solved, although it should not be")
    if runner.energies_source != case.energies:
        out["problems"].append(f"reference energies: {runner.energies_source or 'not used'} instead of {case.energies}")
    if not math.isfinite(out["alpha_error"]):
        out["problems"].append("the objective is not a number")
    return out


def as_table(results: list[dict[str, Any]]) -> str:
    """The results as text."""
    lines = [f"{'case':10s} {'seconds':>7s} {'error':>9s} {'largest difference':>18s} {'energies':>8s}  verdict"]
    for r in results:
        difference = f"{r['largest_difference']:.1e}" if "largest_difference" in r else "-"
        verdict = "; ".join(r["problems"]) or ("OK" if r["solve_complete"] else f"OK, not solved: {r['failure']}")
        lines.append(
            f"{r['case']:10s} {r['seconds']:7.0f} {r.get('alpha_error', math.nan):9.2e} {difference:>18s} "
            f"{r.get('reference_energies') or '-':>8s}  {r['title']}: {verdict}"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run the cases; see the module text."""
    parser = argparse.ArgumentParser(description="Check Flexure3D.simulate_verbose against stored rows.")
    parser.add_argument("mode", choices=("smoke", "full"), help="smoke: the four small cases; full: the cases of task T05")
    parser.add_argument("--store", type=Path, required=True, help="folder with the rows of the pilot (batch t03)")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    parser.add_argument("--ranks", type=int, required=True, help="MPI ranks of the cases that do not use the default")
    parser.add_argument("--timeout", type=float, default=240.0, help="limit of one solve in seconds (default 240)")
    args = parser.parse_args()
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cases = small_cases(args.ranks) if args.mode == "smoke" else full_cases(args.store, args.ranks)
    runner = FlexureRunner(CONTAINER_IMAGE, timeout=args.timeout, energies_dir=args.out / "energies", keep_files=True)
    problem = Flexure3D(runner=runner)
    results: list[dict[str, Any]] = []
    for case in cases:
        runner.timeout = case.timeout or args.timeout
        results.append(run_case(case, problem, runner, logs))
        (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        (args.out / "results.txt").write_text(as_table(results), encoding="utf-8")
        print(as_table(results[-1:]).splitlines()[-1], flush=True)
        if case.complete and not results[-1].get("solve_complete"):
            print(f"check_simulate: stopped after case {case.name}, which should be solved and is not")
            break
    bad = [r["case"] for r in results if r["problems"]]
    print(
        f"check_simulate: {len(results) - len(bad)} of {len(cases)} cases as expected" + (f"; look at {bad}" if bad else "")
    )
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
