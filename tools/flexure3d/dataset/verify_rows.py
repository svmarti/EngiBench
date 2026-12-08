"""Verify the rows of collected batches, and copy the verified ones for the builder.

`collect_batch.sh --no-snapshots BATCH` packs the results of a batch on the cluster into
`BATCH_results.tar.gz`. Unpack every archive into one folder, so that it holds
`<batch>/<sample>/`, then run in the top folder of the repository

    python -m tools.flexure3d.dataset.verify_rows --runs RUNS --out ROWS BATCH...

Every row is checked against the other files of its sample:

  - the sample's request is the one in the committed batch file `specs/<batch>.json`, and
    the run used its settings, the limit of the linear solver included;
  - all 18 alphas and stiffnesses are the ones in the evaluation reports, and the quality
    fields are the ones of the history and the summary;
  - thresholding the stored continuous design gives the stored discrete one and the same
    verdict of the print check, and the discrete one does not change when it is thresholded;
  - the mean density and the solid fractions of the stored designs are the ones that the
    reports state for the solved designs;
  - the CPU-hours of the row agree with the final accounting of its job.

Verified rows (`row.json`, `row.npz`) are copied to `ROWS/<batch>/<sample>/`, which
`build_hf_dataset` reads. Samples without a row are listed with their last outcome. The
exit status is 1 if a row has a problem; such a row is not copied.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any, TYPE_CHECKING

import numpy as np

from engibench.problems.flexure3d.model.discrete import discretize
from engibench.problems.flexure3d.model.settings import MOTIONS

from .assemble_row import load_row
from .assemble_row import run_state
from .sample_spec import as_floats
from .sample_spec import class_name
from .sample_spec import load_batch
from .sample_spec import load_spec

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .assemble_row import Row
    from .sample_spec import SampleSpec

SPECS = Path(__file__).resolve().parents[1] / "specs"
OLD_LIMIT = {"solver.linear_max_it": 300}
"""The limit of the linear solver before block 2. Block 1 and the pilot ran with it."""
_SLACK_HOURS = 1.5
"""How much the final accounting may exceed the row's own CPU-hours: the row is written a few
seconds before its job ends, and one job of block 1 waited 5 minutes for the file system."""


def _agree(a: Any, b: Any, rtol: float = 1e-13) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=rtol, abs_tol=1e-15)
    return json.dumps(a) == json.dumps(b)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _number(x: Any) -> float:
    return math.nan if x is None else float(x)


def problems_of(folder: Path, spec: SampleSpec, row: Row, *, old_limit: bool = False) -> list[str]:
    """What does not agree between a row and the reports, the history and the summary of its sample."""
    s, problems = row.scalars, []
    summary, evaluation, plain = (
        _read(folder / p) for p in ("run/summary.json", "run/evaluation.json", "plain/evaluation.json")
    )
    with (folder / "run/history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    entries = {
        "continuous": evaluation["fields"]["continuum"],
        "discrete": plain["fields"]["continuum"],
        "export": evaluation["fields"]["export"],
    }
    if not all(entries["discrete"]["alpha"].get(m) is not None for m in MOTIONS):
        # A partial response is not stored: the row has all six alphas or none (assemble_row).
        entries["discrete"] = {q: dict.fromkeys(MOTIONS) for q in ("alpha", "K")}
        if s["discrete_solve_complete"]:
            problems.append("the plain solve is incomplete, but the row says it is complete")
    expected = {
        "cycles_done": summary["cycles_done"],
        "stop_reason": summary["end_state"]["stopped"],
        "load_reductions": summary["reductions_used"],
        "rescue_attempts": sum(int(float(line["rescue_attempts"])) for line in history),
        "gate_ok": evaluation["gate"]["ok"],
        "evaluation_complete": evaluation["complete"],
        "grey_fraction": float(history[-1]["grey_fraction"]),
        "g_max": float(history[-1]["g_max"]),
        "block": spec.block,
        "compliant_class": class_name(spec.caps),
        "request_id": spec.request_id,
        "seed": spec.seed,
        **{f"{q}_{r}_{m}": _number(e[q][m]) for r, e in entries.items() for q in ("alpha", "K") for m in MOTIONS},
    }
    problems += [f"{k}: row {s[k]}, files {v}" for k, v in expected.items() if not _agree(v, s[k])]
    settings = summary["settings"]
    wanted = spec.run_settings() | (OLD_LIMIT if old_limit else {})
    problems += [
        f"ran with {k} = {settings.get(k)}" for k, v in wanted.items() if as_floats(settings.get(k)) != as_floats(v)
    ]
    if json.loads(s["resolved_settings"]) != settings:
        problems.append("the row does not hold the settings of the run")
    if plain["fields"]["continuum"]["loads"] != evaluation["fields"]["export"]["loads"]:
        problems.append("the plain solve used other loads")
    if run_state(folder / "run")[0] not in ("finished", "unfinished") or len(history) != s["cycles_done"]:
        problems.append("the history does not have one line per cycle")
    rho, solid = row.arrays["design_continuous"], row.arrays["design_discrete"]
    printed = discretize(rho, spec.cutoff)
    if not np.array_equal(printed.design, solid) or printed.printable != s["gate_ok"]:
        problems.append("thresholding the continuous design does not give the discrete one")
    if not np.array_equal(discretize(solid, spec.cutoff).design, solid):
        problems.append("the discrete design changes when it is thresholded")
    for name, ours, theirs in (
        ("mean density", float(rho.astype(np.float64).mean()), evaluation["fields"]["continuum"]["rho_mean"]),
        ("solid fraction of the plain design", float(solid.mean()), plain["fields"]["continuum"]["solid_fraction"]),
        ("solid fraction of the export design", float(solid.mean()), evaluation["fields"]["export"]["solid_fraction"]),
    ):
        if not math.isclose(ours, theirs, rel_tol=1e-7):
            problems.append(f"{name}: {ours} stored, {theirs} solved")
    return problems


def final_hours(folder: Path) -> float:
    """CPU-hours of a sample's jobs in the final accounting (`sacct_final.txt`), steps left out."""
    with (folder / "sacct_final.txt").open(encoding="utf-8", newline="") as stream:
        return sum(int(x["CPUTimeRAW"]) / 3600 for x in csv.DictReader(stream, delimiter="|") if "." not in x["JobID"])


def verify_batch(name: str, runs: Path, out: Path, specs: Path, *, old_limit: bool = False) -> tuple[int, int, float]:
    """Verify one batch and copy its good rows. Returns the number of good rows, of bad rows, and the CPU-hours."""
    batch, hours, good, bad, missing = load_batch(specs / f"{name}.json"), 0.0, 0, 0, []
    for wanted in batch.samples:
        folder = runs / name / wanted.sample_id
        if (folder / "sacct_final.txt").is_file():
            hours += final_hours(folder)
        if not (folder / "row.json").is_file():
            outcome = folder / "outcome.txt"
            missing.append(
                f"{wanted.sample_id}: {outcome.read_text(encoding='utf-8').strip() if outcome.is_file() else 'never started'}"
            )
            continue
        spec, row = load_spec(folder / "spec.json"), load_row(folder)
        problems = [] if spec == wanted else [f"spec.json is not the request in {name}.json"]
        problems += problems_of(folder, spec, row, old_limit=old_limit)
        if not 0 <= final_hours(folder) - row.scalars["cpu_hours"] < _SLACK_HOURS:
            problems.append(f"CPU-hours: row {row.scalars['cpu_hours']:.2f}, final accounting {final_hours(folder):.2f}")
        if problems:
            bad += 1
            print(f"{name}/{wanted.sample_id}: {problems}")
            continue
        target = out / name / wanted.sample_id
        target.mkdir(parents=True, exist_ok=True)
        for file in ("row.npz", "row.json"):
            shutil.copyfile(folder / file, target / file)
        good += 1
    print(
        f"{name}: {good} of {len(batch.samples)} rows verified, {len(missing)} without a row, {hours:.1f} CPU-h in the final accounting"
    )
    for line in missing:
        print("  no row:", line)
    return good, bad, hours


def main(argv: Sequence[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("batches", nargs="+", metavar="BATCH", help="name of a batch, for example block011")
    parser.add_argument(
        "--runs", type=Path, required=True, help="folder with the unpacked archives: RUNS/<batch>/<sample>/"
    )
    parser.add_argument("--out", type=Path, required=True, help="folder for the verified rows: OUT/<batch>/<sample>/")
    parser.add_argument("--specs", type=Path, default=SPECS, help="folder with the batch files (default: %(default)s)")
    parser.add_argument(
        "--old-limit", action="store_true", help="the batch ran with the solver's old limit of 300 (pilot, block 1)"
    )
    args = parser.parse_args(argv)
    bad, total = 0, 0.0
    for name in args.batches:
        _, wrong, hours = verify_batch(name, args.runs, args.out, args.specs, old_limit=args.old_limit)
        bad, total = bad + wrong, total + hours
    print(f"{bad} row(s) with problems; {total:.1f} CPU-h in total")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
