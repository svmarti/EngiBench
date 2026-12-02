"""Solve a stored discrete design again and compare its alphas with the row.

The question is whether `design_discrete`, taken from a row as a plain 0/1 field,
gives back the `alpha_discrete_*` values stored with it. `prepare` writes a small
run folder that flexure_to's `evaluate` can read:

    design_discrete.npz        the stored design under the name rho_grid
    summary.json, run.yaml     the run's settings
    w0_grid.json               its solid reference energies

`history.csv` is left out on purpose. It describes the continuous design, and
`evaluate` would compare the two and report a mismatch.

`evaluate --from design_discrete.npz --geometry export` then solves two fields:
  - "export": the design thresholded and repaired again, with the density floor
    in the void, at the tolerance for 0/1 fields. The same solve as the one that
    produced the stored alphas, so it should reproduce them.
  - "continuum": the design exactly as stored, without a floor. flexure_to's
    tolerance for continuous fields is too tight for 0/1 fields, so the job
    loosens it to the one of the "export" entry.

`compare` writes `reeval.json` with the stored and the new alphas side by side.

    python3 -m dataset.reevaluate prepare SAMPLE_FOLDER
    python3 -m dataset.reevaluate compare SAMPLE_FOLDER
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any, TYPE_CHECKING

import numpy as np

from .assemble_row import load_row
from .assemble_row import RowError
from .sample_spec import MOTIONS

if TYPE_CHECKING:
    from collections.abc import Sequence

DESIGN_FILE = "design_discrete.npz"
_RUN_FILES = ("summary.json", "run.yaml", "w0_grid.json")


def prepare(sample_dir: Path) -> Path:
    """Write the folder that `evaluate` reads (`SAMPLE_FOLDER/reeval`) and return it."""
    row = load_row(sample_dir)
    folder = sample_dir / "reeval"
    folder.mkdir(exist_ok=True)
    for name in _RUN_FILES:
        shutil.copyfile(sample_dir / "run" / name, folder / name)
    np.savez_compressed(folder / DESIGN_FILE, rho_grid=row.arrays["design_discrete"].astype(np.float64))
    return folder


def _relative(new: float, stored: float) -> float | None:
    """Relative difference as JSON data: None where a value is missing."""
    difference = (new - stored) / stored if stored else math.nan
    return difference if math.isfinite(difference) else None


def compare(sample_dir: Path) -> dict[str, Any]:
    """Put the stored and the new alphas side by side; writes `reeval.json`."""
    row = load_row(sample_dir)
    first = json.loads((sample_dir / "run" / "evaluation.json").read_text(encoding="utf-8"))
    again = json.loads((sample_dir / "reeval" / "evaluation.json").read_text(encoding="utf-8"))
    if again["meta"]["snapshot"] != DESIGN_FILE or again["meta"]["cutoff"] != row.scalars["cutoff"]:
        raise RowError("reeval/evaluation.json is not an evaluation of the stored discrete design")

    motions: dict[str, dict[str, float | None]] = {}
    worst: dict[str, float | None] = {}
    for m in MOTIONS:
        stored = row.scalars[f"alpha_discrete_{m}"]
        motions[m] = {"stored": stored if math.isfinite(stored) else None}
        for name, entry in (("as_exported", "export"), ("as_stored", "continuum")):
            value = again["fields"][entry]["alpha"].get(m)
            motions[m][name] = value
            motions[m][f"{name}_rel_diff"] = None if value is None else _relative(value, stored)
    for name in ("as_exported", "as_stored"):
        differences = [motions[m][f"{name}_rel_diff"] for m in MOTIONS]
        known = [abs(d) for d in differences if d is not None]
        worst[name] = max(known) if len(known) == len(MOTIONS) else None
    result = {
        "sample_id": row.scalars["sample_id"],
        "alpha": motions,
        "worst_rel_diff": worst,
        # The stored design must pass through the exporter unchanged, and both
        # evaluations must load every motion by the same amount. Otherwise the
        # alphas belong to two different problems.
        "same_solid_fraction": again["fields"]["export"]["solid_fraction"] == row.scalars["solid_fraction_discrete"],
        "same_loads": again["fields"]["export"]["loads"] == first["fields"]["export"]["loads"],
        "complete": bool(again["complete"]),
    }
    (sample_dir / "reeval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Command line used by `flexure_job.sh`; see the module text."""
    parser = argparse.ArgumentParser(
        prog="python3 -m dataset.reevaluate", description="Re-evaluate a stored discrete design."
    )
    parser.add_argument("command", choices=("prepare", "compare"))
    parser.add_argument("sample_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.sample_dir)
            return 0
        result = compare(args.sample_dir)
    except (RowError, OSError, KeyError, ValueError) as exc:
        print(f"reevaluate: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(
        f"reevaluate: {result['sample_id']}: same solid fraction {result['same_solid_fraction']}, same loads {result['same_loads']}"
    )
    print("reevaluate: motion  stored    as exported (rel. diff.)  as stored (rel. diff.)")
    for motion, values in result["alpha"].items():
        cells = [f"{values[k]:.6g}" if values[k] is not None else "none" for k in ("stored", "as_exported", "as_stored")]
        diffs = [
            f"{values[k]:+.1e}" if values[k] is not None else "none" for k in ("as_exported_rel_diff", "as_stored_rel_diff")
        ]
        print(f"reevaluate: {motion}      {cells[0]}  {cells[1]} ({diffs[0]})  {cells[2]} ({diffs[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
