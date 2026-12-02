"""Solve a discrete design as a plain 0/1 field: as it is, or as a symmetric image.

flexure_to evaluates the fields of a run folder only, so these commands write
small folders that its `evaluate` can read:

    design_discrete.npz        the design under the name rho_grid
    summary.json, run.yaml     the run's settings
    w0_grid.json               its solid reference energies
    history.csv                one line with the loads of the run's evaluation, and
                               nothing else. flexure_to takes the loads from there;
                               without alphas it has nothing to compare the solve with

`evaluate --from design_discrete.npz --geometry export` then solves two fields:

  - "continuum": the design exactly as stored. This is the plain solve;
  - "export": the design through the exporter once more, with flexure_to's density
    floor in the empty cells.

flexure_to's tolerance for continuous fields is too tight for 0/1 fields, so the
job loosens it to the one it uses for its "export" entry.

Commands, in the order `flexure_job.sh` uses them:

    python3 -m dataset.reevaluate plain SAMPLE_FOLDER
        write SAMPLE_FOLDER/plain/ for the discrete design of a finished run, before
        the row is assembled; `assemble_row` reads the result
    python3 -m dataset.reevaluate image SAMPLE_FOLDER TRANSFORM
        write SAMPLE_FOLDER/reeval/TRANSFORM/ for a mirrored or swapped copy of the
        row's discrete design
    python3 -m dataset.reevaluate compare SAMPLE_FOLDER TRANSFORM...
        write reeval.json: the alphas of the images, the ones that the symmetry of
        the problem predicts from the row, and their differences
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

from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import TRANSFORMS
from engibench.problems.flexure3d.model.symmetry import transform_design
from engibench.problems.flexure3d.model.symmetry import transform_response

from .assemble_row import DESIGN_FILE
from .assemble_row import evaluated_designs
from .assemble_row import load_row
from .assemble_row import PLAIN_DIR
from .assemble_row import read_json
from .assemble_row import RowError
from .sample_spec import load_spec
from .sample_spec import SpecError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

_RUN_FILES = ("summary.json", "run.yaml", "w0_grid.json")
_ENTRIES = {"discrete": "continuum", "export": "export"}
"""The responses that an image is compared in, with the names of flexure_to's entries."""


def write_solve_folder(folder: Path, run_dir: Path, design: npt.NDArray[Any]) -> None:
    """Write the folder that `evaluate` reads to solve `design` with a run's settings and loads."""
    loads = read_json(run_dir / "evaluation.json")["fields"]["export"]["loads"]
    folder.mkdir(parents=True, exist_ok=True)
    for name in _RUN_FILES:
        shutil.copyfile(run_dir / name, folder / name)
    with (folder / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cycle", *(f"load_{m}" for m in MOTIONS)])
        writer.writerow([1, *(repr(float(loads[m])) for m in MOTIONS)])
    np.savez_compressed(folder / DESIGN_FILE, rho_grid=design.astype(np.float64))


def prepare_plain(sample_dir: Path) -> Path:
    """Write the folder for the plain solve of a finished run's discrete design."""
    _, solid = evaluated_designs(sample_dir / "run", load_spec(sample_dir / "spec.json"))
    write_solve_folder(sample_dir / PLAIN_DIR, sample_dir / "run", solid)
    return sample_dir / PLAIN_DIR


def prepare_image(sample_dir: Path, transform: str) -> Path:
    """Write the folder for the solve of one image of the row's discrete design."""
    folder = sample_dir / "reeval" / transform
    write_solve_folder(
        folder, sample_dir / "run", transform_design(load_row(sample_dir).arrays["design_discrete"], transform)
    )
    return folder


def _compared(predicted: float, solved: Any) -> dict[str, float | None]:
    """Predicted and solved value with their relative difference; None for what is missing."""
    value = None if solved is None or not math.isfinite(float(solved)) else float(solved)
    if not math.isfinite(predicted):
        return {"predicted": None, "solved": value, "rel_diff": None}
    return {"predicted": predicted, "solved": value, "rel_diff": None if value is None else value / predicted - 1.0}


def compare(sample_dir: Path, transforms: Sequence[str]) -> dict[str, Any]:
    """Put the predicted and the solved alphas of the images side by side; writes `reeval.json`."""
    row = load_row(sample_dir)
    first = read_json(sample_dir / "run" / "evaluation.json")
    images: dict[str, Any] = {}
    for transform in transforms:
        folder = sample_dir / "reeval" / transform
        report = read_json(folder / "evaluation.json")
        with np.load(folder / DESIGN_FILE, allow_pickle=False) as data:
            solved_design = data["rho_grid"]
        if report["meta"]["snapshot"] != DESIGN_FILE or report["meta"]["cutoff"] != row.scalars["cutoff"]:
            raise RowError(f"{transform}/evaluation.json is not the solve of {DESIGN_FILE}")
        if not np.array_equal(solved_design, transform_design(row.arrays["design_discrete"], transform)):
            raise RowError(f"{transform}/{DESIGN_FILE} is not the image of the row's discrete design")
        image: dict[str, Any] = {}
        for response, entry in _ENTRIES.items():
            predicted = transform_response({m: row.scalars[f"alpha_{response}_{m}"] for m in MOTIONS}, transform)
            alpha = report["fields"][entry]["alpha"]
            image[response] = {m: _compared(predicted[m], alpha.get(m)) for m in MOTIONS}
            differences = [image[response][m]["rel_diff"] for m in MOTIONS]
            image[response]["worst_rel_diff"] = None if None in differences else max(map(abs, differences))
        # Another load would make it another problem (outside the linear regime).
        image["same_loads"] = report["fields"]["continuum"]["loads"] == first["fields"]["export"]["loads"]
        image["complete"] = bool(report["complete"])
        images[transform] = image
    result = {"sample_id": row.scalars["sample_id"], "images": images}
    (sample_dir / "reeval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def _print(result: dict[str, Any]) -> None:
    def number(value: float | None, form: str) -> str:
        return "none" if value is None else format(value, form)

    for transform, image in result["images"].items():
        print(
            f"reevaluate: {result['sample_id']} {transform}: largest relative difference "
            f"{number(image['discrete']['worst_rel_diff'], '.1e')}, same loads {image['same_loads']}"
        )
        for motion in MOTIONS:
            c = image["discrete"][motion]
            print(
                f"reevaluate:   {motion}  predicted {number(c['predicted'], '.6g')}  solved {number(c['solved'], '.6g')}"
                f"  ({number(c['rel_diff'], '+.1e')})"
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Command line used by `flexure_job.sh`; see the module text."""
    parser = argparse.ArgumentParser(prog="python3 -m dataset.reevaluate", description="Solve a discrete design again.")
    commands = parser.add_subparsers(dest="command", required=True)
    plain = commands.add_parser("plain", help="write SAMPLE_FOLDER/plain/ for the solve as a plain 0/1 field")
    image = commands.add_parser("image", help="write SAMPLE_FOLDER/reeval/TRANSFORM/ for the solve of an image")
    comparison = commands.add_parser("compare", help="write reeval.json from the solved images")
    for command in (plain, image, comparison):
        command.add_argument("sample_dir", type=Path)
    image.add_argument("transform", choices=TRANSFORMS)
    comparison.add_argument("transforms", nargs="+", choices=TRANSFORMS, metavar="TRANSFORM")
    args = parser.parse_args(argv)
    try:
        if args.command == "plain":
            prepare_plain(args.sample_dir)
        elif args.command == "image":
            prepare_image(args.sample_dir, args.transform)
        else:
            _print(compare(args.sample_dir, args.transforms))
    except (RowError, SpecError, OSError, KeyError, TypeError, ValueError) as exc:
        print(f"reevaluate: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
