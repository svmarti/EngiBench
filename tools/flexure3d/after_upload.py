"""Bring the repository in line with a new version of the dataset.

Two things depend on the rows of the dataset and have to change with every upload:

- the numbers in docs/problems/flexure3d.md, in the part between two comments;
- the reference value of the shared `simulate` test. The test solves the row that seed 1
  draws, so another dataset means another row. The value follows from the stored alphas.

    python -m tools.flexure3d.after_upload             from the dataset on the Hub
    python -m tools.flexure3d.after_upload FOLDER      from a dataset folder, before its upload
    python -m tools.flexure3d.after_upload --check     change nothing; exit code 1 if something is out of date

Run it in the top folder of the repository and commit what it changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, TYPE_CHECKING

import numpy as np

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.v0 import alpha_error

from .dataset.build_hf_dataset import load_folder
from .dataset.build_hf_dataset import repeat_differences

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

REPOSITORY = Path(__file__).resolve().parents[2]
PAGE = REPOSITORY / "docs" / "problems" / "flexure3d.md"
REFERENCE = REPOSITORY / "tests" / "reference" / "simulate" / "problems.flexure3d.v0.Flexure3D.json"
BEGIN = "<!-- Numbers of the dataset, written by after_upload of the dataset tools (tag flexure3d-dataset-v0): begin -->"
END = "<!-- Numbers of the dataset: end -->"


def dataset_numbers(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """The part of the page that depends on the rows."""
    usable = [row for name, rows in splits.items() if name != "flagged" for row in rows]
    everything = [row for rows in splits.values() for row in rows]

    def size(row: Mapping[str, Any]) -> int:
        return sum(row[f"compliant_{m}"] for m in MOTIONS)

    def largest(values: npt.NDArray[np.float64], what: str, digits: int) -> str:
        return f"{what} is {np.median(values):.{digits}f} % in the median and at most {values.max():.{digits}f} %."

    sizes = sorted({size(row) for row in everything})
    table = [
        "| Compliant motions | " + " | ".join(f"`{name}`" for name in splits) + " | total |",
        "| --- |" + " ---: |" * (len(splits) + 1),
        *(
            f"| {k} | "
            + " | ".join(str(sum(size(row) == k for row in rows)) for rows in splits.values())
            + f" | {sum(size(row) == k for row in everything)} |"
            for k in sizes
        ),
        "| **all** | " + " | ".join(str(len(rows)) for rows in splits.values()) + f" | {len(everything)} |",
    ]
    classes = {row["compliant_class"] for row in everything}
    alphas = np.array([[row[f"alpha_{m}"] for m in MOTIONS] for row in usable])
    threshold = np.array([row["alpha_max_rel_diff"] for row in usable])
    repeats = [value for _, value in repeat_differences([dict(row) for row in usable])]
    hours = [row["cpu_hours"] for row in everything]
    lines = [
        "Number of rows:",
        "",
        *table,
        "",
        f"- The rows cover {len(classes)} of the 38 classes of compliant motions.",
        f"- The alphas lie between {alphas.min():.3f} and {alphas.max():.3f}.",
        f"- The optimisations took {np.mean(hours):.1f} CPU-hours each, {sum(hours):.0f} in total.",
        f"- Thresholding changes the alphas of a design. {largest(100 * threshold, 'The largest of the six changes', 0)}",
    ]
    if repeats:
        lines.append(
            f"- Requests that were run more than once: {len(repeats)}. "
            f"{largest(100 * np.array(repeats), 'The largest difference of an alpha between their runs', 1)}"
        )
    return "\n".join(lines)


def new_page(page: str, numbers: str) -> str:
    """The page with other numbers."""
    before, _, rest = page.partition(BEGIN)
    _, found, after = rest.partition(END)
    if not found:
        raise ValueError(f"{PAGE} has no part between the two comments")
    return f"{before}{BEGIN}\n\n{numbers}\n\n{END}{after}"


def new_reference(reference: str, problem: Flexure3D) -> tuple[str, str]:
    """The content of the reference file for this dataset, and the row that it belongs to."""
    _, index = problem.random_design()
    row = problem.dataset["train"][index]
    target = {m: getattr(problem.config, f"alpha_{m}") for m in MOTIONS}
    old = json.loads(reference)
    value = alpha_error({m: row[f"alpha_{m}"] for m in MOTIONS}, target)
    # The value can come from a simulation, which differs by the tolerance of the solver.
    if abs(value / old["performance"][0] - 1.0) > old["rtol"] / 10:
        old["performance"] = [value]
    return json.dumps(old, indent=2) + "\n", f"row {index} of {len(problem.dataset['train'])} in train, {row['sample_id']}"


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; see the module text."""
    parser = argparse.ArgumentParser(description="Bring the repository in line with a new version of the dataset.")
    parser.add_argument("folder", nargs="?", type=Path, help="dataset folder (default: the dataset on the Hub)")
    parser.add_argument("--check", action="store_true", help="change nothing; exit code 1 if something is out of date")
    args = parser.parse_args(argv)
    problem = Flexure3D(seed=1, dataset=None if args.folder is None else load_folder(args.folder))
    splits = {
        name: list(split.remove_columns(["optimal_design", "optimal_design_continuous"]))
        for name, split in problem.dataset.items()
    }
    page, reference = PAGE.read_text(encoding="utf-8"), REFERENCE.read_text(encoding="utf-8")
    changed_reference, row = new_reference(reference, problem)
    print(f"the shared test simulates {row}")
    outdated = False
    for path, old, new in (
        (PAGE, page, new_page(page, dataset_numbers(splits))),
        (REFERENCE, reference, changed_reference),
    ):
        outdated |= old != new
        print(f"{path.relative_to(REPOSITORY).as_posix()}: {'up to date' if old == new else 'out of date'}")
        if old != new and not args.check:
            path.write_text(new, encoding="utf-8", newline="\n")
            print("  written")
    return int(args.check and outdated)


if __name__ == "__main__":
    sys.exit(main())
