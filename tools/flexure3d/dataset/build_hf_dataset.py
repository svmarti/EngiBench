"""Build the published dataset from finished rows.

Reads row folders as `assemble_row` writes them and writes a folder that the Hugging
Face `datasets` library loads, locally or from the Hub:

    README.md                        the dataset card, with the list of splits
    data/<split>-00000-of-00001.parquet

`train`, `val` and `test` hold the rows that finished all cycles, have complete
evaluations and pass the print check. All other rows are in a fourth split, `flagged`.

The split is 80 / 10 / 10 and deterministic. Rows with the same compliant motions and
caps stay together, whatever their starting design: repeats and different starts often end
in almost the same design. The groups are ordered by class, and within a class by a hash;
then one of every ten goes to `val` and one to `test`. Every class is thus represented in
proportion, up to rounding.

    python -m tools.flexure3d.dataset.build_hf_dataset --status TEXT --out FOLDER ROWS... [--push]

ROWS are folders that contain one folder per row. `--push` uploads FOLDER to the
dataset of the problem class. It needs a login (`hf auth login`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, TYPE_CHECKING

from datasets import Dataset
from datasets import DatasetDict
from datasets import Features
from datasets import List
from datasets import load_dataset
from datasets import Value
import numpy as np

from engibench.problems.flexure3d.model.settings import load
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.v0 import DATASET_ID

from .assemble_row import load_row

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .assemble_row import Row

SPLITS = ("train", "val", "test", "flagged")
_VAL_AT, _TEST_AT = 4, 9
"""Positions in every ten groups that go to `val` and to `test`."""

_DESIGN = List(List(List(Value("float32"))))

COLUMNS: dict[str, Any] = {
    "optimal_design": _DESIGN,
    **{f"alpha_{m}": Value("float64") for m in MOTIONS},
    "optimal_design_continuous": _DESIGN,
    **{f"alpha_continuous_{m}": Value("float64") for m in MOTIONS},
    **{f"alpha_export_{m}": Value("float64") for m in MOTIONS},
    # Request
    "sample_id": Value("string"),
    "request_id": Value("string"),
    "compliant_class": Value("string"),
    "block": Value("int32"),
    **{f"compliant_{m}": Value("bool") for m in MOTIONS},
    **{f"cap_{m}": Value("float64") for m in MOTIONS},
    "initial_design": Value("string"),
    "seed": Value("int64"),
    "cycles_requested": Value("int32"),
    # Quality
    "cycles_done": Value("int32"),
    "stop_reason": Value("string"),
    "evaluation_complete": Value("bool"),
    "discrete_solve_complete": Value("bool"),
    "history_check_ok": Value("bool"),
    "gate_ok": Value("bool"),
    "gate_failed_checks": List(Value("string")),
    "load_reductions": Value("int32"),
    "rescue_attempts": Value("int32"),
    "solid_fraction_discrete": Value("float64"),
    "grey_fraction": Value("float64"),
    "alpha_max_rel_diff": Value("float64"),
    **{f"symmetry_{name}": Value("float64") for name in ("mirror_x", "mirror_y", "mirror_z", "swap_xy")},
    # Provenance
    "flexure_to_version": Value("string"),
    "flexure_to_commit": Value("string"),
    "engibench_commit": Value("string"),
    "firedrake_version": Value("string"),
    "ranks": Value("int32"),
    "node_cpu": Value("string"),
    "cpu_hours": Value("float64"),
    "timestamp_utc": Value("string"),
}
"""The columns and their types. Their names are the ones of the rows, with two exceptions:
`optimal_design` is `design_discrete`, and `alpha_<motion>` is `alpha_discrete_<motion>`."""


def record(row: Row) -> dict[str, Any]:
    """One row as a dataset record. A missing number is None."""
    special = {
        "optimal_design": row.arrays["design_discrete"].astype(np.float32).tolist(),
        "optimal_design_continuous": row.arrays["design_continuous"].astype(np.float32).tolist(),
        **{f"alpha_{m}": row.scalars[f"alpha_discrete_{m}"] for m in MOTIONS},
    }
    out = {name: special[name] if name in special else row.scalars[name] for name in COLUMNS}
    return {name: None if isinstance(value, float) and math.isnan(value) else value for name, value in out.items()}


def is_usable(row: Row) -> bool:
    """Whether a row belongs to `train`, `val` or `test`."""
    s = row.scalars
    finished = s["cycles_done"] == s["cycles_requested"] or s["converged"]
    return bool(finished and s["evaluation_complete"] and s["discrete_solve_complete"] and s["gate_ok"])


def split_key(scalars: dict[str, Any]) -> tuple[str, str]:
    """Class and group of a row. Rows with the same key stay in the same split."""
    caps = {m: scalars[f"cap_{m}"] for m in MOTIONS if scalars[f"compliant_{m}"]}
    group = json.dumps([caps, scalars["n"], scalars["regime"]], sort_keys=True)
    return scalars["compliant_class"], hashlib.sha256(group.encode()).hexdigest()


def assign_splits(rows: Iterable[Row]) -> dict[str, list[Row]]:
    """Distribute the rows; see the module text. Rows are ordered by their sample id."""
    out: dict[str, list[Row]] = {name: [] for name in SPLITS}
    ordered = sorted(rows, key=lambda row: row.scalars["sample_id"])
    keys = sorted({split_key(row.scalars) for row in ordered if is_usable(row)})
    position = {key: k % 10 for k, key in enumerate(keys)}
    for row in ordered:
        if not is_usable(row):
            out["flagged"].append(row)
        else:
            out[{_VAL_AT: "val", _TEST_AT: "test"}.get(position[split_key(row.scalars)], "train")].append(row)
    return {name: members for name, members in out.items() if members}


def build(rows: Iterable[Row]) -> DatasetDict:
    """The dataset of the given rows."""
    features = Features(COLUMNS)
    return DatasetDict(
        {
            name: Dataset.from_list([record(row) for row in members], features=features)
            for name, members in assign_splits(rows).items()
        }
    )


def read_rows(folders: Sequence[Path]) -> list[Row]:
    """All rows in the given folders. Every sample id may appear once."""
    rows = [load_row(path.parent) for folder in folders for path in sorted(folder.glob("*/row.json"))]
    repeated = [name for name, count in Counter(row.scalars["sample_id"] for row in rows).items() if count > 1]
    if repeated or not rows:
        raise ValueError(f"sample ids that appear more than once: {repeated}" if repeated else "no rows found")
    return rows


# ---------------------------------------------------------------- the card
def card(dataset: DatasetDict, repo_id: str, status: str) -> str:
    """The dataset card: the list of splits for `load_dataset`, then the text of `dataset_card.md`."""
    every = [
        row for split in dataset.values() for row in split.remove_columns(["optimal_design", "optimal_design_continuous"])
    ]

    def values(name: str) -> str:
        return ", ".join(sorted({str(row[name]) for row in every}))

    sizes = {name: len(split) for name, split in dataset.items()}
    total = sum(sizes.values())
    size_class = next(
        f"n<{limit}" if limit == "1K" else f"1K<n<{limit}" for n, limit in ((1000, "1K"), (10_000, "10K")) if total < n
    )
    header = ["---", "pretty_name: Flexure 3D v0", "task_categories: [other]", f"size_categories: [{size_class}]"]
    header += [
        "tags: [engineering, topology-optimization, inverse-design, engibench]",
        "configs:",
        "- config_name: default",
    ]
    header += ["  data_files:"]
    for name in dataset:
        header += [f"  - split: {name}", f"    path: data/{name}-*"]
    classes = Counter(row["compliant_class"] for row in every)
    text = Path(__file__).with_name("dataset_card.md").read_text(encoding="utf-8")
    fields = {
        "STATUS": status,
        "REPO_ID": repo_id,
        "SIZES": "\n".join(f"| `{name}` | {size} |" for name, size in sizes.items()),
        "TOTAL": str(total),
        "CLASSES": ", ".join(f"`{name}` {count}" for name, count in sorted(classes.items())),
        "CPU_HOURS": f"{sum(row['cpu_hours'] for row in every):.0f}",
        "CYCLES": values("cycles_requested"),
        "RANKS": values("ranks"),
        "FLEXURE_TO": f"{values('flexure_to_version')} (commit {values('flexure_to_commit')})",
        "FIREDRAKE": values("firedrake_version"),
        "ENGIBENCH_COMMIT": values("engibench_commit"),
        "TRANSLATION": f"{load('tx'):g}",
        "ROTATION": f"{load('rx'):g}",
    }
    for name, value in fields.items():
        text = text.replace("{{" + name + "}}", value)
    if "{{" in text:
        raise ValueError(f"the card template has an unknown field: {text[text.index('{{') :][:40]}")
    return "\n".join([*header, "---", ""]) + "\n" + text


def write(dataset: DatasetDict, folder: Path, repo_id: str, status: str) -> None:
    """Write the dataset folder and check that it loads as it was built."""
    if folder.exists():
        if not ((folder / "data").is_dir() and (folder / "README.md").is_file()):
            raise ValueError(f"{folder} exists and is not a dataset folder; choose another one")
        shutil.rmtree(folder)
    (folder / "data").mkdir(parents=True)
    for name, split in dataset.items():
        split.to_parquet(folder / "data" / f"{name}-00000-of-00001.parquet")
    (folder / "README.md").write_text(card(dataset, repo_id, status), encoding="utf-8", newline="\n")
    loaded = load_folder(folder)
    for name, split in dataset.items():
        if loaded[name].features != split.features or loaded[name].to_dict() != split.to_dict():
            raise ValueError(f"split {name} changes when it is written and read again")


def load_folder(folder: Path) -> DatasetDict:
    """Load a dataset folder from the disk.

    With its usual cache, `load_dataset` can return an older dataset from a folder with
    the same name.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as cache:
        return load_dataset(str(folder), cache_dir=cache, keep_in_memory=True)


def push(folder: Path, repo_id: str, message: str) -> str:
    """Upload the folder to the Hub, replacing what is there. Returns the address."""
    from huggingface_hub import HfApi  # noqa: PLC0415 (only for uploads)

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=folder,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
        delete_patterns=["data/*", "README.md"],
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; see the module text."""
    parser = argparse.ArgumentParser(description="Build the published Flexure3D dataset from finished rows.")
    parser.add_argument("rows", nargs="+", type=Path, metavar="ROWS", help="folder that contains one folder per row")
    parser.add_argument("--out", type=Path, required=True, help="folder for the dataset; an existing one is replaced")
    parser.add_argument("--status", required=True, help="what this version is, for the card, for example 'Pilot: ...'")
    parser.add_argument("--push", action="store_true", help=f"upload to {DATASET_ID}")
    args = parser.parse_args(argv)
    try:
        rows = read_rows(args.rows)
        dataset = build(rows)
        write(dataset, args.out, DATASET_ID, args.status)
    except (OSError, ValueError, KeyError) as error:
        print(f"build_hf_dataset: {error}", file=sys.stderr)
        return 2
    groups = {name: len({split_key(row.scalars) for row in members}) for name, members in assign_splits(rows).items()}
    for name, split in dataset.items():
        print(f"{name:8s} {len(split):5d} rows, {groups[name]:4d} different sets of caps")
    size = sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file())
    print(f"written to {args.out}, {size / 1e6:.1f} MB; it loads as it was built")
    if args.push:
        print(f"uploaded: {push(args.out, DATASET_ID, args.status)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
