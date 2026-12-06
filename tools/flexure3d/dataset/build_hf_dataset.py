"""Build the published dataset from finished rows.

Reads row folders as `assemble_row` writes them and writes a folder that the Hugging
Face `datasets` library loads, locally or from the Hub:

    README.md                        the dataset card, with the list of splits
    data/<split>-00000-of-00001.parquet

`train`, `val` and `test` hold the rows that finished all cycles, have complete
evaluations and pass the print check. All other rows are in a fourth split, `flagged`.
Where a request was run again because its first run stopped, the first row is thus in
`flagged` and the finished one in another split. They share the `request_id`.

The split is 80 / 10 / 10 and deterministic. Rows with the same compliant motions and
caps stay together, whatever their starting design: repeats and different starts often end
in almost the same design. The groups are ordered by class, and within a class by a hash;
then one of every ten goes to `val` and one to `test`. Every class is thus represented in
proportion, up to rounding.

    python -m tools.flexure3d.dataset.build_hf_dataset --status TEXT --out FOLDER ROWS... [--push]

ROWS are folders that contain one folder per row, for example one for every batch.
`--push` uploads FOLDER to the dataset of the problem class. It needs a login
(`hf auth login`).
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
    from collections.abc import Iterable, Mapping, Sequence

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
    "n_compliant": Value("int32"),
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
"""The columns and their types. Their names are the ones of the rows, with three exceptions:
`optimal_design` is `design_discrete`, `alpha_<motion>` is `alpha_discrete_<motion>`, and
`n_compliant` is the number of compliant motions."""


def record(row: Row) -> dict[str, Any]:
    """One row as a dataset record. A missing number is None."""
    special = {
        "optimal_design": row.arrays["design_discrete"].astype(np.float32).tolist(),
        "optimal_design_continuous": row.arrays["design_continuous"].astype(np.float32).tolist(),
        **{f"alpha_{m}": row.scalars[f"alpha_discrete_{m}"] for m in MOTIONS},
        "n_compliant": sum(row.scalars[f"compliant_{m}"] for m in MOTIONS),
    }
    out = {name: special[name] if name in special else row.scalars[name] for name in COLUMNS}
    return {name: None if isinstance(value, float) and math.isnan(value) else value for name, value in out.items()}


def flaws(row: Row) -> list[str]:
    """Why a row belongs to `flagged`; empty for a row of `train`, `val` or `test`."""
    s = row.scalars
    out = []
    if s["cycles_done"] != s["cycles_requested"] and not s["converged"]:
        out.append(f"stopped by {s['stop_reason']} after {s['cycles_done']} of {s['cycles_requested']} cycles")
    if not (s["evaluation_complete"] and s["discrete_solve_complete"]):
        out.append("a response is incomplete")
    if not s["gate_ok"]:
        out.append(f"fails the print check ({', '.join(s['gate_failed_checks'])})")
    return out


def split_key(scalars: dict[str, Any]) -> tuple[str, str]:
    """Class and group of a row. Rows with the same key stay in the same split."""
    caps = {m: scalars[f"cap_{m}"] for m in MOTIONS if scalars[f"compliant_{m}"]}
    group = json.dumps([caps, scalars["n"], scalars["regime"]], sort_keys=True)
    return scalars["compliant_class"], hashlib.sha256(group.encode()).hexdigest()


def assign_splits(rows: Iterable[Row]) -> dict[str, list[Row]]:
    """Distribute the rows; see the module text. Rows are ordered by their sample id."""
    out: dict[str, list[Row]] = {name: [] for name in SPLITS}
    ordered = sorted(rows, key=lambda row: row.scalars["sample_id"])
    keys = sorted({split_key(row.scalars) for row in ordered if not flaws(row)})
    position = {key: k % 10 for k, key in enumerate(keys)}
    for row in ordered:
        if flaws(row):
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
def _table(head: Sequence[str], lines: Iterable[Sequence[object]]) -> str:
    """A Markdown table. All columns but the first hold numbers."""
    rows = [head, ["---", *["---:"] * (len(head) - 1)], *lines]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def class_table(splits: Mapping[str, Sequence[dict[str, Any]]]) -> str:
    """The number of rows of every class in every split, small sets first."""
    counts = {name: Counter(row["compliant_class"] for row in members) for name, members in splits.items()}
    total = sum(counts.values(), Counter())
    sizes = {row["compliant_class"]: row["n_compliant"] for members in splits.values() for row in members}
    order = sorted(total, key=lambda name: (sizes[name], [MOTIONS.index(m) for m in name.split("-")]))
    return _table(
        ["Class", *(f"`{name}`" for name in splits), "total"],
        [
            *([f"`{c}`", *(counts[name][c] for name in splits), total[c]] for c in order),
            ["**all**", *(counts[name].total() for name in splits), total.total()],
        ],
    )


def repeat_differences(rows: Iterable[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
    """For every request that was run more than once: one of its rows, and the largest difference of an alpha.

    The difference of an alpha is the one between the largest and the smallest value of
    the runs, relative to their mean.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["request_id"], []).append(row)
    out = []
    for members in groups.values():
        if len(members) > 1:
            alphas = np.array([[row[f"alpha_{m}"] for m in MOTIONS] for row in members])
            out.append((members[0], float(np.max(np.ptp(alphas, axis=0) / alphas.mean(axis=0)))))
    return out


THIN = 0.2
"""A design whose alphas change by more than this when it is thresholded has thin parts."""


def repeat_table(rows: Iterable[dict[str, Any]]) -> str:
    """How far apart the alphas of repeated requests are."""
    rows = list(rows)
    thresholding: dict[str, float] = {}
    for row in rows:
        thresholding[row["request_id"]] = max(thresholding.get(row["request_id"], 0.0), row["alpha_max_rel_diff"])
    kinds: dict[str, list[float]] = {}
    for row, value in repeat_differences(rows):
        n = row["n_compliant"]
        names = [f"{n} compliant motion{'s' if n > 1 else ''}"]
        if row["initial_design"] == "solid" and row["compliant_tz"]:
            names.append("solid start and compliant `tz`")
        if thresholding[row["request_id"]] > THIN:
            names.append(f"thresholding changes an alpha by more than {100 * THIN:.0f} % in a run")
        else:
            names.append(f"thresholding changes no alpha by more than {100 * THIN:.0f} %")
        for name in (*names, "**all**"):
            kinds.setdefault(name, []).append(value)
    # In alphabetical order, but with the total at the end.
    lines = [
        [name, len(values), f"{100 * float(np.median(values)):.1f} %", f"{100 * max(values):.1f} %"]
        for name, values in sorted(kinds.items(), key=lambda item: (item[0] == "**all**", item[0]))
    ]
    head = ["Requests with", "run more than once", "median of the largest difference of an alpha", "largest"]
    return _table(head, lines) if lines else "No request was run more than once."


def _thin_share(rows: Sequence[dict[str, Any]]) -> str:
    """The share of designs whose alphas change by more than `THIN` when they are thresholded."""
    return f"{100 * float(np.mean([row['alpha_max_rel_diff'] > THIN for row in rows])):.0f} %"


def _export_effect(rows: Iterable[dict[str, Any]]) -> str:
    """By how much flexure_to's density floor raises the alphas of compliant motions (median)."""
    ratios = [row[f"alpha_export_{m}"] / row[f"alpha_{m}"] for row in rows for m in MOTIONS if row[f"compliant_{m}"]]
    return f"{100 * (float(np.median(ratios)) - 1):.0f} %"


def card(dataset: DatasetDict, repo_id: str, status: str) -> str:
    """The dataset card: the list of splits for `load_dataset`, then the text of `dataset_card.md`."""
    splits = {
        name: list(split.remove_columns(["optimal_design", "optimal_design_continuous"])) for name, split in dataset.items()
    }
    every = [row for members in splits.values() for row in members]
    usable = [row for name, members in splits.items() if name != "flagged" for row in members]

    def values(name: str) -> str:
        return ", ".join(sorted({str(row[name]) for row in every}))

    total = len(every)
    size_class = next(
        f"n<{limit}" if limit == "1K" else f"1K<n<{limit}" for n, limit in ((1000, "1K"), (10_000, "10K")) if total < n
    )
    header = ["---", "license: cc-by-nc-sa-4.0", "pretty_name: Flexure 3D v0", "task_categories: [other]"]
    header += [f"size_categories: [{size_class}]"]
    header += [
        "tags: [engineering, topology-optimization, inverse-design, engibench]",
        "configs:",
        "- config_name: default",
    ]
    header += ["  data_files:"]
    for name in dataset:
        header += [f"  - split: {name}", f"    path: data/{name}-*"]
    text = Path(__file__).with_name("dataset_card.md").read_text(encoding="utf-8")
    fields = {
        "STATUS": status,
        "REPO_ID": repo_id,
        "CLASSES": class_table(splits),
        "N_CLASSES": str(len({row["compliant_class"] for row in every})),
        "REPEATS": repeat_table(usable),
        "EXPORT_EFFECT": _export_effect(usable),
        "THIN_SHARE": _thin_share(usable),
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
    splits = assign_splits(rows)
    for name, members in splits.items():
        print(
            f"{name:8s} {len(members):5d} rows, {len({split_key(row.scalars) for row in members}):4d} different sets of caps"
        )
    for row in splits.get("flagged", []):
        s = row.scalars
        finished = [r.scalars["sample_id"] for r in rows if r.scalars["request_id"] == s["request_id"] and not flaws(r)]
        print(f"  flagged: {s['sample_id']}: {'; '.join(flaws(row))}; finished as: {', '.join(finished) or 'no other row'}")
    size = sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file())
    print(f"written to {args.out}, {size / 1e6:.1f} MB; it loads as it was built")
    if args.push:
        print(f"uploaded: {push(args.out, DATASET_ID, args.status)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
