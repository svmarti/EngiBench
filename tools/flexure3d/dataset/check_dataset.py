"""Check a built dataset folder before its upload, or the dataset on the Hub after it.

    python -m tools.flexure3d.dataset.check_dataset FOLDER --rows ROWS [--hub]

FOLDER is what `build_hf_dataset --out` wrote; ROWS is the folder of verified rows that it was
built from (`ROWS/<batch>/<sample>/`, see `verify_rows`). The check covers

  - the shape and the values of all designs, and that every row of ROWS is in the dataset once;
  - every column of every row equals the verified row;
  - every stored discrete design comes back unchanged from thresholding and repair, the stored
    continuous one gives the stored discrete one, and the print check gives the stored verdict;
  - rows with the same class and caps are in one split only, the flagged ones aside;
  - the texts in the rows and the card hold no paths, user names, node names or addresses.

With `--hub` the dataset of the problem class (`DATASET_ID`) is downloaded without a login into
an empty cache, compared with FOLDER column by column, and then checked as above.
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, TYPE_CHECKING

from datasets import load_dataset
import numpy as np

from engibench.problems.flexure3d.model.discrete import discretize
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.v0 import DATASET_ID

from .assemble_row import load_row
from .build_hf_dataset import COLUMNS
from .build_hf_dataset import load_folder
from .build_hf_dataset import record

if TYPE_CHECKING:
    from collections.abc import Sequence

    from datasets import DatasetDict

_FREE_TEXT = ("sample_id", "request_id", "timestamp_utc")
"""Text columns that are names or times, not free text."""


def _same(a: Any, b: Any) -> bool:
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isclose(a, b, rel_tol=1e-15))


def hub_dataset(local: DatasetDict) -> DatasetDict:
    """The dataset on the Hub, after checking that it equals the local one in every column."""
    from huggingface_hub import HfApi  # noqa: PLC0415 (only for this check)

    info = HfApi(token=False).dataset_info(DATASET_ID)
    licence = info.card_data.license if info.card_data else None
    print(f"{DATASET_ID}: private {info.private}, gated {info.gated}, revision {(info.sha or '')[:10]}, licence {licence}")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as cache:
        hub = load_dataset(DATASET_ID, cache_dir=cache, keep_in_memory=True, token=False)
    assert list(hub) == list(local), (list(hub), list(local))
    different = [(s, c) for s in local for c in COLUMNS if hub[s][c] != local[s][c]]
    print("columns that differ from the local folder:", different or "none")
    assert not different
    return hub


def suspicious_pattern() -> re.Pattern[str]:
    """Paths, Euler's node names, addresses, and the name of the user who runs the check."""
    parts = [r"/cluster", r"/home/", r"/Users/", r"[A-Z]:\\", r"eu-[a-z0-9]+-\d+", r"@"]
    user = os.environ.get("USER") or os.environ.get("USERNAME") or getpass.getuser()
    if len(user) > 2:  # noqa: PLR2004 (a very short name would match ordinary words)
        parts.append(re.escape(user))
    return re.compile("|".join(parts), re.IGNORECASE)


def check(dataset: DatasetDict, rows_folder: Path, card: str) -> list[str]:
    """Check the dataset against the verified rows. Returns the suspicious texts it found."""
    rows = {path.parent.name: load_row(path.parent) for path in rows_folder.glob("*/*/row.json")}
    seen: set[str] = set()
    where: dict[tuple[str, str], str] = {}
    texts: set[str] = set()
    n = None
    for split, part in dataset.items():
        assert list(part.column_names) == list(COLUMNS), split
        for row in part:
            name = row["sample_id"]
            assert name not in seen, f"{name} appears twice"
            seen.add(name)
            assert name in rows, f"{name} is not among the verified rows"
            stored = record(rows[name])
            wrong = [c for c in COLUMNS if not _same(row[c], stored[c])]
            assert not wrong, (name, wrong)
            discrete, continuous = (
                np.asarray(row[c], dtype=np.float32) for c in ("optimal_design", "optimal_design_continuous")
            )
            n = n or discrete.shape[0]
            assert discrete.shape == continuous.shape == (n, n, n), name
            assert set(np.unique(discrete)) <= {0.0, 1.0}, name
            assert continuous.min() >= 0, name
            assert continuous.max() <= 1, name
            for density in (discrete, continuous):
                result = discretize(density, 0.5)
                assert np.array_equal(result.design, discrete), name
                assert result.printable == row["gate_ok"], name
            if split != "flagged":
                key = (row["compliant_class"], json.dumps({m: row[f"cap_{m}"] for m in MOTIONS}))
                assert where.setdefault(key, split) == split, f"{name}: its caps are also in {where[key]}"
                assert all(0 < row[f"alpha_{m}"] < 1 for m in MOTIONS), name
            texts |= {str(v) for c, v in row.items() if isinstance(v, str) and c not in _FREE_TEXT}
    missing, extra = sorted(set(rows) - seen), sorted(seen - set(rows))
    assert not missing, f"verified rows that are not in the dataset: {missing}"
    assert not extra, f"rows of the dataset that are not verified: {extra}"
    print(
        {name: len(part) for name, part in dataset.items()},
        f"= {len(seen)} rows; designs, print checks and all {len(COLUMNS)} columns as in the verified rows",
    )
    print("different texts in the rows:", sorted(texts))
    pattern = suspicious_pattern()
    return [t for t in [*texts, *card.splitlines()] if pattern.search(t)]


def main(argv: Sequence[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, metavar="FOLDER", help="the built dataset folder")
    parser.add_argument("--rows", type=Path, required=True, help="the verified rows it was built from")
    parser.add_argument("--hub", action="store_true", help=f"also compare with {DATASET_ID} on the Hub, and check that")
    args = parser.parse_args(argv)
    dataset = load_folder(args.folder)
    if args.hub:
        dataset = hub_dataset(dataset)
    found = check(dataset, args.rows, (args.folder / "README.md").read_text(encoding="utf-8"))
    print("paths, user or node names, addresses:", found or "none")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
