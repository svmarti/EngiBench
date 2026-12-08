"""Pack the verified rows of a dataset version into one archive, for a repository of their own.

The published dataset has the columns that users need. A larger dataset is built from the row
folders (`row.json`, `row.npz`), which also hold the run settings, the stiffnesses and the
provenance. They are published next to the dataset, in the dataset repository `<DATASET_ID>_rows`:

    README.md                     what the rows are, and how to build with them
    <name>_rows.tar.gz            rows/<batch>/<sample>/row.json, row.npz (and reeval.json, if any)
    SHA256SUMS                    the checksum of the archive

    python -m tools.flexure3d.dataset.rows_archive pack ROWS --out FOLDER --revision REV
    python -m tools.flexure3d.dataset.rows_archive push FOLDER

ROWS holds one folder per batch, as `verify_rows` writes it. REV is the Hub revision of the dataset
that was built from these rows. `push` uploads FOLDER to `<DATASET_ID>_rows`; it needs a login
with write access (`hf auth login`). The archive is the same, byte for byte, every time it is
packed from the same rows with the same zlib.

To use the rows: download the repository, check the archive with `sha256sum -c SHA256SUMS`, and
`tar -xzf` it; then `build_hf_dataset` takes the folders below `rows/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
from pathlib import Path
import sys
import tarfile
from typing import TYPE_CHECKING

from engibench.problems.flexure3d.v0 import DATASET_ID

if TYPE_CHECKING:
    from collections.abc import Sequence

FILES = ("row.json", "row.npz", "reeval.json")
"""The files a row folder may hold. The first two are required."""
MTIME = int(dt.datetime(2026, 12, 6, tzinfo=dt.timezone.utc).timestamp())
"""The time stamp of every member: the day version 0 was frozen. It keeps the archive reproducible."""
NAME = DATASET_ID.split("/")[-1]
REPO_ID = f"{DATASET_ID}_rows"
ARCHIVE = f"{NAME}_rows.tar.gz"


def row_files(rows: Path) -> list[Path]:
    """All files of the row folders below `rows` (`rows/<batch>/<sample>/<file>`), sorted."""
    folders = sorted(path.parent for path in rows.glob("*/*/row.json"))
    if not folders:
        raise ValueError(f"no row folders below {rows}")
    files = []
    for folder in folders:
        names = sorted(path.name for path in folder.iterdir())
        unknown = sorted(set(names) - set(FILES))
        if unknown or "row.npz" not in names:
            raise ValueError(f"{folder}: needs row.json and row.npz, and nothing but {FILES}; has {names}")
        files += [folder / name for name in names]
    return files


def pack(rows: Path, archive: Path) -> tuple[int, int, str]:
    """Write the archive. Returns the number of rows, of files, and the SHA-256 of the archive."""
    files = row_files(rows)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in files:
            data = path.read_bytes()
            info = tarfile.TarInfo("rows/" + path.relative_to(rows).as_posix())
            info.size, info.mtime, info.mode = len(data), MTIME, 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    with archive.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as out:
        out.write(buffer.getvalue())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    return sum(path.name == "row.json" for path in files), len(files), digest


def card(rows: int, files: int, digest: str, size: int, revision: str) -> str:
    """The README of the repository."""
    return f"""---
license: cc-by-nc-sa-4.0
viewer: false
pretty_name: {NAME} rows
tags:
  - engibench
  - flexure3d
---

# {NAME}: the row folders

These are the {rows} rows of [`{DATASET_ID}`](https://huggingface.co/datasets/{DATASET_ID}), revision
`{revision}`, as the tools that made it wrote them. **This repository is not meant for `load_dataset`:**
use `{DATASET_ID}` for that. It is for whoever builds a larger version of the dataset that contains these
rows.

| File | Content |
| --- | --- |
| `{ARCHIVE}` | {files} files, {size / 1e6:.1f} MB: `rows/<batch>/<sample>/row.json` and `row.npz`, and `reeval.json` where the symmetry of a design was checked by solving its images |
| `SHA256SUMS` | the checksum of the archive: `{digest}` |

`row.npz` holds the continuous and the discrete design. `row.json` holds every column of the published dataset and
also what it leaves out: the stiffnesses `K` of all three responses, whether and by how much each cap was met, the
density floors, `g_max` and convergence, the warnings of the print check, the smallest feature, the mean density and
the solid fraction of the continuous design, the fraction of cells near the cutoff, the mesh size, the regime and the
cutoff, the run settings as `flexure_to` resolved them, the solver overrides, the name of the image file, the wall
times of the run, the evaluation and the discrete solve, and where the CPU-hours come from.

**Building with the rows.** The tools are at the tag
[`flexure3d-dataset-v0`](https://github.com/svmarti/EngiBench/tree/flexure3d-dataset-v0/tools/flexure3d) of the
fork `svmarti/EngiBench`; their README describes every step. In short:

```bash
hf download {REPO_ID} --repo-type dataset --local-dir {NAME}_rows
cd {NAME}_rows && sha256sum -c SHA256SUMS && tar -xzf {ARCHIVE} && cd ..
python -m tools.flexure3d.dataset.build_hf_dataset --status "..." --out NEW {NAME}_rows/rows/* NEW_ROWS/*
```

Built from these {rows} rows alone, the builder gives the data files of revision `{revision}` of `{DATASET_ID}` again, byte
for byte.
A dataset with more rows gets a new name, because the builder draws the splits again.

**Licence:** CC BY-NC-SA 4.0, as the dataset.
"""


def write_folder(rows: Path, out: Path, revision: str) -> str:
    """Write the folder for the repository. Returns the SHA-256 of the archive."""
    out.mkdir(parents=True, exist_ok=True)
    unexpected = sorted(p.name for p in out.iterdir() if p.name not in ("README.md", ARCHIVE, "SHA256SUMS"))
    if unexpected:
        raise ValueError(f"{out} holds other files: {unexpected}; choose an empty folder")
    archive = out / ARCHIVE
    n, files, digest = pack(rows, archive)
    (out / "SHA256SUMS").write_text(f"{digest}  {ARCHIVE}\n", encoding="utf-8", newline="\n")
    (out / "README.md").write_text(card(n, files, digest, archive.stat().st_size, revision), encoding="utf-8", newline="\n")
    print(f"{n} rows, {files} files, {archive.stat().st_size / 1e6:.1f} MB in {archive}")
    print(f"sha256 {digest}")
    return digest


def push(folder: Path) -> str:
    """Upload the folder to the repository of the rows, replacing what is there. Returns the address."""
    from huggingface_hub import HfApi  # noqa: PLC0415 (only for uploads)

    expected = sorted(("README.md", ARCHIVE, "SHA256SUMS"))
    if sorted(p.name for p in folder.iterdir()) != expected:
        raise ValueError(f"{folder} must hold exactly {expected}")
    digest = (folder / "SHA256SUMS").read_text(encoding="utf-8").split()[0]
    if hashlib.sha256((folder / ARCHIVE).read_bytes()).hexdigest() != digest:
        raise ValueError(f"{ARCHIVE} does not match SHA256SUMS")
    api = HfApi()
    api.create_repo(REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=REPO_ID, repo_type="dataset", commit_message=f"The rows of {DATASET_ID}")
    return f"https://huggingface.co/datasets/{REPO_ID}"


def main(argv: Sequence[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("pack", help="write the folder for the repository")
    packing.add_argument("rows", type=Path, help="folder with one folder per batch")
    packing.add_argument("--out", type=Path, required=True, help="folder to write; empty or an earlier one")
    packing.add_argument("--revision", required=True, help="the Hub revision of the dataset built from these rows")
    pushing = commands.add_parser("push", help=f"upload the folder to {REPO_ID}")
    pushing.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "pack":
        write_folder(args.rows, args.out, args.revision)
    else:
        print(f"uploaded: {push(args.folder)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
