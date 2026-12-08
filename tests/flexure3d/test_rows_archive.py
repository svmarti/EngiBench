from pathlib import Path
import tarfile

import pytest

from tests.flexure3d.test_assemble_row import plain  # noqa: F401 (a fixture)
from tests.flexure3d.test_build_hf_dataset import make_row  # noqa: F401 (a fixture)
from tests.flexure3d.test_build_hf_dataset import MakeRow
from tools.flexure3d.dataset import rows_archive
from tools.flexure3d.dataset.assemble_row import write_row


def rows(make_row: MakeRow, folder: Path) -> Path:  # noqa: F811
    for batch, name, caps in (("block001", "a", {"tx": 0.05}), ("block002", "b", {"tz": 0.1, "rz": 0.2})):
        write_row(make_row(name, caps), folder / "rows" / batch / name)
    (folder / "rows" / "block001" / "a" / "reeval.json").write_text("{}", encoding="utf-8")
    return folder / "rows"


def test_the_archive_holds_the_rows_and_is_the_same_every_time(make_row: MakeRow, tmp_path: Path) -> None:  # noqa: F811
    source = rows(make_row, tmp_path)
    first = rows_archive.write_folder(source, tmp_path / "one", "abc123")
    assert rows_archive.write_folder(source, tmp_path / "two", "abc123") == first
    archive = tmp_path / "one" / rows_archive.ARCHIVE
    assert (tmp_path / "one" / "SHA256SUMS").read_text(encoding="utf-8") == f"{first}  {rows_archive.ARCHIVE}\n"
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        tar.extractall(tmp_path / "out", filter="data")
    assert names == [
        "rows/block001/a/reeval.json",
        "rows/block001/a/row.json",
        "rows/block001/a/row.npz",
        "rows/block002/b/row.json",
        "rows/block002/b/row.npz",
    ]
    for name in names:
        assert (tmp_path / "out" / name).read_bytes() == (tmp_path / name).read_bytes()
    readme = (tmp_path / "one" / "README.md").read_text(encoding="utf-8")
    assert "2 rows" in readme
    assert first in readme
    assert "`abc123`" in readme
    assert "not meant for `load_dataset`" in readme


def test_a_folder_with_other_files_is_refused(make_row: MakeRow, tmp_path: Path) -> None:  # noqa: F811
    source = rows(make_row, tmp_path)
    (source / "block002" / "b" / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match=r"notes\.txt"):
        rows_archive.write_folder(source, tmp_path / "one", "abc123")
