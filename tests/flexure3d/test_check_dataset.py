from pathlib import Path

import pytest

from tests.flexure3d.test_assemble_row import plain  # noqa: F401 (a fixture)
from tests.flexure3d.test_build_hf_dataset import make_row  # noqa: F401 (a fixture)
from tests.flexure3d.test_build_hf_dataset import MakeRow
from tools.flexure3d.dataset import build_hf_dataset
from tools.flexure3d.dataset import check_dataset
from tools.flexure3d.dataset.assemble_row import load_row
from tools.flexure3d.dataset.assemble_row import Row
from tools.flexure3d.dataset.assemble_row import write_row
from tools.flexure3d.dataset.build_hf_dataset import load_folder


def build(rows: list[Row], tmp_path: Path) -> tuple[Path, Path]:
    for row in rows:
        write_row(row, tmp_path / "rows" / "batch" / row.scalars["sample_id"])
    out = tmp_path / "dataset"
    assert build_hf_dataset.main([str(tmp_path / "rows" / "batch"), "--out", str(out), "--status", "a test"]) == 0
    return tmp_path / "rows", out


@pytest.fixture
def no_user(monkeypatch: pytest.MonkeyPatch) -> None:
    """A user name that appears nowhere, so that the result does not depend on who runs the test."""
    monkeypatch.setenv("USER", "nobody-of-this-name")


@pytest.mark.usefixtures("no_user")
def test_a_built_dataset_passes(make_row: MakeRow, tmp_path: Path) -> None:  # noqa: F811
    rows, out = build([make_row("a", {"tx": 0.05}), make_row("b", {"tz": 0.1, "rz": 0.2})], tmp_path)
    assert check_dataset.main([str(out), "--rows", str(rows)]) == 0


@pytest.mark.usefixtures("no_user")
def test_a_row_that_differs_from_the_verified_one_fails(make_row: MakeRow, tmp_path: Path) -> None:  # noqa: F811
    rows, out = build([make_row("a", {"tx": 0.05}), make_row("b", {"tz": 0.1, "rz": 0.2})], tmp_path)
    changed = load_row(rows / "batch" / "a")
    write_row(Row(changed.arrays, {**changed.scalars, "seed": 12345}), rows / "batch" / "a")
    with pytest.raises(AssertionError, match="seed"):
        check_dataset.check(load_folder(out), rows, "")


@pytest.mark.usefixtures("no_user")
def test_a_verified_row_that_is_missing_fails(make_row: MakeRow, tmp_path: Path) -> None:  # noqa: F811
    rows, out = build([make_row("a", {"tx": 0.05})], tmp_path)
    write_row(make_row("b", {"tz": 0.1}), rows / "batch" / "b")
    with pytest.raises(AssertionError, match="not in the dataset"):
        check_dataset.check(load_folder(out), rows, "")


@pytest.mark.usefixtures("no_user")
@pytest.mark.parametrize(
    ("text", "suspicious"),
    [
        ("/cluster/scratch/someone/run", True),
        ("C:\\Data\\run", True),
        ("on eu-abc-123", True),
        ("someone@example.org", True),
        ("Nobody-Of-This-Name wrote it", True),
        ("rx-c10, block 3, solid start", False),
        ("stopped by failure after 73 of 80 cycles", False),
    ],
)
def test_paths_names_and_addresses_are_found(text: str, *, suspicious: bool) -> None:
    assert bool(check_dataset.suspicious_pattern().search(text)) == suspicious
