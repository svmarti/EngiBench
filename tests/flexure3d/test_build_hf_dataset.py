from collections.abc import Callable
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model.settings import MOTIONS
from tests.flexure3d.test_assemble_row import edit
from tests.flexure3d.test_assemble_row import plain  # noqa: F401 (a fixture)
from tests.flexure3d.test_assemble_row import stored_mask
from tools.flexure3d.dataset import build_hf_dataset
from tools.flexure3d.dataset.assemble_row import assemble_row
from tools.flexure3d.dataset.assemble_row import Row
from tools.flexure3d.dataset.assemble_row import write_row
from tools.flexure3d.dataset.build_hf_dataset import assign_splits
from tools.flexure3d.dataset.build_hf_dataset import build
from tools.flexure3d.dataset.build_hf_dataset import COLUMNS
from tools.flexure3d.dataset.build_hf_dataset import flaws
from tools.flexure3d.dataset.build_hf_dataset import load_folder
from tools.flexure3d.dataset.build_hf_dataset import repeat_differences
from tools.flexure3d.dataset.sample_spec import class_name
from tools.flexure3d.dataset.sample_spec import SampleSpec

MakeRow = Callable[..., Row]


@pytest.fixture
def make_row(sample: Path, spec: SampleSpec, plain: Path) -> MakeRow:  # noqa: F811
    """Rows like the one of the fixture's run, with another request or other flags."""
    template = assemble_row(sample, spec, stored_mask)

    def make(sample_id: str, caps: dict[str, float], **changes: Any) -> Row:
        request = {
            **{f"compliant_{m}": m in caps for m in MOTIONS},
            **{f"cap_{m}": caps.get(m, math.nan) for m in MOTIONS},
            "compliant_class": class_name(caps),
        }
        return Row(template.arrays, {**template.scalars, "sample_id": sample_id, **request, **changes})

    return make


def many_rows(make_row: MakeRow) -> list[Row]:
    """Two classes with 30 and 20 different caps, each asked for twice."""
    rows = [make_row(f"a{k:02d}-{r}", {"tx": 0.02 + k / 1000}) for k in range(30) for r in range(2)]
    return rows + [make_row(f"b{k:02d}-{r}", {"tz": 0.02 + k / 1000, "rz": 0.1}) for k in range(20) for r in range(2)]


def test_the_splits_are_balanced_and_keep_requests_together(make_row: MakeRow) -> None:
    rows = many_rows(make_row)
    splits = assign_splits(rows)
    assert {name: len(members) for name, members in splits.items()} == {"train": 80, "val": 10, "test": 10}
    for members in splits.values():
        classes = [row.scalars["compliant_class"] for row in members]
        assert classes.count("tx") / len(classes) == pytest.approx(0.6)
    where = {row.scalars["sample_id"]: name for name, members in splits.items() for row in members}
    assert all(where[name] == where[name[:-1] + "0"] for name in where)
    # The order in which the rows are read does not matter.
    again = assign_splits(reversed(rows))
    assert {row.scalars["sample_id"]: name for name, members in again.items() for row in members} == where


@pytest.mark.parametrize(
    ("flaw", "reason"),
    [
        ({"cycles_done": 65, "stop_reason": "failure"}, "stopped by failure after 65 of 80 cycles"),
        ({"evaluation_complete": False}, "a response is incomplete"),
        ({"discrete_solve_complete": False}, "a response is incomplete"),
        ({"gate_ok": False, "gate_failed_checks": ["solid_fraction"]}, "fails the print check (solid_fraction)"),
    ],
    ids=str,
)
def test_other_rows_are_kept_apart(flaw: dict[str, Any], reason: str, make_row: MakeRow) -> None:
    rows = [*many_rows(make_row), make_row("x", {"tx": 0.02}, **flaw)]
    assert flaws(rows[-1]) == [reason]
    splits = assign_splits(rows)
    assert [row.scalars["sample_id"] for row in splits["flagged"]] == ["x"]
    assert {name: len(members) for name, members in splits.items() if name != "flagged"} == {
        "train": 80,
        "val": 10,
        "test": 10,
    }


def test_a_stopped_run_is_flagged_and_its_rerun_is_not(
    make_row: MakeRow, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    caps = {"rx": 0.1, "rz": 0.06}
    for batch, row in {
        "block001": make_row("b1", caps, request_id="r", cycles_done=73, stop_reason="failure"),
        "rerun": make_row("b1-rerun", caps, request_id="r"),
        "other": make_row("c", caps, request_id="s", cycles_done=3, stop_reason="failure"),
    }.items():
        write_row(row, tmp_path / batch / row.scalars["sample_id"])
    folders = [str(tmp_path / name) for name in ("block001", "rerun", "other")]
    assert build_hf_dataset.main([*folders, "--out", str(tmp_path / "dataset"), "--status", "x"]) == 0
    dataset = load_folder(tmp_path / "dataset")
    assert (dataset["train"]["sample_id"], dataset["flagged"]["sample_id"]) == (["b1-rerun"], ["b1", "c"])
    report = capsys.readouterr().out
    assert "b1: stopped by failure after 73 of 80 cycles; finished as: b1-rerun\n" in report
    assert "c: stopped by failure after 3 of 80 cycles; finished as: no other row\n" in report


def test_the_repeat_noise_is_the_alpha_that_differs_most(make_row: MakeRow) -> None:
    def run(name: str, request: str, scale: float) -> dict[str, Any]:
        alphas = {f"alpha_discrete_{m}": 0.5 for m in MOTIONS} | {"alpha_discrete_ry": 0.5 * scale}
        return build_hf_dataset.record(make_row(name, {"tx": 0.1}, request_id=request, **alphas))

    rows = [run("a", "1", 0.99), run("b", "1", 1.01), run("c", "1", 1.0), run("d", "2", 1.3)]
    ((row, difference),) = repeat_differences(rows)
    assert (row["sample_id"], difference) == ("a", pytest.approx(0.02))
    rows[1]["alpha_max_rel_diff"] = 0.3
    table = build_hf_dataset.repeat_table(rows)
    assert "| thresholding changes an alpha by more than 20 % in a run | 1 | 2.0 % | 2.0 % |" in table
    assert "thresholding changes no alpha" not in table


def test_the_conditions_are_the_discrete_response(make_row: MakeRow) -> None:
    row = make_row("x", {"tx": 0.1}, alpha_discrete_rz=math.nan)
    (record,) = build([row])["train"]
    assert list(record) == list(COLUMNS)
    assert record["alpha_tx"] == row.scalars["alpha_discrete_tx"] != row.scalars["alpha_continuous_tx"]
    assert record["alpha_continuous_tx"] == row.scalars["alpha_continuous_tx"]
    assert (record["alpha_rz"], record["cap_ty"], record["block"], record["seed"]) == (None, None, None, None)
    assert record["n_compliant"] == 1
    np.testing.assert_array_equal(record["optimal_design"], row.arrays["design_discrete"])
    np.testing.assert_array_equal(
        np.asarray(record["optimal_design_continuous"], dtype=np.float32), row.arrays["design_continuous"]
    )
    assert {f"alpha_{m}" for m in MOTIONS} == set(Flexure3D().conditions_keys)


def test_the_written_folder_loads_and_has_a_card(make_row: MakeRow, tmp_path: Path) -> None:
    for row in many_rows(make_row)[::4]:
        write_row(row, tmp_path / "rows" / row.scalars["sample_id"])
    out = tmp_path / "dataset"
    arguments = [str(tmp_path / "rows"), "--out", str(out), "--status", "Test data."]
    assert build_hf_dataset.main(arguments) == 0
    edit(next((tmp_path / "rows").glob("*/row.json")), lambda row: row.update(node_cpu="another"))
    assert build_hf_dataset.main(arguments) == 0  # replaces its own folder, and reads the new one
    dataset = load_folder(out)
    assert sum(len(dataset[name]) for name in ("train", "val", "test")) == 25  # noqa: PLR2004
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "**Status: Test data.**" in card
    assert "\nlicense: cc-by-nc-sa-4.0\n" in card
    sizes = [len(dataset[name]) for name in ("train", "val", "test")]
    assert f"| **all** | {' | '.join(map(str, sizes))} | 25 |" in card
    assert "| `tz-rz` | 8 | 1 | 1 | 10 |" in card
    explained = {
        name for text in re.findall(r"^\| (`.*?) \| ", card, flags=re.MULTILINE) for name in re.findall(r"`([^`]+)`", text)
    }
    for column in COLUMNS:
        family = re.sub(r"_(tx|ty|tz|rx|ry|rz)$", "_*", column)
        shared = re.sub(r"^(symmetry_mirror)_.$", r"\1_x", column)
        assert {column, family, shared, "alpha_tx" if family == "alpha_*" else ""} & explained, column


def test_a_folder_of_something_else_is_not_replaced(make_row: MakeRow, tmp_path: Path) -> None:
    write_row(make_row("x", {"tx": 0.1}), tmp_path / "rows" / "x")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "file.txt").touch()
    assert build_hf_dataset.main([str(tmp_path / "rows"), "--out", str(tmp_path / "other"), "--status", "x"]) != 0
    assert (tmp_path / "other" / "file.txt").is_file()
