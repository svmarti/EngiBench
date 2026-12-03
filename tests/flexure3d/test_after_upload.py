"""The command that follows an upload of the dataset."""

import json
from pathlib import Path
import shutil

import pytest

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.v0 import alpha_error
from tests.flexure3d.test_assemble_row import plain  # noqa: F401 (a fixture)
from tests.flexure3d.test_build_hf_dataset import make_row  # noqa: F401 (a fixture)
from tests.flexure3d.test_build_hf_dataset import MakeRow
from tools.flexure3d import after_upload
from tools.flexure3d.dataset import build_hf_dataset
from tools.flexure3d.dataset.build_hf_dataset import build
from tools.flexure3d.dataset.build_hf_dataset import load_folder


def test_the_page_and_the_reference_value_follow_the_dataset(
    make_row: MakeRow,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        make_row(f"a{k:02d}", {"tx": 0.1 + k / 100}, request_id=str(k), alpha_discrete_rx=0.2 + k / 100) for k in range(10)
    ]
    rows.append(make_row("a00-rep", {"tx": 0.1}, request_id="0", alpha_discrete_rx=0.201))
    rows.append(make_row("b", {"tz": 0.1, "rz": 0.1}, gate_ok=False, gate_failed_checks=["solid_fraction"]))
    folder = tmp_path / "dataset"
    build_hf_dataset.write(build(rows), folder, "somebody/something", "Test data.")
    for name in ("PAGE", "REFERENCE"):
        source = getattr(after_upload, name)
        monkeypatch.setattr(after_upload, name, tmp_path / source.name)
        shutil.copyfile(source, tmp_path / source.name)
    monkeypatch.setattr(after_upload, "REPOSITORY", tmp_path)
    page, reference = after_upload.PAGE, after_upload.REFERENCE
    before = page.read_text(encoding="utf-8")

    assert after_upload.main([str(folder), "--check"]) == 1
    assert page.read_text(encoding="utf-8") == before
    assert after_upload.main([str(folder)]) == 0
    assert after_upload.main([str(folder), "--check"]) == 0

    text = page.read_text(encoding="utf-8")
    assert "| **all** | 9 | 1 | 1 | 1 | 12 |" in text
    assert "| 2 | 0 | 0 | 0 | 1 | 1 |" in text
    assert "cover 2 of the 38 classes" in text
    assert "1 requests were run more than once" not in text
    assert "0.5 %" in text  # between 0.200 and 0.201
    # Only the part between the comments changes.
    assert text.partition(after_upload.BEGIN)[0] == before.partition(after_upload.BEGIN)[0]
    assert text.partition(after_upload.END)[2] == before.partition(after_upload.END)[2]

    problem = Flexure3D(seed=1, dataset=load_folder(folder))
    _, index = problem.random_design()
    row = problem.dataset["train"][index]
    target = {m: getattr(problem.config, f"alpha_{m}") for m in MOTIONS}
    expected = alpha_error({m: row[f"alpha_{m}"] for m in MOTIONS}, target)
    assert json.loads(reference.read_text(encoding="utf-8")) == {"performance": [pytest.approx(expected)], "rtol": 1e-4}


def test_a_page_without_the_comments_is_refused() -> None:
    with pytest.raises(ValueError, match="no part between the two comments"):
        after_upload.new_page("# Flexure3D\n", "numbers")
