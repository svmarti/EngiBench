from collections.abc import Callable
import csv
import json
import math
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from tests.flexure3d.conftest import DATA
from tools.flexure3d.dataset import assemble_row as module
from tools.flexure3d.dataset import reevaluate
from tools.flexure3d.dataset.assemble_row import assemble_row
from tools.flexure3d.dataset.assemble_row import load_row
from tools.flexure3d.dataset.assemble_row import ROW_FIELDS
from tools.flexure3d.dataset.assemble_row import RowError
from tools.flexure3d.dataset.assemble_row import run_state
from tools.flexure3d.dataset.assemble_row import write_row
from tools.flexure3d.dataset.sample_spec import MOTIONS
from tools.flexure3d.dataset.sample_spec import SampleSpec

Change = Callable[[dict[str, Any]], object]


def stored_mask(rho: npt.NDArray[Any], cutoff: float) -> npt.NDArray[Any]:
    """What flexure_to's exporter keeps of the fixture's density at cutoff 0.5."""
    assert cutoff == 0.5  # noqa: PLR2004
    with np.load(DATA / "export_mask.npz") as data:
        return np.asarray(data["mask"])


def edit(path: Path, change: Change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def edit_summary(sample: Path, change: Change) -> None:
    edit(sample / "run" / "summary.json", change)


def edit_evaluation(sample: Path, change: Change) -> None:
    edit(sample / "run" / "evaluation.json", change)


# ---------------------------------------------------------------- a good row
def test_row_of_a_finished_run(sample: Path, spec: SampleSpec) -> None:
    row = assemble_row(sample, spec, stored_mask)
    s = row.scalars
    assert list(s) == list(ROW_FIELDS)
    evaluation = json.loads((sample / "run" / "evaluation.json").read_text(encoding="utf-8"))
    for m in MOTIONS:
        assert s[f"alpha_continuous_{m}"] == evaluation["fields"]["continuum"]["alpha"][m]
        assert s[f"alpha_discrete_{m}"] == evaluation["fields"]["export"]["alpha"][m]
    assert [m for m in MOTIONS if s[f"compliant_{m}"]] == ["tz"]
    assert s["cap_tz"] == 0.05  # noqa: PLR2004
    assert math.isnan(s["cap_tx"])
    assert s["cap_met_continuous_tx"] is None
    # tz ends 1.3 % above its cap, outside the tolerance of 0.1 %.
    assert s["cap_met_continuous_tz"] is False
    expected = {
        "sample_id": "A1",
        "n": 16,
        "cycles_requested": 80,
        "cycles_done": 80,
        "stop_reason": "n_cycles",
        "converged": False,
        "evaluation_complete": True,
        "history_check_ok": True,
        "gate_ok": True,
        "gate_failed_checks": [],
        "min_feature_mm": 5.0,
        "flexure_to_version": "1.5.2",
        "flexure_to_commit": "0d5d1b6",
        "engibench_commit": "0000000",
        "container_image": "firedrake-2026.4.2.sif",
        "firedrake_version": "2026.4.2",
        "ranks": 8,
        "node_cpu": "AMD EPYC 7742 64-Core Processor",
        "wall_run_s": 1650.0,
        "wall_evaluation_s": 31.0,
        "cpu_hours": 13512 / 3600,
        "cpu_hours_source": "sacct",
    }
    assert {name: s[name] for name in expected} == expected

    continuous, discrete = row.arrays["design_continuous"], row.arrays["design_discrete"]
    assert (continuous.dtype, discrete.dtype) == (np.float32, np.uint8)
    assert continuous.shape == discrete.shape == (16, 16, 16)
    assert continuous.mean() == pytest.approx(s["rho_mean_continuous"], abs=1e-6)
    assert discrete.mean() == pytest.approx(s["solid_fraction_discrete"], abs=1e-12)


def test_row_survives_the_disk(sample: Path, spec: SampleSpec, tmp_path: Path) -> None:
    row = assemble_row(sample, spec, stored_mask)
    out = tmp_path / "out"
    write_row(row, out)
    assert sorted(p.name for p in out.iterdir()) == ["row.json", "row.npz"]
    back = load_row(out)
    for name, array in row.arrays.items():
        assert back.arrays[name].dtype == array.dtype
        np.testing.assert_array_equal(back.arrays[name], array)
    assert json.dumps(back.scalars) == json.dumps(row.scalars)  # as text, because NaN != NaN
    assert json.loads((out / "row.json").read_text(encoding="utf-8"))["cap_tx"] is None


def test_the_exporter_of_flexure_to_gives_the_stored_mask(
    sample: Path, spec: SampleSpec, to_fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(to_fixtures))
    monkeypatch.setattr("sys.dont_write_bytecode", True)
    by_default = assemble_row(sample, spec).arrays["design_discrete"]
    np.testing.assert_array_equal(by_default, assemble_row(sample, spec, stored_mask).arrays["design_discrete"])


# ---------------------------------------------------------------- unusual runs that still give a row
def test_run_that_stopped_early(sample: Path, spec: SampleSpec) -> None:
    run = sample / "run"
    with (run / "history.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    with (run / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows[:31])  # the header and 30 cycles
    with np.load(run / "cycle_080.npz") as data:
        np.savez(run / "cycle_030.npz", rho_grid=data["rho_grid"], cycle=30)
    edit_summary(sample, lambda d: d.update(cycles_done=30, end_state={"cycle": 30, "stopped": "failure"}))
    edit_evaluation(sample, lambda d: d["meta"].update(cycle=30, snapshot="cycle_030.npz"))
    s = assemble_row(sample, spec, stored_mask).scalars
    assert (s["cycles_requested"], s["cycles_done"], s["stop_reason"], s["converged"]) == (80, 30, "failure", False)
    assert s["g_max"] == float(rows[30][rows[0].index("g_max")])


def test_motion_whose_solve_failed(sample: Path, spec: SampleSpec, tmp_path: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        d["fields"]["export"]["alpha"]["tz"] = None
        d["complete"] = False

    edit_evaluation(sample, change)
    write_row(assemble_row(sample, spec, stored_mask), tmp_path / "out")
    s = load_row(tmp_path / "out").scalars
    assert math.isnan(s["alpha_discrete_tz"])
    assert s["cap_met_discrete_tz"] is None
    assert math.isnan(s["alpha_max_rel_diff"])
    assert s["evaluation_complete"] is False


@pytest.mark.parametrize("accounting", [None, "sacct: error: no connection\n", "JobID|CPUTimeRAW\n1000_0|\n"])
def test_cpu_hours_without_accounting_come_from_the_steps(accounting: str | None, sample: Path, spec: SampleSpec) -> None:
    (sample / "sacct.txt").unlink()
    if accounting is not None:
        (sample / "sacct.txt").write_text(accounting, encoding="utf-8")
    s = assemble_row(sample, spec, stored_mask).scalars
    assert s["cpu_hours_source"] == "steps"
    assert s["cpu_hours"] == 8 * (1 + 1650 + 31) / 3600


def test_resumed_run_counts_every_job(sample: Path, spec: SampleSpec) -> None:
    with (sample / "steps.tsv").open("a", encoding="utf-8") as stream:
        stream.write("1001_0\t0\trun\tt\tt\t350\t0\tresumed from cycle_040.npz\n")
    with (sample / "sacct.txt").open("a", encoding="utf-8") as stream:
        stream.write("1001_0|COMPLETED|400|8|3200\n1001_0.batch|COMPLETED|400|8|3200\n")
    (sample / "node-1001_0-0.txt").write_text("SLURM_NTASKS=8\nModel name:   AMD EPYC 9654\n", encoding="utf-8")
    s = assemble_row(sample, spec, stored_mask).scalars
    assert s["wall_run_s"] == 2000.0  # noqa: PLR2004
    assert s["cpu_hours"] == (13512 + 3200) / 3600
    assert s["node_cpu"] == "AMD EPYC 7742 64-Core Processor + AMD EPYC 9654"


# ---------------------------------------------------------------- refusals
def other_density(sample: Path) -> None:
    path = sample / "run" / "cycle_080.npz"
    with np.load(path) as data:
        rho = data["rho_grid"]
    np.savez(path, rho_grid=0.99 * rho, cycle=80)


def other_ranks(sample: Path) -> None:
    (sample / "node-1000_0-0.txt").write_text("SLURM_NTASKS=4\nModel name: x\n", encoding="utf-8")


REFUSED: dict[str, tuple[Callable[[Path], object], str]] = {
    "other setting": (
        lambda p: edit_summary(p, lambda d: d["settings"].update({"mesh.filter_radius": 2.0})),
        "requested settings",
    ),
    "no settings": (lambda p: edit_summary(p, lambda d: d.pop("settings")), "no settings block"),
    "no cycle": (lambda p: edit_summary(p, lambda d: d.update(cycles_done=0)), "zero-cycles"),
    "missing cycle": (lambda p: edit_summary(p, lambda d: d.update(cycles_done=79)), "history.csv"),
    "missing key": (lambda p: edit_summary(p, lambda d: d.pop("reductions_used")), "reductions_used"),
    "older cycle": (lambda p: edit_evaluation(p, lambda d: d["meta"].update(cycle=79)), "last recorded cycle"),
    "other cutoff": (lambda p: edit_evaluation(p, lambda d: d["meta"].update(cutoff=0.4)), "cutoff"),
    "other geometry": (lambda p: edit_evaluation(p, lambda d: d["meta"].update(geometry="raw")), "geometry"),
    "no gate": (lambda p: edit_evaluation(p, lambda d: d.update(gate=None)), "gate"),
    "other mask": (
        lambda p: edit_evaluation(p, lambda d: d["fields"]["export"].update(solid_fraction=0.5)),
        "discrete solid fraction",
    ),
    "other density": (other_density, "mean density"),
    "other ranks": (other_ranks, "8 ranks"),
    "no steps": (lambda p: (p / "steps.tsv").unlink(), "steps.tsv"),
    "no evaluation": (lambda p: (p / "run" / "evaluation.json").unlink(), "evaluation.json"),
    "no snapshot": (lambda p: (p / "run" / "cycle_080.npz").unlink(), "cycle_080.npz"),
}


@pytest.mark.parametrize(("change", "message"), REFUSED.values(), ids=REFUSED.keys())
def test_inconsistent_files_give_no_row(
    change: Callable[[Path], object], message: str, sample: Path, spec: SampleSpec
) -> None:
    change(sample)
    with pytest.raises(RowError, match=message):
        assemble_row(sample, spec, stored_mask)


def test_another_request_gives_no_row(sample: Path) -> None:
    with pytest.raises(RowError, match="se_constraints"):
        assemble_row(sample, SampleSpec("A1", {"tz": 0.1}, n=16, ranks=8), stored_mask)


def test_wrong_field_types_are_not_written(sample: Path, spec: SampleSpec, tmp_path: Path) -> None:
    row = assemble_row(sample, spec, stored_mask)
    row.scalars["n"] = 16.0
    with pytest.raises(RowError, match="n must be int"):
        write_row(row, tmp_path / "out")
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- the commands of the job script
def test_run_states(sample: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = sample / "run"
    assert module.main(["run-state", str(run)]) == 0
    assert capsys.readouterr().out == "finished 80 n_cycles\n"
    assert run_state(tmp_path / "absent")[0] == "unfinished"
    (run / "to_final.npz").unlink()
    assert run_state(run)[0] == "unfinished"
    (run / "to_final.npz").touch()
    edit_summary(sample, lambda d: d.update(cycles_done=0, end_state={"cycle": None, "stopped": "failure"}))
    assert run_state(run) == ("zero-cycles", 0, "failure")
    (run / "summary.json").write_text('{"cycles_done": 8', encoding="utf-8")
    assert run_state(run)[0] == "unfinished"


def test_command_reports_a_refusal(sample: Path, spec: SampleSpec, capsys: pytest.CaptureFixture[str]) -> None:
    (sample / "spec.json").write_text(json.dumps({**spec.to_dict(), "caps": {"tz": 0.2}}), encoding="utf-8")
    assert module.main(["assemble", str(sample)]) == 2  # noqa: PLR2004
    assert "refused" in capsys.readouterr().err
    assert not (sample / "row.json").exists()


def test_reevaluation(sample: Path, spec: SampleSpec, capsys: pytest.CaptureFixture[str]) -> None:
    row = assemble_row(sample, spec, stored_mask)
    write_row(row, sample)
    folder = reevaluate.prepare(sample)
    assert sorted(p.name for p in folder.iterdir()) == ["design_discrete.npz", "run.yaml", "summary.json", "w0_grid.json"]
    with np.load(folder / "design_discrete.npz") as data:
        np.testing.assert_array_equal(data["rho_grid"], row.arrays["design_discrete"])

    # In place of flexure_to's report: the stored alphas, with tz 1 % larger and ry missing.
    shutil.copy(sample / "run" / "evaluation.json", folder)

    def change(d: dict[str, Any]) -> None:
        d["meta"].update(snapshot="design_discrete.npz", cycle=None)
        d["fields"]["continuum"]["alpha"] = {**d["fields"]["export"]["alpha"], "ry": None}
        d["fields"]["export"]["alpha"]["tz"] *= 1.01

    edit(folder / "evaluation.json", change)
    assert reevaluate.main(["compare", str(sample)]) == 0
    assert "same solid fraction True, same loads True" in capsys.readouterr().out
    result = json.loads((sample / "reeval.json").read_text(encoding="utf-8"))
    assert result["worst_rel_diff"] == {"as_exported": pytest.approx(0.01), "as_stored": None}
    assert result["alpha"]["tx"]["as_stored_rel_diff"] == 0.0
    assert result["alpha"]["ry"]["as_stored"] is None

    edit(folder / "evaluation.json", lambda d: d["meta"].update(snapshot="cycle_080.npz"))
    assert reevaluate.main(["compare", str(sample)]) == 2  # noqa: PLR2004
