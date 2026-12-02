from collections.abc import Callable
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import TRANSFORMS
from engibench.problems.flexure3d.model.symmetry import transform_design
from tests.flexure3d.conftest import DATA
from tools.flexure3d.dataset import assemble_row as module
from tools.flexure3d.dataset import reevaluate
from tools.flexure3d.dataset.assemble_row import assemble_row
from tools.flexure3d.dataset.assemble_row import load_row
from tools.flexure3d.dataset.assemble_row import ROW_FIELDS
from tools.flexure3d.dataset.assemble_row import RowError
from tools.flexure3d.dataset.assemble_row import run_state
from tools.flexure3d.dataset.assemble_row import write_row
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


def solve(folder: Path, alpha: dict[str, float | None]) -> None:
    """What flexure_to writes when it solves the design in a folder of `reevaluate.py`."""
    with np.load(folder / "design_discrete.npz") as data:
        n, solid = data["rho_grid"].shape[0], float(data["rho_grid"].mean())
    with (folder / "history.csv").open(encoding="utf-8", newline="") as stream:
        (line,) = csv.DictReader(stream)
    entry = {
        "alpha": alpha,
        "K": {m: None if a is None else 1000.0 * a for m, a in alpha.items()},
        "loads": {m: float(line[f"load_{m}"]) for m in MOTIONS},
        "solid_fraction": solid,
    }
    report = {
        "meta": {"snapshot": "design_discrete.npz", "cycle": None, "key": "rho_grid", "cutoff": 0.5, "n": n},
        "fields": {"continuum": entry, "export": entry},
        "complete": None not in alpha.values(),
    }
    (folder / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")


PLAIN = {"tx": 0.40, "ty": 0.39, "tz": 0.08, "rx": 0.16, "ry": 0.17, "rz": 0.60}


@pytest.fixture
def plain(sample: Path) -> Path:
    """The folder with an invented plain solve of the fixture's discrete design."""
    folder = sample / "plain"
    reevaluate.write_solve_folder(folder, sample / "run", stored_mask(np.empty(0), 0.5))
    solve(folder, dict(PLAIN))
    return folder


# ---------------------------------------------------------------- a good row
@pytest.mark.usefixtures("plain")
def test_row_of_a_finished_run(sample: Path, spec: SampleSpec) -> None:
    row = assemble_row(sample, spec, stored_mask)
    s = row.scalars
    assert list(s) == list(ROW_FIELDS)
    evaluation = json.loads((sample / "run" / "evaluation.json").read_text(encoding="utf-8"))
    for m in MOTIONS:
        for response, entry in (("continuous", "continuum"), ("export", "export")):
            for quantity in ("alpha", "K"):
                assert s[f"{quantity}_{response}_{m}"] == evaluation["fields"][entry][quantity][m]
        assert (s[f"alpha_discrete_{m}"], s[f"K_discrete_{m}"]) == (PLAIN[m], 1000.0 * PLAIN[m])
    assert [s[f"density_floor_{r}"] for r in ("continuous", "discrete", "export")] == [0.0, 0.0, 0.001]
    assert s["discrete_solve_complete"] is True
    # The largest relative difference is the one of tz: 0.08 against 0.0506.
    assert s["alpha_max_rel_diff"] == pytest.approx(PLAIN["tz"] / s["alpha_continuous_tz"] - 1)
    assert [m for m in MOTIONS if s[f"compliant_{m}"]] == ["tz"]
    assert s["cap_tz"] == 0.05  # noqa: PLR2004
    assert math.isnan(s["cap_tx"])
    assert math.isnan(s["cap_excess_continuous_tx"])
    assert s["cap_met_continuous_tx"] is None
    # The continuous tz ends 1.3 % above its cap, inside the tolerance of 5 %.
    assert s["cap_excess_continuous_tz"] == pytest.approx(0.0126, abs=1e-4)
    assert s["cap_excess_discrete_tz"] == pytest.approx(0.6)
    assert [s[f"cap_met_{r}_tz"] for r in ("continuous", "discrete", "export")] == [True, False, False]
    assert (s["request_id"], s["compliant_class"], s["block"]) == (spec.request_id, "tz", None)
    assert json.loads(s["resolved_settings"])["solver.ramp_dt0"] == 0.125  # noqa: PLR2004
    assert json.loads(s["resolved_settings"])["optimise.move_limit"] == 0.2  # noqa: PLR2004
    assert all(-1 <= s[f"symmetry_{name}"] < 1 for name in TRANSFORMS)
    assert math.isnan(s["wall_discrete_solve_s"])  # the fixture's job had no such step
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
    assert math.isnan(s["alpha_export_tz"])
    assert s["cap_met_export_tz"] is None
    assert s["evaluation_complete"] is False


def without_report(plain: Path) -> None:
    (plain / "evaluation.json").unlink()


def with_a_failed_motion(plain: Path) -> None:
    solve(plain, {**PLAIN, "ry": None})


@pytest.mark.parametrize("change", [None, without_report, with_a_failed_motion])
def test_without_a_complete_plain_solve_the_row_has_no_discrete_response(
    change: Callable[[Path], None] | None, sample: Path, spec: SampleSpec, request: pytest.FixtureRequest
) -> None:
    if change is not None:
        change(request.getfixturevalue("plain"))
    write_row(assemble_row(sample, spec, stored_mask), sample)
    s = load_row(sample).scalars
    assert s["discrete_solve_complete"] is False
    assert s["evaluation_complete"] is True
    for m in MOTIONS:
        assert math.isnan(s[f"alpha_discrete_{m}"])
        assert math.isnan(s[f"K_discrete_{m}"])
        assert math.isfinite(s[f"alpha_export_{m}"])
    assert s["cap_met_discrete_tz"] is None
    assert math.isnan(s["cap_excess_discrete_tz"])
    assert math.isnan(s["alpha_max_rel_diff"])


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


def other_plain_design(sample: Path) -> None:
    path = sample / "plain" / "design_discrete.npz"
    with np.load(path) as data:
        design = data["rho_grid"]
    np.savez(path, rho_grid=1.0 - design)


def edit_plain(sample: Path, change: Change) -> None:
    edit(sample / "plain" / "evaluation.json", change)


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
    "other plain design": (other_plain_design, "not the stored discrete design"),
    "other plain snapshot": (lambda p: edit_plain(p, lambda d: d["meta"].update(snapshot="cycle_080.npz")), "snapshot"),
    "other plain loads": (
        lambda p: edit_plain(p, lambda d: d["fields"]["continuum"]["loads"].update(tz=1.5)),
        "loads",
    ),
    "no steps": (lambda p: (p / "steps.tsv").unlink(), "steps.tsv"),
    "no evaluation": (lambda p: (p / "run" / "evaluation.json").unlink(), "evaluation.json"),
    "no snapshot": (lambda p: (p / "run" / "cycle_080.npz").unlink(), "cycle_080.npz"),
}


@pytest.mark.usefixtures("plain")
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


def test_folder_for_a_solve(plain: Path) -> None:
    names = ["design_discrete.npz", "evaluation.json", "history.csv", "run.yaml", "summary.json", "w0_grid.json"]
    assert sorted(p.name for p in plain.iterdir()) == names
    lines = (plain / "history.csv").read_text(encoding="utf-8").splitlines()
    assert lines == ["cycle,load_tx,load_ty,load_tz,load_rx,load_ry,load_rz", "1,2.0,2.0,2.0,0.1,0.1,0.1"]


def test_flexure_to_takes_the_loads_from_the_folder(
    plain: Path, to_fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loads of a run whose loads were reduced, not the ones of its settings."""
    monkeypatch.syspath_prepend(str(to_fixtures))
    monkeypatch.setattr("sys.dont_write_bytecode", True)
    evaluate = pytest.importorskip("flexure_to.evaluate")
    edit(plain.parent / "run" / "evaluation.json", lambda d: d["fields"]["export"]["loads"].update(tz=1.5))
    reevaluate.write_solve_folder(plain, plain.parent / "run", stored_mask(np.empty(0), 0.5))
    line = evaluate._read_history_row(str(plain), None)  # noqa: SLF001
    loads = evaluate._loads_from_row(line, dict.fromkeys(MOTIONS, 9.0))  # noqa: SLF001
    assert loads == {"tx": 2.0, "ty": 2.0, "tz": 1.5, "rx": 0.1, "ry": 0.1, "rz": 0.1}
    assert evaluate._w0_from_history(line) is None  # noqa: SLF001
    # Without alphas there is no comparison with the run's history, which is of another design.
    assert evaluate._history_cross_check(line, {"alpha": PLAIN, "K": PLAIN}) is None  # noqa: SLF001


def test_plain_command_writes_the_discrete_design(
    sample: Path, spec: SampleSpec, to_fixtures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(to_fixtures))
    monkeypatch.setattr("sys.dont_write_bytecode", True)
    (sample / "spec.json").write_text(json.dumps(spec.to_dict()), encoding="utf-8")
    assert reevaluate.main(["plain", str(sample)]) == 0
    with np.load(sample / "plain" / "design_discrete.npz") as data:
        np.testing.assert_array_equal(data["rho_grid"], stored_mask(np.empty(0), 0.5))


@pytest.mark.usefixtures("plain")
def test_images_of_a_design(sample: Path, spec: SampleSpec, capsys: pytest.CaptureFixture[str]) -> None:
    row = assemble_row(sample, spec, stored_mask)
    write_row(row, sample)
    design = row.arrays["design_discrete"]
    for transform in ("mirror_z", "swap_xy"):
        assert reevaluate.main(["image", str(sample), transform]) == 0
        with np.load(sample / "reeval" / transform / "design_discrete.npz") as data:
            np.testing.assert_array_equal(data["rho_grid"], transform_design(design, transform))
    # As if the mirror image were 1 % stiffer in tz, and ry of the swapped one had failed.
    solve(sample / "reeval" / "mirror_z", {**PLAIN, "tz": 1.01 * PLAIN["tz"]})
    swapped = {**PLAIN, "tx": PLAIN["ty"], "ty": PLAIN["tx"], "rx": PLAIN["ry"], "ry": None}
    solve(sample / "reeval" / "swap_xy", swapped)

    assert reevaluate.main(["compare", str(sample), "mirror_z", "swap_xy"]) == 0
    printed = capsys.readouterr().out
    assert "A1 mirror_z: largest relative difference 1.0e-02, same loads True" in printed
    images = json.loads((sample / "reeval.json").read_text(encoding="utf-8"))["images"]
    assert images["mirror_z"]["discrete"]["worst_rel_diff"] == pytest.approx(0.01)
    assert images["mirror_z"]["discrete"]["tx"] == {"predicted": PLAIN["tx"], "solved": PLAIN["tx"], "rel_diff": 0.0}
    assert images["swap_xy"]["discrete"]["tx"] == {"predicted": PLAIN["ty"], "solved": PLAIN["ty"], "rel_diff": 0.0}
    assert images["swap_xy"]["discrete"]["ry"] == {"predicted": PLAIN["rx"], "solved": None, "rel_diff": None}
    assert images["swap_xy"]["discrete"]["worst_rel_diff"] is None
    assert images["swap_xy"]["complete"] is False
    assert images["swap_xy"]["export"]["tx"]["predicted"] == row.scalars["alpha_export_ty"]

    # A report of another design is not compared.
    with (sample / "reeval" / "mirror_z" / "design_discrete.npz").open("wb") as stream:
        np.savez(stream, rho_grid=design)
    assert reevaluate.main(["compare", str(sample), "mirror_z"]) == 2  # noqa: PLR2004
