import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from tools.flexure3d.dataset import sample_spec
from tools.flexure3d.dataset.sample_spec import Batch
from tools.flexure3d.dataset.sample_spec import load_batch
from tools.flexure3d.dataset.sample_spec import load_spec
from tools.flexure3d.dataset.sample_spec import SampleSpec
from tools.flexure3d.dataset.sample_spec import SpecError
from tools.flexure3d.dataset.sample_spec import write_sample

TOOLS = Path(sample_spec.__file__).parents[1]
BATCH_FILES = sorted((TOOLS / "specs").glob("*.json"))
COMMITTED = [pytest.param(path, id=path.stem) for path in BATCH_FILES]
OLD_LIMIT = {"solver.linear_max_it": 300}
"""flexure_to's default, with which everything up to block 1 ran."""


def clone_python(clone: Path, *args: str) -> "subprocess.CompletedProcess[str]":
    """Run Python in the clone without leaving compiled files in it."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, *args], cwd=clone, env=env, capture_output=True, encoding="utf-8", check=False)


def flat(sections: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {f"{section}.{name}": value for section, entries in sections.items() for name, value in entries.items()}


# ---------------------------------------------------------------- one sample
def test_caps_are_kept_in_the_order_of_the_motions() -> None:
    spec = SampleSpec("x", {"rz": 1, "ty": 0.2})
    assert list(spec.caps.items()) == [("ty", 0.2), ("rz", 1.0)]
    assert spec.compliant == ("ty", "rz")
    assert spec.run_settings()["optimise.se_constraints"] == [0.05, 0.2, 0.05, 0.05, 0.05, 1.0]


def test_one_load_increment_is_the_default_of_the_linear_regime_only() -> None:
    settings = SampleSpec("x", {"tz": 0.05}).run_settings()
    assert (settings["solver.ramp_dt0"], settings["solver.ramp_dt_max"]) == (1.0, 1.0)
    assert "solver.ramp_dt0" not in SampleSpec("x", {"tz": 0.05}, regime="finite").run_settings()


def test_the_request_id_ignores_the_name_and_nothing_else() -> None:
    x = SampleSpec("x", {"tz": 0.05})
    # The same request: another name, a block, a note, a default spelled out, and another solver limit.
    same = SampleSpec("y", {"tz": 0.05}, overrides={"solver.ramp_dt0": 1}, block=3, note="n")
    assert x.request_id == same.request_id == SampleSpec("z", {"tz": 0.05}, overrides=OLD_LIMIT).request_id
    others = [
        SampleSpec("x", {"tz": 0.06}),
        SampleSpec("x", {"tz": 0.05, "tx": 0.05}),
        SampleSpec("x", {"tz": 0.05}, n=16),
        SampleSpec("x", {"tz": 0.05}, regime="finite"),
        SampleSpec("x", {"tz": 0.05}, cycles=40),
        SampleSpec("x", {"tz": 0.05}, ranks=8),
        SampleSpec("x", {"tz": 0.05}, cutoff=0.4),
        SampleSpec("x", {"tz": 0.05}, initial_design="uniform"),
        SampleSpec("x", {"tz": 0.05}, initial_design="random", seed=1),
        SampleSpec("x", {"tz": 0.05}, initial_design="random", seed=2),
        SampleSpec("x", {"tz": 0.05}, overrides={"solver.ramp_dt0": 0.125}),
    ]
    assert len({spec.request_id for spec in [x, *others]}) == len(others) + 1


@pytest.mark.parametrize(("n", "elements"), [(16, 1.6), (32, 3.2), (40, 4.0)])
def test_filter_radius_keeps_its_physical_size(n: int, elements: float) -> None:
    assert SampleSpec("x", {"tz": 0.05}, n=n).run_settings()["mesh.filter_radius"] == elements


@pytest.mark.parametrize(
    "fields",
    [
        {"sample_id": "has.dot"},
        {"sample_id": "../x"},
        {"sample_id": "logs"},
        {"caps": {}},
        {"caps": {"tw": 0.1}},
        {"caps": dict.fromkeys(sample_spec.MOTIONS, 0.1)},
        {"caps": {"tz": 0}},
        {"caps": {"tz": 1.5}},
        {"caps": {"tz": float("nan")}},
        {"caps": {"tz": True}},
        {"n": 1},
        {"n": 32.0},
        {"cycles": 0},
        {"regime": "nonlinear"},
        {"initial_design": "sphere"},
        {"initial_design": "random"},
        {"seed": 3},
        {"cutoff": 1.0},
        {"block": 0},
        {"block": "1"},
        {"overrides": {"ramp_dt0": 1.0}},
        {"overrides": {"mesh.n": 16}},
        {"overrides": {"optimise.n_cycles": 5}},
    ],
    ids=str,
)
def test_bad_specs_are_refused(fields: dict[str, Any]) -> None:
    with pytest.raises(SpecError):
        SampleSpec(**{"sample_id": "x", "caps": {"tz": 0.05}, **fields})


def test_json_round_trip() -> None:
    spec = SampleSpec(
        "x",
        {"tx": 0.1},
        initial_design="random",
        seed=7,
        cutoff=0.45,
        overrides={"solver.ramp_dt0": 1.0},
        block=2,
        note="n",
    )
    data = json.loads(json.dumps(spec.to_dict()))
    assert SampleSpec.from_dict(data) == spec
    assert "regime" not in data  # defaults are left out
    with pytest.raises(SpecError, match="unknown field"):
        SampleSpec.from_dict({**data, "mesh_size": 4})
    with pytest.raises(SpecError, match="missing field"):
        SampleSpec.from_dict({"sample_id": "x"})


def test_the_summary_names_what_is_not_a_default() -> None:
    assert SampleSpec("x", {"tz": 0.05}).summary == "tz=0.05"
    spec = SampleSpec(
        "x", {"rz": 0.2, "tx": 0.1}, n=16, initial_design="random", seed=7, overrides={"solver.linear_max_it": 9}
    )
    assert spec.summary == "tx=0.1 rz=0.2, random start, seed 7, n=16, solver.linear_max_it=9"


@pytest.mark.parametrize("batch_file", COMMITTED)
def test_run_files_state_the_settings(batch_file: Path) -> None:
    yaml = pytest.importorskip("yaml")
    for spec in load_batch(batch_file).samples:
        assert flat(yaml.safe_load(spec.run_file())) == spec.run_settings()


def test_small_numbers_survive_yaml() -> None:
    yaml = pytest.importorskip("yaml")
    spec = SampleSpec("x", {"tz": 0.05}, overrides={"solver.linear_rtol": 1e-06, "solver.newton_rtol": 2.5e-07})
    solver = yaml.safe_load(spec.run_file())["solver"]
    assert (solver["linear_rtol"], solver["newton_rtol"]) == (1e-06, 2.5e-07)


def test_b1_asks_for_the_settings_of_the_timing_run() -> None:
    """`runs/t01/A4.yaml` is the resolved run file of the run that B1 repeats."""
    yaml = pytest.importorskip("yaml")
    reference = flat(yaml.safe_load((TOOLS / "runs" / "t01" / "A4.yaml").read_text(encoding="utf-8")))
    b1 = load_batch(TOOLS / "specs" / "t02_v2.json").samples[0]
    assert {key: reference[key] for key in b1.run_settings()} == {**b1.run_settings(), **OLD_LIMIT}


# ---------------------------------------------------------------- against flexure_to
@pytest.mark.parametrize("batch_file", COMMITTED)
def test_run_files_pass_the_check_of_flexure_to(batch_file: Path, to_fixtures: Path, tmp_path: Path) -> None:
    samples = load_batch(batch_file).samples
    for spec in samples:
        write_sample(spec, tmp_path / spec.sample_id)
    # One process for all files: it takes a second to start.
    code = (
        "import contextlib, io, sys; from flexure_to import cli\n"
        "for path in sys.argv[1:]:\n"
        "    with contextlib.redirect_stdout(io.StringIO()):\n"
        "        code = cli.main(['check', path])\n"
        "    print(code)"
    )
    files = [str(tmp_path / spec.sample_id / "input.yaml") for spec in samples]
    result = clone_python(to_fixtures, "-c", code, *files)
    assert result.stdout.split() == ["0"] * len(samples), result.stderr


def test_b1_resolves_to_the_timing_run(to_fixtures: Path, tmp_path: Path) -> None:
    b1 = load_batch(TOOLS / "specs" / "t02_v2.json").samples[0]
    write_sample(b1, tmp_path)
    code = (
        "import json, sys; from flexure_to import params; "
        "print(json.dumps([params.resolve(path)[1] for path in sys.argv[1:]], default=list, sort_keys=True))"
    )
    result = clone_python(to_fixtures, "-c", code, str(tmp_path / "input.yaml"), str(TOOLS / "runs" / "t01" / "A4.yaml"))
    assert result.returncode == 0, result.stderr
    ours, reference = json.loads(result.stdout)
    assert {**ours, **OLD_LIMIT} == reference


# ---------------------------------------------------------------- batches
X: dict[str, Any] = {"sample_id": "x", "caps": {"tz": 0.05}}
Y: dict[str, Any] = {"sample_id": "y", "caps": {"rx": 0.1}}


def batch_file(folder: Path, **changes: Any) -> Path:
    path = folder / "batch.json"
    path.write_text(json.dumps({"batch": "b", "samples": [X, Y], **changes}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"batch": "a/b"}, "batch must be"),
        ({"samples": []}, "no samples"),
        ({"samples": [X, X]}, "given twice"),
        ({"samples": [X, {**Y, "ranks": 8}]}, "same ranks"),
        ({"time_limit": "4h"}, "time_limit"),
        ({"mem_per_rank": "6 GB"}, "mem_per_rank"),
        ({"max_running": 0}, "max_running"),
        ({"log_linear_solves": 1}, "log_linear_solves"),
        ({"reevaluate": ["z"]}, "unknown sample"),
        ({"reevaluate": "x"}, "must be a list"),
        ({"transforms": "mirror_x"}, "must be a list"),
        ({"transforms": []}, "transforms"),
        ({"transforms": ["rotate"]}, "transforms"),
        ({"transforms": ["mirror_x", "mirror_x"]}, "transforms"),
        ({"reuse_runs": "b"}, "another batch"),
        ({"reuse_runs": "../t02"}, "another batch"),
        ({"partition": "normal"}, "unknown key"),
    ],
)
def test_bad_batches_are_refused(changes: dict[str, Any], message: str, tmp_path: Path) -> None:
    with pytest.raises(SpecError, match=message):
        load_batch(batch_file(tmp_path, **changes))


def test_time_limit_in_seconds() -> None:
    assert Batch("b", (SampleSpec(**X),), time_limit="01:02:03").time_limit_s == 3723  # noqa: PLR2004


def test_a_changed_request_under_the_same_id_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "x"
    spec = SampleSpec(**X)
    assert write_sample(spec, folder) == "new"
    assert load_spec(folder / "spec.json") == spec
    assert write_sample(SampleSpec(**X, note="another note"), folder) == "unchanged"
    with pytest.raises(SpecError, match="different request"):
        write_sample(SampleSpec("x", {"tz": 0.06}), folder)
    assert load_spec(folder / "spec.json") == spec


def working_bash() -> str | None:
    """The `bash` on the path, if it runs commands.

    On a Windows runner of GitHub, `bash` can be the launcher of WSL without a Linux system.
    """
    bash = shutil.which("bash")
    if bash is None:
        return None
    try:
        done = subprocess.run(
            [bash, "-c", "echo ok"], capture_output=True, text=True, errors="replace", timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return bash if done.stdout.strip() == "ok" else None


def test_commands_need_only_the_standard_library(tmp_path: Path) -> None:
    """The submit script runs a copy of this module with the bare Python of a login node."""
    bash = working_bash()
    if bash is None:
        pytest.skip("needs a bash that runs commands, as on the login nodes of Euler")
    stage = subprocess.run(
        [
            bash,
            "-c",
            'source "$1/euler/common.sh" && fx_stage_code "$2"',
            "-",
            TOOLS.as_posix(),
            (tmp_path / "code").as_posix(),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert stage.returncode == 0, stage.stderr

    def run(*args: str) -> "subprocess.CompletedProcess[str]":
        # -S leaves out the installed packages.
        command = [sys.executable, "-S", "-B", "-m", "dataset.sample_spec", *args]
        return subprocess.run(command, cwd=tmp_path / "code", capture_output=True, text=True, check=False)

    changes = {"reevaluate": ["y"], "transforms": ["mirror_z", "swap_xy"], "reuse_runs": "t", "max_running": 2}
    batch, root = str(batch_file(tmp_path, **changes)), tmp_path / "root"
    assert dict(line.split("\t") for line in run("info", batch).stdout.splitlines()) == {
        "batch": "b",
        "ranks": "16",
        "time_limit": "04:00:00",
        "time_limit_s": "14400",
        "mem_per_rank": "3G",
        "max_running": "2",
        "log_linear_solves": "0",
        "reevaluate": "y",
        "transforms": "mirror_z swap_xy",
        "reuse_runs": "t",
    }
    assert run("list", batch).stdout.splitlines() == ["x\t0.5\ttz=0.05", "y\t0.5\trx=0.1"]
    assert run("verify", batch, str(root)).returncode == 0
    assert run("write", batch, str(root), "y").stdout.splitlines() == ["y\tnew"]
    assert [p.name for p in root.iterdir()] == ["y"]
    changed = run("verify", str(batch_file(tmp_path, samples=[{**Y, "caps": {"rx": 0.2}}])), str(root))
    assert changed.returncode == 2  # noqa: PLR2004
    assert "different request" in changed.stderr
