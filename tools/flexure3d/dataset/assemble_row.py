"""Assemble one dataset row from a finished and evaluated flexure_to run.

Input is a sample folder as `flexure_job.sh` leaves it:

    spec.json                the request (sample_spec.SampleSpec)
    run/                     flexure_to's run folder: summary.json, history.csv,
                             the cycle_NNN.npz snapshots and evaluation.json
    plain/                   the solve of the discrete design as a plain 0/1 field
                             (reevaluate.py): the design and evaluation.json
    steps.tsv                one line per job step: seconds and exit code
    node-*.txt               node and CPU type, one file per start of the job
    container-*.txt          versions inside the container, likewise
    submit*.txt              what was submitted: commits and image
    sacct.txt                the scheduler's accounting (optional)

Output is `row.npz` with the two designs and `row.json` with everything else;
`ROW_FIELDS` lists the fields. `load_row` reads both back.

A row holds three responses (`RESPONSES`), each with the six alphas and the six
stiffnesses:

    continuous   the continuous density
    discrete     the discrete design as a plain 0/1 field. This is the dataset's
                 discrete response. It comes from plain/, and without a complete
                 solve there the row is still written, with empty columns and
                 `discrete_solve_complete` false
    export       flexure_to's own value for the discrete design, in which the empty
                 cells have the density `density_floor_export`

A row is refused (`RowError`) when the files contradict each other: when the
run did not use the requested settings or ranks, when the evaluated density is
not the one of the run's last recorded cycle, or when the stored designs are
not the ones the evaluation solved. A run that stopped early is accepted if it
recorded at least one cycle and was evaluated; `cycles_done` and `stop_reason`
say so.

Needs numpy, and `flexure_to` with scipy for the discrete design; no Firedrake.

    python3 -m dataset.assemble_row run-state RUN_FOLDER
    python3 -m dataset.assemble_row assemble SAMPLE_FOLDER
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, TYPE_CHECKING

import numpy as np

from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import TRANSFORMS
from engibench.problems.flexure3d.model.symmetry import self_correlation

from .sample_spec import as_floats
from .sample_spec import class_name
from .sample_spec import load_spec
from .sample_spec import SampleSpec
from .sample_spec import SpecError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import numpy.typing as npt

NEAR_CUTOFF = 0.1
"""Cells whose density lies within this distance of the cutoff count as near it."""

CAP_RTOL = 0.05
"""A cap counts as met up to this relative excess.

The optimiser oscillates around the cap until the last cycle, by up to 4.5 % in
the runs seen so far. `cap_excess_*` holds the excess itself.
"""

PLAIN_DIR = "plain"
"""Folder in a sample folder with the solve of the discrete design as a plain field."""
DESIGN_FILE = "design_discrete.npz"
"""The design that such a solve reads; the array is called rho_grid, as in a snapshot."""

RESPONSES = ("continuous", "discrete", "export")

_CONSISTENCY_TOL = 1e-9

ROW_ARRAYS = ("design_continuous", "design_discrete")
"""The two designs, both of shape `(n, n, n)` with axis 0 = z, 1 = y, 2 = x.

That is the order of flexure_to's `rho_grid`. `design_discrete` holds only 0 and 1:
the cells that flexure_to's exporter keeps of the continuous design.
"""

ROW_FIELDS: dict[str, str] = {
    # Request
    "sample_id": "str",
    "request_id": "str",
    "compliant_class": "str",
    "block": "int?",
    **{f"compliant_{m}": "bool" for m in MOTIONS},
    **{f"cap_{m}": "float" for m in MOTIONS},
    "n": "int",
    "regime": "str",
    "cycles_requested": "int",
    "initial_design": "str",
    "seed": "int?",
    "cutoff": "float",
    "solver_overrides": "str",
    "resolved_settings": "str",
    # Responses
    **{f"{quantity}_{r}_{m}": "float" for r in RESPONSES for quantity in ("alpha", "K") for m in MOTIONS},
    **{f"density_floor_{r}": "float" for r in RESPONSES},
    # Quality
    "cycles_done": "int",
    "stop_reason": "str",
    "converged": "bool",
    "g_max": "float",
    **{f"cap_met_{r}_{m}": "bool?" for r in RESPONSES for m in MOTIONS},
    **{f"cap_excess_{r}_{m}": "float" for r in RESPONSES for m in MOTIONS},
    "load_reductions": "int",
    "rescue_attempts": "int",
    "grey_fraction": "float",
    "near_cutoff_fraction": "float",
    "alpha_max_rel_diff": "float",
    "history_check_ok": "bool?",
    "evaluation_complete": "bool",
    "discrete_solve_complete": "bool",
    "gate_ok": "bool",
    "gate_failed_checks": "list",
    "gate_warnings": "list",
    "min_feature_mm": "float",
    "rho_mean_continuous": "float",
    "solid_fraction_continuous": "float",
    "solid_fraction_discrete": "float",
    **{f"symmetry_{name}": "float" for name in TRANSFORMS},
    # Provenance
    "flexure_to_version": "str",
    "flexure_to_commit": "str",
    "engibench_commit": "str",
    "container_image": "str",
    "firedrake_version": "str",
    "ranks": "int",
    "node_cpu": "str",
    "wall_run_s": "float",
    "wall_evaluation_s": "float",
    "wall_discrete_solve_s": "float",
    "cpu_hours": "float",
    "cpu_hours_source": "str",
    "timestamp_utc": "str",
}
"""The scalar fields of a row and their types.

A trailing `?` marks a field that may be missing (None): `block` outside of the
production blocks, `seed` without a random start, `cap_met_*` of a motion that is not compliant or has no alpha, and
`history_check_ok` when the evaluation has no such check. A missing float is NaN
(null in `row.json`): `cap_*` of a motion that is not compliant, and the alphas
and stiffnesses of motions whose solve failed.

Fields whose meaning is not obvious from the name:
  - `request_id`: hash of the request without the sample's name
    (`SampleSpec.request_id`). Rows that share it are repeats of one request;
  - `compliant_class`: the set of compliant motions, where sets that differ only
    by exchanging x and y have the same name (`sample_spec.class_name`);
  - `block`: the production block of the sample (`sampler.py`);
  - `resolved_settings`: every flexure_to setting the run used, as JSON;
  - `alpha_*`: strain energy of the design over that of the solid cube;
  - `K_*`: stiffness, 2 W / load^2, in N/mm for tx, ty, tz and N mm/rad for rx,
    ry, rz;
  - `density_floor_*`: the density that the empty cells were raised to in the
    solve of this response;
  - `cap_excess_*`: alpha / cap - 1 of a compliant motion;
  - `g_max`: largest excess of a capped alpha over its cap in the last cycle,
    as flexure_to recorded it; negative when every cap is met;
  - `grey_fraction`: cells with 0.2 < density < 0.8;
  - `alpha_max_rel_diff`: largest |discrete - continuous| / continuous over the
    six motions, NaN if a motion has no alpha;
  - `history_check_ok`: the evaluation reproduced the alphas of the last cycle;
  - `evaluation_complete`: the continuous and the export response have all six
    motions; `discrete_solve_complete`: the discrete response has them;
  - `symmetry_*`: correlation of the continuous design with its image
    (`symmetry.py`), 1 for a symmetric design;
  - `solid_fraction_continuous`: cells at or above the cutoff, before the
    exporter's repair; `solid_fraction_discrete`: cells the exporter kept;
  - `cpu_hours`: allocated cores times elapsed time of every job that worked on
    the sample. `cpu_hours_source` is "sacct", or "steps" where the accounting
    was not available and the logged job steps were summed instead.
"""


class RowError(ValueError):
    """The files of a sample do not add up to one consistent row."""


@dataclass(frozen=True)
class Row:
    """One dataset row: the two designs and the scalar fields of `ROW_FIELDS`."""

    arrays: dict[str, npt.NDArray[Any]]
    scalars: dict[str, Any]


# ---------------------------------------------------------------- reading
def read_json(path: Path) -> dict[str, Any]:
    """A file with one JSON object; anything else is a `RowError`."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RowError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise RowError(f"{path.name} does not hold a JSON object")
    return data


def _read_history(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    except OSError as exc:
        raise RowError(f"cannot read {path.name}: {exc}") from exc


def _float(value: Any) -> float:
    """A number, or NaN for anything that is missing or not a number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _joined(values: Iterable[str]) -> str:
    """The distinct values in order of appearance, "unknown" if there are none."""
    return " + ".join(dict.fromkeys(v for v in values if v)) or "unknown"


def _find(pattern: str, texts: Iterable[str]) -> str:
    matches = [m.group(1).strip() for text in texts for m in [re.search(pattern, text, flags=re.MULTILINE)] if m]
    return _joined(matches)


def _texts(folder: Path, pattern: str) -> list[str]:
    return [path.read_text(encoding="utf-8", errors="replace") for path in sorted(folder.glob(pattern))]


def run_state(run_dir: Path) -> tuple[str, int, str]:
    """`(state, cycles, stop reason)` of a run folder, judged by its files.

    flexure_to exits with status 0 even when its first cycle fails, so the exit
    code says nothing. The states are "finished" (a summary with at least one
    recorded cycle), "zero-cycles" (a summary without any) and "unfinished" (the
    final files are missing: the run is still going, was killed, or never started).
    """
    try:
        summary = read_json(run_dir / "summary.json")
        cycles = int(summary["cycles_done"])
        stopped = str((summary.get("end_state") or {}).get("stopped"))
    except (RowError, KeyError, TypeError, ValueError):
        return "unfinished", 0, "none"
    if cycles < 1:
        return "zero-cycles", cycles, stopped
    if not (run_dir / "to_final.npz").is_file():
        return "unfinished", cycles, stopped
    return "finished", cycles, stopped


# ---------------------------------------------------------------- checks
def _check_request(spec: SampleSpec, summary: dict[str, Any]) -> None:
    """The run must have used every setting the spec asks for."""
    settings = summary.get("settings")
    if not isinstance(settings, dict):
        raise RowError("summary.json has no settings block, so the request cannot be checked")
    wrong = [
        f"{key}: requested {value!r}, ran {settings.get(key)!r}"
        for key, value in spec.run_settings().items()
        if as_floats(settings.get(key)) != as_floats(value)
    ]
    if wrong:
        raise RowError("the run did not use the requested settings: " + "; ".join(wrong))


def _evaluated_density(run_dir: Path, summary: dict[str, Any], evaluation: dict[str, Any], spec: SampleSpec) -> Any:
    """The density the evaluation solved, checked to be the run's last recorded cycle."""
    meta = evaluation.get("meta") or {}
    cycle = meta.get("cycle")
    last = (summary.get("end_state") or {}).get("cycle")
    if cycle is None or cycle != last:
        raise RowError(f"the evaluation solved cycle {cycle}, but the run's last recorded cycle is {last}")
    expected = {"key": "rho_grid", "geometry": "export", "cutoff": spec.cutoff, "n": spec.n}
    wrong = [
        f"{name}: expected {value!r}, found {meta.get(name)!r}"
        for name, value in expected.items()
        if meta.get(name) != value
    ]
    if wrong:
        raise RowError("the evaluation is not the one the row needs: " + "; ".join(wrong))
    snapshot = run_dir / f"cycle_{cycle:03d}.npz"
    if meta.get("snapshot") != snapshot.name:
        raise RowError(f"the evaluation read {meta.get('snapshot')!r}, not the snapshot of its cycle ({snapshot.name})")
    try:
        with np.load(snapshot, allow_pickle=False) as data:
            rho, stored = np.asarray(data["rho_grid"], dtype=np.float64), int(data["cycle"])
    except (OSError, ValueError, KeyError) as exc:
        raise RowError(f"cannot read {snapshot.name}: {exc}") from exc
    if stored != cycle:
        raise RowError(f"{snapshot.name} holds cycle {stored}")
    if rho.shape != (spec.n,) * 3 or not np.isfinite(rho).all():
        raise RowError(f"rho_grid in {snapshot.name} has shape {rho.shape} or non-finite values")
    return rho


def _flexure_to_export_mask(rho: npt.NDArray[Any], cutoff: float) -> npt.NDArray[Any]:
    """The cells flexure_to's exporter keeps, in the layout of the saved density."""
    return importlib.import_module("flexure_to.evaluate").export_mask(rho, cutoff)


def evaluated_designs(
    run_dir: Path,
    spec: SampleSpec,
    export_mask: Callable[[npt.NDArray[Any], float], npt.NDArray[Any]] = _flexure_to_export_mask,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """The continuous design that the evaluation solved, and the discrete one made from it."""
    rho = _evaluated_density(run_dir, read_json(run_dir / "summary.json"), read_json(run_dir / "evaluation.json"), spec)
    solid = np.asarray(export_mask(rho, spec.cutoff))
    if solid.shape != rho.shape or not np.isin(solid, (0, 1)).all():
        raise RowError(f"the discrete design has shape {solid.shape} or values other than 0 and 1")
    return rho, solid


def _close(name: str, stored: float, evaluated: Any) -> None:
    if not abs(stored - _float(evaluated)) <= _CONSISTENCY_TOL:
        raise RowError(f"{name} of the stored design is {stored!r}, but the evaluation solved one with {evaluated!r}")


# ---------------------------------------------------------------- field groups
def _request_fields(spec: SampleSpec) -> dict[str, Any]:
    return {
        "sample_id": spec.sample_id,
        "request_id": spec.request_id,
        "compliant_class": class_name(spec.caps),
        "block": spec.block,
        **{f"compliant_{m}": m in spec.caps for m in MOTIONS},
        **{f"cap_{m}": spec.caps.get(m, math.nan) for m in MOTIONS},
        "n": spec.n,
        "regime": spec.regime,
        "cycles_requested": spec.cycles,
        "initial_design": spec.initial_design,
        "seed": spec.seed,
        "cutoff": spec.cutoff,
        "solver_overrides": json.dumps(spec.overrides, sort_keys=True),
    }


def _cap_met(alpha: float, cap: float | None) -> bool | None:
    if cap is None or math.isnan(alpha):
        return None
    return alpha <= cap * (1.0 + CAP_RTOL)


def plain_entry(folder: Path, design: npt.NDArray[Any], cutoff: float, loads: Any) -> dict[str, Any] | None:
    """The response of a discrete design solved as a plain 0/1 field, None without a report.

    flexure_to calls it the "continuum" entry: the field as it is, without the
    density floor of its "export" entry. `folder` was written by `reevaluate.py`.
    The report must belong to `design` and to the same loads.
    """
    if not (folder / "evaluation.json").is_file():
        return None
    report = read_json(folder / "evaluation.json")
    meta = report.get("meta") or {}
    expected = {"snapshot": DESIGN_FILE, "key": "rho_grid", "cutoff": cutoff, "n": design.shape[0]}
    wrong = [f"{name}: expected {v!r}, found {meta.get(name)!r}" for name, v in expected.items() if meta.get(name) != v]
    if wrong:
        raise RowError(f"{folder.name}/evaluation.json is not the solve of the stored design: " + "; ".join(wrong))
    try:
        with np.load(folder / DESIGN_FILE, allow_pickle=False) as data:
            solved = np.asarray(data["rho_grid"])
    except (OSError, ValueError, KeyError) as exc:
        raise RowError(f"cannot read {folder.name}/{DESIGN_FILE}: {exc}") from exc
    entry = (report.get("fields") or {}).get("continuum")
    if not isinstance(entry, dict) or not isinstance(entry.get("alpha"), dict):
        raise RowError(f"{folder.name}/evaluation.json has no alphas")
    if not np.array_equal(solved, design):
        raise RowError(f"{folder.name}/{DESIGN_FILE} is not the stored discrete design")
    if entry.get("loads") != loads:
        raise RowError(f"{folder.name}/evaluation.json used the loads {entry.get('loads')}, the evaluation {loads}")
    return entry


def is_complete(entry: dict[str, Any] | None) -> bool:
    """Whether a solve gave all six alphas."""
    return entry is not None and all(math.isfinite(_float(entry["alpha"].get(m))) for m in MOTIONS)


def _response_fields(spec: SampleSpec, evaluation: dict[str, Any], plain: dict[str, Any] | None) -> dict[str, Any]:
    fields = evaluation.get("fields") or {}
    entries = {"continuous": fields.get("continuum"), "discrete": plain, "export": fields.get("export")}
    for response in ("continuous", "export"):
        if not isinstance((entries[response] or {}).get("alpha"), dict):
            raise RowError(f"evaluation.json has no alphas for the {response} design")
    complete = is_complete(plain)
    if not complete:  # all six or none, so that a part of them is not taken for the response
        entries["discrete"] = None

    out: dict[str, Any] = {"discrete_solve_complete": complete}
    alphas = {}
    for response in RESPONSES:
        entry = entries[response] or {}
        alpha, stiffness = entry.get("alpha") or {}, entry.get("K") or {}
        alphas[response] = {m: _float(alpha.get(m)) for m in MOTIONS}
        for m, value in alphas[response].items():
            out[f"alpha_{response}_{m}"] = value
            out[f"K_{response}_{m}"] = _float(stiffness.get(m))
            out[f"cap_met_{response}_{m}"] = _cap_met(value, spec.caps.get(m))
            out[f"cap_excess_{response}_{m}"] = value / spec.caps[m] - 1.0 if m in spec.caps else math.nan
        out[f"density_floor_{response}"] = 0.0
    out["density_floor_export"] = _float((evaluation.get("meta") or {}).get("rho_floor"))
    differences = [abs(alphas["discrete"][m] - alphas["continuous"][m]) / alphas["continuous"][m] for m in MOTIONS]
    out["alpha_max_rel_diff"] = math.nan if any(math.isnan(d) for d in differences) else max(differences)
    return out


def _quality_fields(
    summary: dict[str, Any], history: list[dict[str, str]], evaluation: dict[str, Any], rho: npt.NDArray[Any], cutoff: float
) -> dict[str, Any]:
    end_state = summary["end_state"]
    cycles = [_float(row.get("cycle")) for row in history]
    if cycles != list(range(1, end_state["cycle"] + 1)) or len(cycles) != summary["cycles_done"]:
        raise RowError(
            f"history.csv has {len(cycles)} rows, not one for every cycle up to the last one ({end_state['cycle']}); "
            f"summary.json says {summary['cycles_done']}"
        )
    last = history[-1]
    gate = evaluation.get("gate")
    if not isinstance(gate, dict):
        raise RowError("evaluation.json has no printability gate (evaluate with --geometry export)")
    fields = evaluation["fields"]
    return {
        "cycles_done": int(summary["cycles_done"]),
        "stop_reason": str(end_state["stopped"]),
        "converged": end_state["stopped"] == "converged",
        "g_max": _float(last.get("g_max")),
        "load_reductions": int(summary["reductions_used"]),
        "rescue_attempts": sum(int(_float(row["rescue_attempts"])) for row in history),
        "grey_fraction": _float(last.get("grey_fraction")),
        "near_cutoff_fraction": float(np.mean(np.abs(rho - cutoff) <= NEAR_CUTOFF)),
        "history_check_ok": (evaluation.get("continuum_vs_history") or {}).get("ok"),
        "evaluation_complete": bool(evaluation["complete"]),
        "gate_ok": bool(gate["ok"]),
        "gate_failed_checks": [name for name, check in gate["checks"].items() if not check["ok"]],
        "gate_warnings": [str(text) for text in gate["warnings"]],
        "min_feature_mm": _float(gate["numbers"].get("min_feature_mm")),
        **{f"symmetry_{name}": self_correlation(rho, name) for name in TRANSFORMS},
        "rho_mean_continuous": float(rho.mean()),
        "solid_fraction_continuous": _float(fields["continuum"]["solid_fraction"]),
        "solid_fraction_discrete": _float(fields["export"]["solid_fraction"]),
    }


def _step_seconds(sample_dir: Path) -> dict[str, float]:
    """Seconds per step of the job, summed over every start of the job."""
    path = sample_dir / "steps.tsv"
    if not path.is_file():
        raise RowError("steps.tsv is missing")
    seconds: dict[str, float] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for line in csv.DictReader(stream, delimiter="\t"):
            step = line.get("step") or "?"
            seconds[step] = seconds.get(step, 0.0) + _float(line.get("seconds"))
    return seconds


def _sacct_cpu_seconds(path: Path) -> float | None:
    """Allocated core-seconds of the jobs in a `sacct -P` table, None if unreadable.

    Only the allocation lines count; the step lines (`.batch`, `.extern`) repeat
    the same cores.
    """
    if not path.is_file():
        return None
    total = 0.0
    with path.open(encoding="utf-8", errors="replace", newline="") as stream:
        for line in csv.DictReader(stream, delimiter="|"):
            job = line.get("JobID") or ""
            if job and "." not in job:
                total += _float(line.get("CPUTimeRAW"))
    return total if math.isfinite(total) and total > 0 else None


def _provenance_fields(sample_dir: Path, spec: SampleSpec, summary: dict[str, Any]) -> dict[str, Any]:
    nodes = _texts(sample_dir, "node-*.txt")
    containers = _texts(sample_dir, "container-*.txt")
    submits = _texts(sample_dir, "submit*.txt")
    used_ranks = {
        int(m.group(1)) for text in nodes for m in [re.search(r"^SLURM_NTASKS=(\d+)$", text, flags=re.MULTILINE)] if m
    }
    if used_ranks != {spec.ranks}:
        raise RowError(
            f"the sample asks for {spec.ranks} ranks, but the jobs ran with {sorted(used_ranks) or 'an unknown number'}"
        )
    seconds = _step_seconds(sample_dir)
    core_seconds = _sacct_cpu_seconds(sample_dir / "sacct.txt")
    source = "sacct"
    if core_seconds is None:
        core_seconds, source = spec.ranks * sum(seconds.values()), "steps"
    dirty = (
        "-dirty"
        if any("-dirty" in line for text in containers for line in text.splitlines() if line.startswith("TO_fixtures:"))
        else ""
    )
    return {
        "flexure_to_version": _find(r"^flexure_to (\S+)$", containers),
        "flexure_to_commit": f"{summary.get('commit') or 'unknown'}{dirty}",
        "engibench_commit": _find(r"^engibench_commit=(\S+)$", submits),
        # The file name only: the folder it lies in is a personal path.
        "container_image": os.path.basename(_find(r"^image=(.+)$", submits)),
        "firedrake_version": _find(r"^firedrake: (\S+)$", containers),
        "ranks": spec.ranks,
        "node_cpu": _find(r"^Model name:\s*(.+)$", nodes),
        "wall_run_s": seconds.get("run", math.nan),
        "wall_evaluation_s": seconds.get(f"evaluate-{spec.cutoff!r}", math.nan),
        "wall_discrete_solve_s": seconds.get(f"plain-{spec.cutoff!r}", math.nan),
        "cpu_hours": core_seconds / 3600.0,
        "cpu_hours_source": source,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


# ---------------------------------------------------------------- the row
def assemble_row(
    sample_dir: Path,
    spec: SampleSpec,
    export_mask: Callable[[npt.NDArray[Any], float], npt.NDArray[Any]] = _flexure_to_export_mask,
) -> Row:
    """Build the row of one sample folder, or raise `RowError`.

    `export_mask` maps a density and a cutoff to the discrete design; the default
    is flexure_to's own function, which the evaluation used.
    """
    run_dir = sample_dir / "run"
    state, _, stopped = run_state(run_dir)
    if state != "finished":
        raise RowError(f"the run is {state} (stopped by: {stopped}); there is no design to store")
    summary = read_json(run_dir / "summary.json")
    evaluation = read_json(run_dir / "evaluation.json")
    _check_request(spec, summary)
    rho, solid = evaluated_designs(run_dir, spec, export_mask)

    try:
        plain = plain_entry(sample_dir / PLAIN_DIR, solid, spec.cutoff, evaluation["fields"]["export"]["loads"])
        scalars = {
            **_request_fields(spec),
            "resolved_settings": json.dumps(summary["settings"], sort_keys=True),
            **_response_fields(spec, evaluation, plain),
            **_quality_fields(summary, _read_history(run_dir / "history.csv"), evaluation, rho, spec.cutoff),
            **_provenance_fields(sample_dir, spec, summary),
        }
        _close("mean density", float(rho.mean()), evaluation["fields"]["continuum"]["rho_mean"])
    except (KeyError, TypeError) as exc:
        raise RowError(f"a field is missing from the run's files: {exc!r}") from exc
    _close("solid fraction", float(np.mean(rho >= spec.cutoff)), scalars["solid_fraction_continuous"])
    _close("discrete solid fraction", float(solid.mean()), scalars["solid_fraction_discrete"])
    arrays: dict[str, npt.NDArray[Any]] = {
        "design_continuous": rho.astype(np.float32),
        "design_discrete": solid.astype(np.uint8),
    }
    return Row(arrays=arrays, scalars={name: scalars[name] for name in ROW_FIELDS})


_KINDS: dict[str, tuple[type, ...]] = {"str": (str,), "int": (int,), "float": (float,), "bool": (bool,), "list": (list,)}


def check_fields(scalars: dict[str, Any]) -> None:
    """Raise `RowError` unless the scalars are exactly `ROW_FIELDS` with their types."""
    if list(scalars) != list(ROW_FIELDS):
        raise RowError(f"fields differ from ROW_FIELDS: {sorted(set(scalars) ^ set(ROW_FIELDS)) or 'order'}")
    for name, kind in ROW_FIELDS.items():
        value = scalars[name]
        if value is None and kind.endswith("?"):
            continue
        # `type` instead of `isinstance`: a bool is an int in Python.
        if type(value) not in _KINDS[kind.rstrip("?")]:
            raise RowError(f"{name} must be {kind}, got {value!r}")


def write_row(row: Row, folder: Path) -> None:
    """Write `row.npz`, then `row.json`; an existing `row.json` marks a complete row."""
    check_fields(row.scalars)
    folder.mkdir(parents=True, exist_ok=True)
    scalars = {
        name: None if isinstance(value, float) and math.isnan(value) else value for name, value in row.scalars.items()
    }
    text = json.dumps(scalars, indent=2, allow_nan=False) + "\n"
    with (folder / ".row.npz.tmp").open("wb") as stream:
        np.savez_compressed(
            stream, design_continuous=row.arrays["design_continuous"], design_discrete=row.arrays["design_discrete"]
        )
    (folder / ".row.npz.tmp").replace(folder / "row.npz")
    (folder / ".row.json.tmp").write_text(text, encoding="utf-8", newline="\n")
    (folder / ".row.json.tmp").replace(folder / "row.json")


def load_row(folder: Path) -> Row:
    """Read a row written by `write_row`; missing floats come back as NaN."""
    scalars = read_json(folder / "row.json")
    for name, kind in ROW_FIELDS.items():
        if kind == "float" and name in scalars:
            scalars[name] = _float(scalars[name])
    check_fields(scalars)
    with np.load(folder / "row.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in ROW_ARRAYS}
    return Row(arrays=arrays, scalars=scalars)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line used by `flexure_job.sh`; see the module text."""
    parser = argparse.ArgumentParser(prog="python3 -m dataset.assemble_row", description="Assemble one dataset row.")
    commands = parser.add_subparsers(dest="command", required=True)
    state = commands.add_parser("run-state", help="print 'STATE CYCLES STOP-REASON' of a flexure_to run folder")
    state.add_argument("run_dir", type=Path)
    assemble = commands.add_parser("assemble", help="write row.npz and row.json into a sample folder")
    assemble.add_argument("sample_dir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run-state":
        print(*run_state(args.run_dir))
        return 0
    try:
        row = assemble_row(args.sample_dir, load_spec(args.sample_dir / "spec.json"))
        write_row(row, args.sample_dir)
    except (RowError, SpecError) as exc:
        print(f"assemble_row: refused: {exc}", file=sys.stderr)
        return 2
    s = row.scalars
    print(
        f"assemble_row: {s['sample_id']}: {s['cycles_done']}/{s['cycles_requested']} cycles, stopped by {s['stop_reason']}, "
        f"gate {'PASS' if s['gate_ok'] else 'FAIL'}, evaluation {'complete' if s['evaluation_complete'] else 'INCOMPLETE'}, "
        f"discrete solve {'complete' if s['discrete_solve_complete'] else 'MISSING OR INCOMPLETE'}, "
        f"largest discrete-continuous difference {100 * s['alpha_max_rel_diff']:.1f} %, {s['cpu_hours']:.2f} CPU-hours"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
