"""The cycle over the configured motion set.

filter+project -> material map -> all configured motions forward solve -> 
``alpha_j`` vs solid refs -> objective + caps -> pyadjoint adjoint -> chain rule
through filter/projection -> MMA step -> snapshot (). The motion set is
config, not code: a six-motion run is ``Config()``, a single-DOF run is
``Config(compliant_dofs=("rx",))``.

The taped forward replays a *fixed* schedule because pyadjoint cannot tape a
varying-increment sweep. With ``Config.load_ramp == "adaptive"`` an **untaped**
probe first walks the load adaptively (halving on failure) and the tape then
replays the schedule it found — the adaptivity lives outside the tape. A cycle
whose full load cannot be solved is *rescued design-only*: the design is
bisected toward the last-good design and retried, never by lowering the load
. ``load_ramp == "fixed"`` restores the inherited constant schedule.

The endgame
-----------
``summary.json`` and ``to_final.npz`` describe the **last recorded cycle** — the
last row of ``history.csv`` — never the state the loop happened to be holding
when it stopped. Those differ exactly where it matters: a cycle that fails after
the adaptive ceiling has been reduced leaves ``model.W0`` and the ceilings
mutated and the β of the *failed* cycle in hand, and none of that appears in any
history row. The state the run actually ended in (the last recorded cycle, the
failure if any, and the ceilings at that point) is recorded separately as
``end_state`` in ``summary.json``; ``ceilings.json`` is an end-state file by
definition and keeps the end-of-run ceilings.

Resume and warm-start
---------------------
Each cycle snapshot (``cycle_XXX.npz``) carries the *full* optimiser state needed
to re-enter the loop at cycle ``XXX+1`` **exactly**: the design to evaluate next
(``x_next``), the two MMA history vectors (``x_old1``, ``x_old2``), the MMA
asymptotes (``asy_low``, ``asy_up``) and the cycle index. ``run(resume=...)``
restores it; a legacy snapshot that only has ``rho_grid``/``x_grid``/``beta``
degrades to an *approximate* restart (re-evaluate the last design, reset
asymptotes) and says so. ``run(init_from=...)`` seeds a *new* run from a
snapshot's design — a warm start, deliberately not comparable to a cold run —
and writes a ``meta.md`` in the run dir naming the seed (source snapshot, source
cycle and, best effort, the source config), so a seeded run is never read as a
cold run of the same config.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import filtering, optimizer, solver
from .config import ALL_DOFS, MOTIONS, Config
from .model import Model


@dataclass
class Result:
    """The final state of a :func:`run`."""
    design: np.ndarray                       # grid-order design x (flat)
    rho: np.ndarray                          # grid-order physical density (flat)
    config: Config
    W0: Dict[str, float]
    scales: Dict[str, float]
    history: List[dict] = field(default_factory=list)
    ceilings: Dict[str, float] = field(default_factory=dict)
    reductions: List[dict] = field(default_factory=list)


def beta_of_cycle(config: Config, cycle: int) -> float:
    """Seam 7 — the Heaviside sharpness this cycle (0 -> ``beta_end_value``)."""
    if not config.beta_ramp or config.beta_end_value <= 0.0:
        return 0.0
    if config.n_cycles <= 1:
        return config.beta_end_value
    frac = (cycle - 1) / float(config.n_cycles - 1)
    if frac < config.beta_start_fraction:
        return 0.0
    if frac >= config.beta_end_fraction:
        return config.beta_end_value
    return config.beta_end_value * (frac - config.beta_start_fraction) / \
        (config.beta_end_fraction - config.beta_start_fraction)


def _snap_to_w0_grid(grid, name, load):
    """Snap a ceiling to the nearest ``W0``-grid point .

    The loop drives every load to a grid point so ``alpha`` is read exactly;
    the initial ceiling is the standard stroke, the full target, or a user
    ``--ceiling`` override, snapped here so a run can never sit between points.
    """
    loads = grid[name]["loads"]
    return float(min(loads, key=lambda l: abs(l - float(load))))


def ceiling_retry_action(n_try, n_bisect, can_reduce, rescue_max):
    """The retry decision for a failed ceiling reduction, pure and testable.

    ``n_try`` is the number of failed forward attempts this cycle (1-based),
    ``n_bisect`` the design bisections already used, ``can_reduce`` whether the
    failing motion's ceiling may still fall (budget left and above its floor).
    Every 2nd failure — and any failure once the design-rescue budget is used —
    **reduces the ceiling** when possible; otherwise the design is **bisected**
    toward last-good (up to ``rescue_max``); when neither is available the cycle
    is abandoned (``stop``) and the run ends on the last-good design.
    """
    if (n_try % 2 == 0 or n_bisect >= rescue_max) and can_reduce:
        return "reduce"
    if n_bisect < rescue_max:
        return "bisect"
    return "stop"


#: How much of a nested exception's text a reduction entry keeps. The cause is
#: a solver message that can run to kilobytes of PETSc diagnostics; the log wants
#: the first sentence, not the whole trace.
CAUSE_MAX_CHARS = 240

#: PETSc's convergence-reason tokens as they appear inside a solver exception's
#: text (``DIVERGED_LINEAR_SOLVE``, ``DIVERGED_DTOL``, ``CONVERGED_FNORM_ABS`` …).
_PETSC_REASON_RE = re.compile(r"\b(?:DIVERGED|DIVERGING|CONVERGED)_[A-Z0-9_]+\b")


def failure_cause(exc):
    """The nested cause of a forward failure as ``(text, petsc_reason)``.

    A :class:`solver.RampFailure` only says *that* the ramp could not reach its
    full load; the exception that stopped the last increment — a
    ``ConvergenceError``, say — is carried on it as ``.cause``. That inner
    exception is the diagnosis: its text names the PETSc reason
    (``DIVERGED_LINEAR_SOLVE``), so the ceiling log should hold it, truncated,
    rather than the wrapper's name alone. Both items are ``None`` when nothing
    is nested (an unattributable failure, or a plain exception).
    """
    cause = getattr(exc, "cause", None)
    if cause is None:
        return None, None
    # one line: a solver exception can carry a multi-line PETSc dump, and both
    # readers (the log and the reduction entry) want a phrase, not a page
    message = " ".join(str(cause).split())
    text = "%s: %s" % (type(cause).__name__, message) if message \
        else type(cause).__name__
    if len(text) > CAUSE_MAX_CHARS:
        text = text[:CAUSE_MAX_CHARS - 1].rstrip() + "…"
    match = None
    for match in _PETSC_REASON_RE.finditer(text):
        pass
    return text, (match.group(0) if match is not None else None)


def ceiling_climb_step(ceilings, motion, cycle, climb_start, walled, config):
    """Pure upward step of one motion's ceiling.

    The mirror of :func:`ceiling_failure_step`: from the cycle **after**
    ``climb_start`` the **compliant DOF's** ceiling rises by one step per cycle
    and stops at the motion's full target. Cycles 1..``climb_start`` hold the
    start value, so the first raised ceiling is the one cycle ``climb_start+1``
    solves at. The step is a whole multiple of the motion's ``W0`` grid step
    (validated in ``Config``), so α is still read exactly.

    DOCs never climb (the loop calls this only for compliant DOFs), and a motion
    already marked ``walled`` never climbs again. Climb off (step 0) is a no-op,
    so a run without the setting keeps the reduction-only behaviour exactly.

    Returns ``(new_ceilings, entry_or_None)``.
    """
    new_ceilings = dict(ceilings)
    if motion not in new_ceilings:
        return new_ceilings, None
    if motion not in config.compliant_dofs:
        return new_ceilings, None
    step = float(config.ceiling_climb_step(motion))
    if step <= 0.0:
        return new_ceilings, None
    if walled:
        return new_ceilings, None
    if int(cycle) <= int(climb_start):
        return new_ceilings, None
    old = float(new_ceilings[motion])
    full = float(config.motion_full_load(motion))
    new = old + step
    if new >= full - 1e-9 * max(1.0, abs(full)):
        new = full
    new = min(full, new)
    if new <= old + 1e-12:
        return new_ceilings, None
    new_ceilings[motion] = new
    entry = {"motion": motion, "cycle": int(cycle), "old": old,
             "new": float(new), "step": step}
    return new_ceilings, entry


def ceiling_failure_step(ceilings, failing, n_try, n_bisect, n_reductions,
                         config, frac=float("nan"), exc_name="", cause=None,
                         petsc_reason=None):
    """Pure bookkeeping for one failed forward attempt .

    Decides the retry action (``ceiling_retry_action``) and, for a **reduce**,
    returns the ceilings with the failing motion one step lower plus a reduction
    log entry. The ceiling only ever falls, and it stops at the failing motion's
    **floor** : a reduction is only available while the next step
    stays at or above that floor (and clear of zero), so the floor binds rather
    than the budget where one was set.

    ``failing`` is ``None`` for an **unattributable** failure (the probe named no
    motion): nothing is reduced — the design still bisects and, when the rescues
    are spent, the cycle stops . ``frac`` and ``exc_name`` describe the failed
    attempt, and ``cause``/``petsc_reason`` (from :func:`failure_cause`) carry
    the nested solver exception and its PETSc reason into the entry. Returns
    ``(action, new_ceilings, n_reductions, entry_or_None)`` — numpy/stdlib only,
    so the whole reduction sequence is unit-testable off-cluster.
    """
    can_reduce = False
    if failing in ceilings:
        step = config.ceiling_step(failing)
        new_val = float(ceilings[failing]) - step
        can_reduce = (n_reductions < config.ceiling_reduce_budget
                      and new_val >= config.ceiling_floor(failing) - 1e-12
                      and new_val > 0.0)
    else:
        step = 0.0
    action = ceiling_retry_action(n_try, n_bisect, can_reduce,
                                  config.rescue_max_attempts)
    new_ceilings = dict(ceilings)
    entry = None
    if action == "reduce":
        old = float(new_ceilings[failing])
        new_ceilings[failing] = old - step
        n_reductions += 1
        entry = {"motion": failing, "old": old,
                 "new": float(new_ceilings[failing]), "step": float(step),
                 "frac_reached": float(frac), "exception": exc_name,
                 "reduction": int(n_reductions)}
        # The cause is what makes a reduction readable after the fact: the
        # wrapper only says the ramp could not reach full load, the nested solver
        # exception says why. Absent when nothing is nested, so an entry written
        # by an older version and a new one differ only by an added key.
        if cause is not None:
            entry["cause"] = cause
        if petsc_reason is not None:
            entry["petsc_reason"] = petsc_reason
    return action, new_ceilings, n_reductions, entry


def bisect_toward(x, x_last_good, n):
    """The first ``n`` designs bisecting ``x`` toward ``x_last_good``.

    ``n = 1`` is the midpoint, ``n = 2`` the midpoint then the three-quarter
    point, and so on: the sequence approaches the last-good design (the design
    that last solved at full load) without changing the load. Pure numpy so the
    rescue sequence is unit-testable off-cluster.
    """
    x_try = np.asarray(x, dtype=float).copy()
    x_last_good = np.asarray(x_last_good, dtype=float)
    out = []
    for _ in range(int(n)):
        x_try = 0.5 * (x_try + x_last_good)
        out.append(x_try.copy())
    return out


# ---------------------------------------------------------------------------
# Checkpoint / resume / warm-start (pure numpy, unit-testable off-cluster)
# ---------------------------------------------------------------------------
# Keys a snapshot needs for an *exact* resume: everything the loop holds across
# the top of a cycle that is not re-derivable from config. ``x_old1``/``x_old2``
# could be rebuilt from two consecutive snapshots, but storing them makes a
# single file a complete restart point.
_EXACT_KEYS = ("next_cycle", "x_next", "x_old1", "x_old2", "asy_low", "asy_up")
_CYCLE_RE = re.compile(r"cycle_(\d+)\.npz$")


def cycle_from_name(path: str) -> int:
    """The cycle number in a ``cycle_NNN.npz`` filename (for legacy snapshots)."""
    m = _CYCLE_RE.search(os.path.basename(path))
    if m is None:
        raise ValueError(
            "cannot infer the cycle from %r; pass a cycle_NNN.npz or a snapshot "
            "that stores a 'cycle' key" % path)
    return int(m.group(1))


def save_cycle_snapshot(out_dir: str, config: Config, cycle: int, *, beta,
                        rho, x, x_next, x_old1_next, x_old2_next,
                        asy_low, asy_up, converged, ceilings=None,
                        n_reductions=0, reduction_log=None,
                        climb_walled=None, n_climbs=0, climb_log=None) -> str:
    """Write ``cycle_XXX.npz`` with the snapshot **and** the resume state.

    ``x`` is the design evaluated this cycle; ``x_next`` is the design the
    *next* cycle would evaluate (``x_new`` from this cycle's MMA step, or ``x``
    at cycle 1). ``x_old1_next``/``x_old2_next`` are the history vectors as they
    will stand at the top of cycle ``cycle+1``. ``ceilings``  and ``n_reductions`` carry the adaptive load ceiling
    across a resume — it is never restored within a run, so a restart must not
    re-open it. All fields are float64 except the integer/bool metadata, so the
    round trip is bit-exact.
    """
    n = config.n
    path = os.path.join(out_dir, "cycle_%03d.npz" % cycle)
    fields = dict(
        rho_grid=np.asarray(rho).reshape((n,) * 3),
        x_grid=np.asarray(x).reshape((n,) * 3),
        beta=float(beta),
        # --- resume state (absent from legacy snapshots) ---
        cycle=int(cycle),
        next_cycle=int(cycle) + 1,
        x_next=np.asarray(x_next).reshape((n,) * 3),
        x_old1=np.asarray(x_old1_next).reshape((n,) * 3),
        x_old2=np.asarray(x_old2_next).reshape((n,) * 3),
        asy_low=np.asarray(asy_low).reshape((n,) * 3),
        asy_up=np.asarray(asy_up).reshape((n,) * 3),
        next_beta=float(beta_of_cycle(config, min(cycle + 1, config.n_cycles))),
        converged=np.array(bool(converged)),
    )
    if ceilings is not None:
        fields["ceilings"] = np.asarray(
            [float(ceilings[m]) for m in ALL_DOFS], dtype=float)
        fields["n_reductions"] = np.array(int(n_reductions))
        if reduction_log is not None:
            fields["reduction_log"] = np.array(json.dumps(reduction_log))
        # the upward climb travels with the snapshot too — a resume
        # must not re-open a frozen motion or re-climb a step already taken.
        if climb_walled is not None:
            fields["climb_walled"] = np.asarray(
                [1.0 if m in climb_walled else 0.0 for m in ALL_DOFS],
                dtype=float)
            fields["n_climbs"] = np.array(int(n_climbs))
        if climb_log is not None:
            fields["climb_log"] = np.array(json.dumps(climb_log))
    np.savez(path, **fields)
    return path


def resume_state(path: str, config: Config) -> dict:
    """Read a snapshot into the loop state to re-enter at the next cycle.

    Returns ``{cyc, x, x_old1, x_old2, asy_low, asy_up, exact, note}``. ``exact``
    is True when the snapshot carries the resume keys (an uninterrupted
    continuation, bit-identical given the same config and rank count). A legacy
    snapshot degrades to the last *evaluated* design with reset asymptotes: a
    labelled approximate restart.
    """
    n_cells = int(config.n) ** 3
    if not os.path.exists(path):
        raise FileNotFoundError("no such resume snapshot: %s" % path)
    try:
        data = np.load(path, allow_pickle=False)
    except Exception as exc:                                        # noqa: BLE001
        # A run killed mid-``savez`` leaves a truncated file; name that plainly
        # instead of letting a raw zip/OS error out, and point at the previous
        # snapshot the caller can still use.
        raise ValueError(
            "cannot read resume snapshot %s (%s: %s) — it is likely truncated "
            "by a kill mid-write; resume from the previous cycle_NNN.npz"
            % (path, type(exc).__name__, exc))
    with data as d:
        keys = set(d.files)
        if all(k in keys for k in _EXACT_KEYS):
            cyc = int(d["next_cycle"])
            x = np.asarray(d["x_next"], dtype=float).reshape(-1)
            x_old1 = np.asarray(d["x_old1"], dtype=float).reshape(-1)
            x_old2 = np.asarray(d["x_old2"], dtype=float).reshape(-1)
            asy_low = np.asarray(d["asy_low"], dtype=float).reshape(-1)
            asy_up = np.asarray(d["asy_up"], dtype=float).reshape(-1)
            exact = True
            note = ("exact: next design, MMA history and asymptotes restored "
                    "(cycle index %d)" % cyc)
            if "next_beta" in keys:
                want = beta_of_cycle(config, min(cyc, config.n_cycles))
                got = float(d["next_beta"])
                if abs(got - want) > 1e-9:
                    exact = False
                    note += ("; β schedule differs (snapshot %.4g vs config "
                             "%.4g) — a labelled continuation, not bit-exact"
                             % (got, want))
            # the adaptive load ceiling travels with the snapshot —
            # it is never restored within a run, so a resume must continue at
            # the ceilings the run had reached (absent in pre-48 snapshots).
            ceilings = None
            if "ceilings" in keys:
                arr = np.asarray(d["ceilings"], dtype=float).reshape(-1)
                if arr.size == len(ALL_DOFS):
                    ceilings = {m: float(arr[ALL_DOFS.index(m)])
                                for m in ALL_DOFS}
            n_reductions = int(d["n_reductions"]) if "n_reductions" in keys else 0
            reduction_log = []
            if "reduction_log" in keys:
                try:
                    reduction_log = json.loads(str(d["reduction_log"]))
                except ValueError:
                    reduction_log = []
            # the climb state (absent in older snapshots).
            climb_walled = set()
            if "climb_walled" in keys:
                arr = np.asarray(d["climb_walled"], dtype=float).reshape(-1)
                if arr.size == len(ALL_DOFS):
                    climb_walled = {m for m in ALL_DOFS
                                    if arr[ALL_DOFS.index(m)] > 0.5}
            n_climbs = int(d["n_climbs"]) if "n_climbs" in keys else 0
            climb_log = []
            if "climb_log" in keys:
                try:
                    climb_log = json.loads(str(d["climb_log"]))
                except ValueError:
                    climb_log = []
        else:
            if "x_grid" not in keys:
                raise ValueError(
                    "snapshot %s has no 'x_grid' and no resume state; cannot "
                    "resume (keys: %s)" % (path, sorted(keys)))
            cycle = int(d["cycle"]) if "cycle" in keys else cycle_from_name(path)
            x = np.asarray(d["x_grid"], dtype=float).reshape(-1)
            cyc = cycle + 1
            x_old1 = x.copy()
            x_old2 = x.copy()
            asy_low = np.full(n_cells, config.x_min)
            asy_up = np.ones(n_cells)
            exact = False
            note = ("approximate: legacy snapshot has no MMA state or next "
                    "design; re-evaluating the cycle-%d design with reset "
                    "asymptotes" % cycle)
            ceilings = None
            n_reductions = 0
            reduction_log = []
            climb_walled = set()
            n_climbs = 0
            climb_log = []

    for name, arr in (("x", x), ("x_old1", x_old1), ("x_old2", x_old2),
                      ("asy_low", asy_low), ("asy_up", asy_up)):
        if arr.size != n_cells:
            raise ValueError(
                "resume snapshot %s: %s has %d cells but config n=%d needs %d"
                % (path, name, arr.size, config.n, n_cells))
    return {"cyc": cyc, "x": x, "x_old1": x_old1, "x_old2": x_old2,
            "asy_low": asy_low, "asy_up": asy_up, "exact": exact, "note": note,
            "ceilings": ceilings, "n_reductions": n_reductions,
            "reduction_log": reduction_log, "climb_walled": climb_walled,
            "n_climbs": n_climbs, "climb_log": climb_log}


def initial_design_from_snapshot(path: str, config: Config,
                                 key: str = "x_grid") -> np.ndarray:
    """A warm-start design (grid order) from a snapshot's ``x_grid``/``rho_grid``.

    ``x_grid`` is the design variable the optimiser updates; ``rho_grid`` is the
    filtered+projected physical density. ``n`` must match the target config — a
    snapshot is only reusable on the same mesh.
    """
    if key not in ("x_grid", "rho_grid"):
        raise ValueError("init-from key must be 'x_grid' or 'rho_grid', got %r"
                         % (key,))
    with np.load(path, allow_pickle=False) as d:
        if key not in d.files:
            raise ValueError("snapshot %s has no %r key (has: %s)"
                             % (path, key, sorted(d.files)))
        arr = np.asarray(d[key], dtype=float).reshape(-1)
    n_cells = int(config.n) ** 3
    if arr.size != n_cells:
        raise ValueError(
            "snapshot %s: %s has %d cells but config n=%d needs %d — a snapshot "
            "is only reusable at the same n" % (path, key, arr.size, config.n,
                                                n_cells))
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "snapshot %s: %s holds non-finite values — a failed/diverged design "
            "is not a usable seed" % (path, key))
    return arr


def snapshot_cycle(path: str) -> Optional[int]:
    """The cycle a snapshot was taken at: its ``cycle`` key, or its filename.

    Falls back to ``cycle_NNN.npz``; ``None`` when neither is available (e.g.
    ``to_final.npz``) — the design is still a usable seed, it just has no cycle
    to name in the run label.
    """
    with np.load(path, allow_pickle=False) as d:
        if "cycle" in d.files:
            return int(d["cycle"])
    try:
        return cycle_from_name(path)
    except ValueError:
        return None


def _source_summary(path: str):
    """The source run's ``summary.json`` beside the seed snapshot, if readable.

    A snapshot stores no config, so the only source of "the config the seed was
    optimized under" is the summary of the run that wrote it. Returns
    ``(summary_or_None, path_or_None)``; an unreadable summary returns
    ``(None, path)`` so the label can say it was there but unusable.
    """
    candidate = os.path.join(
        os.path.dirname(os.path.abspath(path)), "summary.json")
    if not os.path.exists(candidate):
        return None, None
    try:
        with open(candidate) as fh:
            return json.load(fh), candidate
    except (OSError, ValueError):
        return None, candidate


# The source-config fields the run label quotes from a source ``summary.json``.
_SOURCE_CONFIG_KEYS = (
    "n", "cells", "n_cycles", "compliant_dofs", "cap", "load_ramp",
    "rescue_max_attempts", "filter_radius", "translation_load_mm",
    "rotation_load_rad", "beta_end_value", "cycles_done", "element", "gradient",
)


def seed_provenance(path: str, config: Config, key: str = "x_grid") -> dict:
    """Everything the run label needs to name a warm-start seed, and nothing else.

    Validates the seed through :func:`initial_design_from_snapshot` (so ``n`` must
    match) and collects the source snapshot, its cycle, and — when the source run
    dir still holds a ``summary.json`` — the source config. Returns the selected
    design under ``"design"`` so :func:`run` need not load the snapshot twice.
    Pure numpy/stdlib, so the label is unit-testable off-cluster.
    """
    design = initial_design_from_snapshot(path, config, key)
    summary, summary_path = _source_summary(path)
    snap = os.path.abspath(path)
    return {
        "snapshot": snap,
        "key": key,
        "source_cycle": snapshot_cycle(path),
        "source_run_dir": os.path.dirname(snap),
        "source_summary_path": summary_path,
        "source_summary": summary,
        "design": design,
        "design_mean": float(np.mean(design)),
        "design_min": float(np.min(design)),
        "design_max": float(np.max(design)),
    }


def write_seed_meta(out_dir: str, config: Config, provenance: dict) -> str:
    """Write the run-dir ``meta.md`` that labels a warm-started run as **seeded**.

    The label is the point: a seeded run is
    **not comparable** to a cold run of the same config, so the run dir has to
    say so and name the seed — source snapshot, source cycle and (best effort)
    the source config from the source run's ``summary.json``. Idempotent; writes
    ``<out_dir>/meta.md`` and returns its path.
    """
    p = provenance
    cyc = p["source_cycle"]
    cyc_txt = str(cyc) if cyc is not None else "unknown (e.g. `to_final.npz`)"
    key_note = ("the design variable the optimiser updates"
                if p["key"] == "x_grid" else
                "the filtered+projected physical density")
    summary = p["source_summary"]
    if summary:
        rows = "\n".join(
            "%s: %s" % (k, json.dumps(summary[k]))
            for k in _SOURCE_CONFIG_KEYS if k in summary)
        src_cfg = "```json\n%s\n```" % rows
    elif p["source_summary_path"]:
        src_cfg = ("_unavailable — a `summary.json` sits beside the snapshot but "
                   "could not be read_")
    else:
        src_cfg = ("_unavailable — no `summary.json` beside the snapshot, so the "
                   "source config was not recorded_")
    cap = json.dumps(config.active_se_constraints, sort_keys=True)
    text = '''---
seeded: true
date: %(date)s
init_from: %(snapshot)s
init_from_key: %(key)s
source_cycle: %(cyc)s
source_run_dir: %(src_dir)s
---

# SEEDED RUN — not comparable to a cold run of the same config

This run was warm-started with `--init-from`. It starts **cold at cycle 1** from
a partially-optimized design taken from the snapshot below (`x_old1 = x_old2 =
x0`, default MMA asymptotes, the target config's own β schedule). Its trajectory
and final design are therefore **not comparable to a from-scratch (cold) run of
the same config**; its `sel`/`ρ` numbers must never be reported as if they were.

| field | value |
|---|---|
| source snapshot | `%(snapshot)s` |
| source cycle | %(cyc_txt)s |
| seed field | `%(key)s` (%(key_note)s) |
| seed design mean / min / max | %(mean).4f / %(lo).4f / %(hi).4f |

## Source config (from the source run's `summary.json`)

%(src_cfg)s

## Target config (this run)

| field | value |
|---|---|
| n | %(n)d |
| n_cycles | %(n_cycles)d |
| compliant DOFs | %(dofs)s |
| cap (active SE constraints) | `%(cap)s` |
| load ramp | %(load_ramp)s |
| element / gradient | %(element)s / %(gradient)s |
''' % {
        "date": time.strftime("%Y-%m-%d"),
        "snapshot": p["snapshot"],
        "key": p["key"],
        "cyc": p["source_cycle"] if p["source_cycle"] is not None else "null",
        "cyc_txt": cyc_txt,
        "src_dir": p["source_run_dir"],
        "key_note": key_note,
        "mean": p["design_mean"], "lo": p["design_min"], "hi": p["design_max"],
        "src_cfg": src_cfg,
        "n": config.n, "n_cycles": config.n_cycles,
        "dofs": ",".join(config.compliant_dofs), "cap": cap,
        "load_ramp": config.load_ramp, "element": config.element,
        "gradient": config.gradient,
    }
    dest = os.path.join(out_dir, "meta.md")
    with open(dest, "w") as fh:
        fh.write(text)
    return dest


def load_history(out_dir: str, upto_cycle: Optional[int] = None) -> List[dict]:
    """Read ``history.csv`` back into rows, optionally truncated to ``<= cycle``.

    The values are re-coerced to numbers so a resumed ``Result.history`` is the
    same shape as an uninterrupted one.
    """
    path = os.path.join(out_dir, "history.csv")
    if not os.path.exists(path):
        return []

    def _num(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return float(value)

    rows: List[dict] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append({k: _num(v) for k, v in row.items()})
    if upto_cycle is not None:
        rows = [r for r in rows if int(r.get("cycle", 0)) <= int(upto_cycle)]
    return rows


def missing_history_cycles(history: List[dict], upto_cycle: int) -> List[int]:
    """Cycles in ``[1, upto_cycle]`` with no row in ``history`` (a seam).

    A normal run writes cycles ``1..N`` contiguously, so resuming at cycle
    ``cyc`` expects a row for every cycle through ``cyc - 1``. A gap means the
    history row was lost while its snapshot survived — which the writer order
    in :func:`run` (history before snapshot) makes impossible; the check only
    fires on a run directory written by an older or foreign version.
    """
    have = {int(r["cycle"]) for r in history if "cycle" in r}
    return [c for c in range(1, int(upto_cycle) + 1) if c not in have]


def recorded_state(row: dict, grid: dict,
                   snapshot: Optional[str] = None) -> dict:
    """The state one ``history.csv`` row records, in the endgame's shape.

    The row is authoritative for the cycle's β, its loads and — through the
    tabulated reference — its ``W0``; the design is not in the CSV, so it comes
    from ``snapshot`` (the ``cycle_NNN.npz`` the row belongs to), and the field
    is refiltered from it. Used to seed the endgame on a resume, so a resumed
    run that fails at its first attempted cycle still describes the cycles
    already on disk instead of the half-mutated live state.
    """
    cycle = int(row["cycle"])
    beta = float(row["beta"])
    ceilings = {m: float(row["load_%s" % m]) for m in MOTIONS}
    W0 = {m: solver.w0_at(grid, m, ceilings[m]) for m in MOTIONS}
    x = None
    if snapshot is not None:
        try:
            with np.load(snapshot, allow_pickle=False) as data:
                cand = np.asarray(data["x_grid"], dtype=float).reshape(-1)
                # an older snapshot than the last row keeps its numbers but is
                # not *this* row's design, so it is not offered as one
                if "cycle" not in data.files or int(data["cycle"]) == cycle:
                    x = cand
        except (OSError, ValueError, KeyError):
            x = None
    return {"cycle": cycle, "beta": beta, "W0": W0, "ceilings": ceilings,
            "x": x}


# ---------------------------------------------------------------------------
# The endgame artefacts (summary / final snapshot / ceilings), one writer each
# ---------------------------------------------------------------------------
# Everything below describes the **last recorded cycle** — the last row of
# ``history.csv`` — because that is the last state the run actually evaluated and
# wrote down. The loop's live ``model.W0``/``ceilings``/``beta`` are not the same
# thing at the end of a run that stopped on a failed cycle: the failure path
# mutates the ceilings (and the ``W0`` read off them) *after* the last row was
# written, so a summary built from the live state would name a reference and a
# load no row ever used. The writers therefore take the values explicitly, and
# :func:`run` passes the recorded ones. Where the run ended is `end_state`, and
# ``ceilings.json`` — an end-state file by definition — keeps the end ceilings.


def git_commit(path: Optional[str] = None) -> Optional[str]:
    """The short HEAD of the checkout that produced the run, or ``None``.

    Provenance for ``summary.json``: "which code made these numbers". Best
    effort by design — a run unpacked outside a git checkout (a container, a
    tarball, an HPC staging dir) is perfectly valid and must not fail here, so
    every failure mode returns ``None`` instead of raising.
    """
    import subprocess

    root = path or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=root, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=10)
        text = done.stdout.decode("utf-8", "replace").strip()
    except Exception:                                                # noqa: BLE001
        return None
    return text if done.returncode == 0 and text else None


def build_summary(config: Config, *, cells: int, history: List[dict],
                  W0: Dict[str, float], W0_full: Dict[str, float],
                  ceilings: Dict[str, float], beta: Optional[float],
                  reduction_log: List[dict], n_reductions: int,
                  climb_log: Optional[List[dict]] = None,
                  climb_walled: Optional[set] = None,
                  end_state: Optional[dict],
                  first_cycle: int = 1,
                  resume: Optional[str] = None,
                  resume_exact: Optional[bool] = None,
                  init_from: Optional[str] = None,
                  init_from_key: Optional[str] = None,
                  source_cycle: Optional[int] = None,
                  stop_after: Optional[int] = None,
                  wall_s: Optional[float] = None,
                  commit: Optional[str] = None,
                  preset: Optional[str] = None) -> dict:
    """The ``summary.json`` payload, from the values the run recorded.

    ``W0``, ``ceilings`` and ``beta`` are the **last recorded cycle**'s (see the
    section note above) — the α reference, the loads and the projection
    sharpness the committed field was actually optimised and filtered at —
    ``cycles_done`` is the number of history rows, and ``end_state`` says where
    — and why — the run stopped. Pure given its arguments, so a finished run
    directory can be re-described from ``history.csv`` + ``run.yaml`` through
    this same function instead of a second, drifting copy of the schema.

    ``settings`` is the whole resolved run file, one entry per dotted key, so a
    summary alone says which settings produced its numbers. It costs 62 lines of
    JSON and removes the one question the artefacts could not previously answer;
    ``run.yaml`` remains the file to feed back to ``run``, and the two are the
    same document in two encodings.
    """
    from . import params

    return {
        "element": config.element, "gradient": config.gradient,
        "regime": config.regime,
        "geometric_nonlinear": config.geometric_nonlinear,
        "material_nonlinear": config.material_nonlinear,
        "n": config.n, "cells": int(cells),
        "compliant_dofs": list(config.compliant_dofs),
        "doc": list(config.doc), "W0": {m: float(W0[m]) for m in MOTIONS},
        "W0_full": {m: float(W0_full[m]) for m in MOTIONS},
        "ceilings": {m: float(ceilings[m]) for m in MOTIONS},
        "beta": None if beta is None else float(beta),
        "reductions_used": int(n_reductions),
        "reductions": list(reduction_log),
        "climbs": list(climb_log or []),
        "walled": sorted(climb_walled or ()),
        "ceiling_reduce_trans_mm": float(config.ceiling_reduce_trans_mm),
        "ceiling_reduce_rot_rad": float(config.ceiling_reduce_rot_rad),
        "ceiling_reduce_budget": int(config.ceiling_reduce_budget),
        "ceiling_floor_trans_mm": float(config.ceiling_floor_trans_mm),
        "ceiling_floor_rot_rad": float(config.ceiling_floor_rot_rad),
        "w0_grid_trans_mm": float(config.w0_grid_trans_mm),
        "w0_grid_rot_rad": float(config.w0_grid_rot_rad),
        "cycles_done": len(history),
        "first_cycle": int(first_cycle),
        "resume_from": resume,
        "resume_exact": resume_exact,
        "init_from": init_from,
        "init_from_key": init_from_key if init_from else None,
        "stop_after": stop_after,
        # --- the end state, separate from the recorded state above ----------
        "end_state": end_state,
        # --- run provenance  -----------
        # `seeded` marks a warm-started run so it is never read as a cold run;
        # the config fields below are the ones a future seed needs to recover
        # its *source* config from this summary (cap is the important one).
        "seeded": init_from is not None,
        "source_cycle": source_cycle,
        "n_cycles": config.n_cycles,
        "cap": config.active_se_constraints,
        "load_ramp": config.load_ramp,
        "rescue_max_attempts": config.rescue_max_attempts,
        "max_vf_drop_per_cycle": config.max_vf_drop_per_cycle,
        "filter_radius": config.filter_radius,
        "translation_load_mm": config.translation_load_mm,
        "translation_load_by_motion": dict(config.translation_load_by_motion),
        "translation_load_ramp":
            {d: [float(s), int(n)]
             for d, (s, n) in config.translation_load_ramp.items()},
        "rotation_load_rad": config.rotation_load_rad,
        "beta_end_value": config.beta_end_value,
        "commit": commit,
        "wall_s": None if wall_s is None else float(wall_s),
        # --- the resolved run file -----------------------------------------
        # Dotted keys, exactly the namespace `--set` and the generated reference
        # use. Without this, a summary recorded 12 of the 62 settings and the
        # rest could only be recovered from the code head that made the run.
        "settings": params.resolved_settings(config, preset),
    }


def write_summary(out_dir: str, payload: dict) -> str:
    """Write ``summary.json``; returns its path."""
    path = os.path.join(out_dir, "summary.json")
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    return path


def write_final(out_dir: str, config: Config, *, x, rho, beta: float,
                W0: Dict[str, float], W0_full: Dict[str, float],
                ceilings: Dict[str, float], scales: Dict[str, float]) -> str:
    """Write ``to_final.npz``: the last recorded cycle's field and reference.

    ``beta``/``W0``/``ceilings`` are the ones that cycle evaluated with, so the
    file, its ``cycle_XXX.npz`` neighbour and ``summary.json`` all name the same
    state — which is what makes the exported ``.3mf`` reproducible from either.
    """
    path = os.path.join(out_dir, "to_final.npz")
    np.savez(path,
             rho_grid=np.asarray(rho).reshape((config.n,) * 3),
             x_grid=np.asarray(x).reshape((config.n,) * 3),
             W0={m: float(W0[m]) for m in MOTIONS},
             W0_full={m: float(W0_full[m]) for m in MOTIONS},
             ceilings={m: float(ceilings[m]) for m in MOTIONS},
             scales=scales,
             beta=float(beta))
    return path


def write_ceilings(out_dir: str, config: Config, *,
                   ceilings: Dict[str, float], scales: Dict[str, float],
                   reduction_log: List[dict], n_reductions: int,
                   climb_log: Optional[List[dict]] = None,
                   climb_walled: Optional[set] = None) -> str:
    """Write ``ceilings.json`` — the ceilings the run **ended** at.

    Unlike ``summary.json`` this file is about the end state by definition: a
    ceiling reduced on the cycle that stopped the run never appears in
    ``history.csv`` and is exactly what a reader wants here. The reduction log
    carries the failure's nested cause, so a lowered ceiling explains itself.
    """
    path = os.path.join(out_dir, "ceilings.json")
    with open(path, "w") as fh:
        json.dump({"full_loads": {m: scales[m] for m in MOTIONS},
                   "final_ceilings": {m: float(ceilings[m]) for m in MOTIONS},
                   "floors": {m: config.ceiling_floor(m) for m in MOTIONS},
                   "reductions_used": int(n_reductions),
                   "reduction_budget": int(config.ceiling_reduce_budget),
                   "reduction_log": list(reduction_log),
                   "climb_log": list(climb_log or []),
                   "walled": sorted(climb_walled or ())}, fh, indent=2)
    return path


def run(config: Config, out_dir: str, resume: Optional[str] = None,
        init_from: Optional[str] = None,
        init_from_key: str = "x_grid",
        stop_after: Optional[int] = None,
        ref_invariance: bool = False,
        preset: Optional[str] = None) -> Result:
    """Run the optimization loop and return the final :class:`Result`.

    Writes ``history.csv``, ``cycle_XXX.npz`` snapshots and ``to_final.npz``
    under ``out_dir``. The endgame artefacts (``summary.json``,
    ``to_final.npz``) describe the **last recorded cycle** — its design, β, α
    reference and ceilings — and ``summary.json``'s ``end_state`` records where
    and why the run stopped (``failure``, ``converged``, ``n_cycles``,
    ``stop_after``) together with the ceilings the run actually ended at, the
    same numbers ``ceilings.json`` holds.

    ``resume`` restarts from a ``cycle_XXX.npz`` snapshot: exact when the
    snapshot carries the optimiser state (see :func:`resume_state`), otherwise a
    labelled approximate restart from the last evaluated design. ``out_dir``
    should be the original run directory so ``history.csv`` is continued rather
    than restarted. ``init_from`` is a *warm start*: a new run seeded from a
    snapshot's ``x_grid`` (or ``rho_grid``) with fresh asymptotes and the same
    β schedule — a different initial design, so the result is **not** comparable
    to a from-scratch run of the same config. A seeded run also writes a
    ``meta.md`` label (:func:`write_seed_meta`) into ``out_dir``.

    ``stop_after`` ends the run cleanly after cycle ``stop_after`` **without**
    changing ``config.n_cycles``, so the β schedule is untouched and an exact
    resume from the last snapshot is still bit-identical. It exists to stage a
    deterministic interrupted run for a restart proof; leave it ``None`` for a
    real run.
    """
    if resume is not None and init_from is not None:
        raise ValueError("pass at most one of resume= and init_from=")
    if config.linearity_objective:
        raise NotImplementedError(
            "the linearity objective is implemented (optimizer.linearity_term) "
            "but not yet wired into the taped cycle: it needs per-frame SE on "
            "the tape, which the endpoint ReducedFunctional does not carry. "
            "Leave Config.linearity_objective off.")

    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    model = Model(config)
    # the α reference is a **tabulated** full-cube grid, not an
    # interpolant — the solid cube's W0 at every 0.25 mm / 0.01 rad grid load up
    # to each motion's full target, so every ceiling the loop reaches is a grid
    # point and alpha_j = W_j / W0_j is read off exactly at the cycle's own load.
    grid = solver.solid_reference_grid(
        model, report_path=os.path.join(out_dir, "w0_grid.json"))
    W0_full = {m: solver.w0_at(grid, m, solver.motion_full_load(config, m))
               for m in MOTIONS}
    scales = {m: solver.motion_scale(config, m) for m in MOTIONS}

    rel, fd, adj = filtering.check_chain_rule(
        config.n, config.filter_radius, 0.0, config.heaviside_eta)
    if rel > 1e-6:
        raise RuntimeError("chain-rule self-test failed: rel err %.3e" % rel)

    # --- start state: cold, warm start, or resume -----------------------
    history: List[dict] = []
    # The last cycle the loop *recorded*, and why it stopped. Both exist because
    # the live state after a failure is not the recorded state: see the endgame
    # note above the writers.
    last: Optional[dict] = None
    stop = "n_cycles"
    end_failure: Optional[dict] = None
    response_cycles: dict = {}
    cyc = 1
    resume_exact: Optional[bool] = None
    source_cycle: Optional[int] = None
    state = None
    if resume is not None:
        state = resume_state(resume, config)
        cyc = state["cyc"]
        x = state["x"].copy()
        x_old1 = state["x_old1"].copy()
        x_old2 = state["x_old2"].copy()
        asy_low = state["asy_low"].copy()
        asy_up = state["asy_up"].copy()
        resume_exact = bool(state["exact"])
        history = load_history(out_dir, upto_cycle=cyc - 1)
        # A resume whose *first* attempted cycle fails has no new row to
        # describe, and the endgame must still name the cycles already on disk.
        if history:
            last = recorded_state(history[-1], grid, snapshot=resume)
        response_cycles = _load_response(out_dir)
        _log(config, "[to] resume from %s at cycle %d [%s]"
             % (resume, cyc, "EXACT" if resume_exact else "APPROXIMATE"))
        _log(config, "[to] resume note: %s" % state["note"])
        if not os.path.exists(os.path.join(out_dir, "history.csv")):
            _log(config, "[to] resume: no history.csv in %s — history will "
                 "start at cycle %d" % (out_dir, cyc))
        elif history:
            gap = missing_history_cycles(history, cyc - 1)
            if gap:
                _log(config, "[to] resume WARNING: history.csv has no row for "
                     "cycle(s) %s before the resume point %d — the continuation "
                     "will show a seam" % (gap, cyc))
    elif init_from is not None:
        provenance = seed_provenance(init_from, config, init_from_key)
        x = provenance["design"]
        x_old1 = x.copy()
        x_old2 = x.copy()
        asy_low = np.full(model.n_cells, config.x_min)
        asy_up = np.full(model.n_cells, 1.0)
        source_cycle = provenance["source_cycle"]
        _log(config, "[to] warm start from %s (%s, source cycle %s): "
             "design mean=%.4f — a SEEDED trajectory, NOT comparable to a cold "
             "run" % (init_from, init_from_key, source_cycle,
                      provenance["design_mean"]))
        if _is_root():
            meta_path = write_seed_meta(out_dir, config, provenance)
            _log(config, "[to] seed label written -> %s" % meta_path)
    else:
        x = model.design()
        x_old1 = x.copy()
        x_old2 = x.copy()
        asy_low = np.full(model.n_cells, config.x_min)
        asy_up = np.full(model.n_cells, 1.0)
    first_cyc = cyc

    # --- the adaptive load ceiling  --------------------------
    # Cycle 1 starts at each motion's standard stroke; the ceiling falls on a
    # failure and the compliant DOF climbs from ``ceiling_climb_start``, so a
    # resume continues at the ceilings the run had already reached. Every
    # ceiling is snapped to a W0-grid point so alpha is read exactly.
    if state is not None and state.get("ceilings"):
        ceilings = dict(state["ceilings"])
        n_reductions = int(state.get("n_reductions", 0))
        reduction_log = list(state.get("reduction_log", []))
        climb_walled = set(state.get("climb_walled") or ())
        n_climbs = int(state.get("n_climbs", 0))
        climb_log = list(state.get("climb_log", []))
        _log(config, "[to] resume ceilings: " + " ".join(
            "%s=%.4g" % (m, ceilings[m]) for m in MOTIONS))
        if config.ceiling_climb_enabled:
            _log(config, "[to] resume climb: %d step(s), walled=%s"
                 % (n_climbs, sorted(climb_walled) or "none"))
    else:
        ceilings = {m: config.initial_ceiling_for(m) for m in MOTIONS}
        n_reductions = 0
        reduction_log = []
        climb_walled = set()
        n_climbs = 0
        climb_log = []
    for m in MOTIONS:
        snapped = _snap_to_w0_grid(grid, m, ceilings[m])
        if abs(snapped - ceilings[m]) > 1e-12:
            _log(config, "[to] ceiling %s=%.6g snapped to W0-grid point %.6g"
                 % (m, ceilings[m], snapped))
            ceilings[m] = snapped
    model.W0 = {m: solver.w0_at(grid, m, ceilings[m]) for m in MOTIONS}
    if ref_invariance:
        solver.solid_reference(
            model, report_path=os.path.join(out_dir, "solid_reference.json"),
            invariance_check=True, loads=ceilings)

    _log(config, "[to] n=%d cells=%d regime=%s DOF=%s DOC=%s cap=%s steps=%s"
         % (config.n, model.n_cells, config.regime, config.compliant_dofs,
            config.doc, list(config.active_se_constraints.values()),
            {m: config.load_steps_for(m) for m in MOTIONS}))
    _log(config, "[to] W0 (mJ): " + " ".join(
        "%s=%.4g" % (m, model.W0[m]) for m in MOTIONS))
    _log(config, "[to] W0 full (mJ): " + " ".join(
        "%s=%.4g" % (m, W0_full[m]) for m in MOTIONS))
    _log(config, "[to] ceilings (mm|rad): " + " ".join(
        "%s=%.4g" % (m, ceilings[m]) for m in MOTIONS))
    _log(config, "[to] chain-rule self-test rel err %.3e" % rel)

    while cyc <= config.n_cycles and (stop_after is None or cyc <= stop_after):
        t_cyc = time.time()
        beta = beta_of_cycle(config, cyc)
        # the upward climb — the mirror of the reduction below. From
        # ``ceiling_climb_start`` the compliant DOF's ceiling rises one grid step
        # per cycle toward its full target; the DOCs never climb, and a motion
        # that has walled is frozen at its last-good stroke for the rest of the
        # run. Climb off (step 0) is a no-op.
        for m in config.compliant_dofs:
            ceilings, climb_entry = ceiling_climb_step(
                ceilings, m, cyc, config.ceiling_climb_start,
                m in climb_walled, config)
            if climb_entry is not None:
                n_climbs += 1
                climb_entry["climb"] = int(n_climbs)
                climb_log.append(climb_entry)
                _log(config, "[to] cycle %d: climb %s ceiling %.4g -> %.4g "
                     "(climb %d, start %d)"
                     % (cyc, m, climb_entry["old"], climb_entry["new"],
                        n_climbs, config.ceiling_climb_start))
        # alpha's reference is read off the tabulated W0 grid at this
        # cycle's ceilings (exact — the ceiling only moves in whole grid steps).
        model.W0.update({m: solver.w0_at(grid, m, ceilings[m])
                         for m in MOTIONS})
        # Evaluate the current design. On a forward failure the cycle retries
        # **two ways** : every 2nd retry lowers the FAILING
        # motion's ceiling by one grid step (0.25 mm / 0.01 rad) and retries the
        # SAME design; the odd retries bisect the DESIGN toward the last-good
        # design (<= rescue_max_attempts). The ceiling only ever falls (never
        # restored within a run) and the cycle keeps retrying while either budget
        # remains; the run stops only at a cycle that fails with the reduction
        # budget exhausted and the design rescues used.
        x_eval = x
        n_bisect = 0
        n_try = 0
        n_reductions_cycle = 0
        rec = None
        last_exc = None
        while True:
            try:
                t_fwd = time.time()
                rec = solver.record(model, x_eval, beta, cycle=cyc,
                                    loads=ceilings, reset_cache=True)
                t_fwd = time.time() - t_fwd
                t_adj = time.time()
                dJ_drho = solver.gradient(rec)
                dg_drho = {d: solver.constraint_gradient(rec, d)
                           for d in config.compliant_dofs}
                t_adj = time.time() - t_adj
                break
            except Exception as exc:                                 # noqa: BLE001
                last_exc = exc
                rec = None
                try:
                    from pyadjoint import pause_annotation
                    pause_annotation()
                except Exception:                                    # noqa: BLE001
                    pass
                for motion in model.motions.values():
                    motion.reset_cache()
                # only the motion the probe names may be reduced; an
                # unattributable failure (no ``.motion``) reduces NOTHING — it
                # falls through to a design rescue or a stop, never a ceiling
                # drop on a guessed motion.
                failing = getattr(exc, "motion", None)
                if failing not in MOTIONS:
                    failing = None
                n_try += 1
                # freeze-on-wall. A forward failure attributed to the
                # climbing (compliant) motion is its WALL: the reduction that
                # follows, when it can fire, leaves the ceiling one step back =
                # the last-good stroke, and the motion never climbs again for the
                # rest of the run. An unattributable failure freezes nothing.
                if (failing is not None and failing in config.compliant_dofs
                        and config.ceiling_climb_step(failing) > 0.0
                        and failing not in climb_walled):
                    climb_walled.add(failing)
                    _log(config, "[to] cycle %d: %s WALLED at %.4g — the climb "
                         "is frozen for the rest of the run"
                         % (cyc, failing, ceilings[failing]))
                cause, petsc_reason = failure_cause(exc)
                action, ceilings, n_reductions, entry = ceiling_failure_step(
                    ceilings, failing, n_try, n_bisect, n_reductions, config,
                    frac=float(getattr(exc, "frac", float("nan"))),
                    exc_name=type(exc).__name__, cause=cause,
                    petsc_reason=petsc_reason)
                if action == "reduce":
                    n_reductions_cycle += 1
                    model.W0[failing] = solver.w0_at(
                        grid, failing, ceilings[failing])
                    entry.update(cycle=int(cyc), attempt=int(n_try))
                    reduction_log.append(entry)
                    _log(config, "[to] cycle %d: forward failed (%s%s); attempt "
                         "%d — reduce %s ceiling %.4g -> %.4g (reduction %d/%d)"
                         "%s"
                         % (cyc, type(exc).__name__,
                            (": %s" % str(exc)[:100]) if str(exc) else "",
                            n_try, failing, entry["old"], entry["new"],
                            n_reductions, config.ceiling_reduce_budget,
                            ("\n    cause: %s" % cause) if cause else ""))
                    continue
                if action == "bisect":
                    n_bisect += 1
                    _log(config, "[to] cycle %d: forward failed (%s%s); %s"
                         "design rescue %d/%d — bisect toward last-good"
                         % (cyc, type(exc).__name__,
                            (": %s" % str(exc)[:100]) if str(exc) else "",
                            "" if failing is not None
                            else "unattributable (no motion named); ",
                            n_bisect, config.rescue_max_attempts))
                    x_eval = bisect_toward(x_eval, x_old1, 1)[0]
                    continue
                break
        if rec is None:
            _log(config, "[to] cycle %d: unreachable at the ceilings after %d "
                 "try(s) (%d design rescue(s), reduction budget %d/%d spent) "
                 "(%s); stopping on the last-good design"
                 % (cyc, n_try, n_bisect, n_reductions,
                    config.ceiling_reduce_budget,
                    type(last_exc).__name__ if last_exc is not None else "?"))
            cause, petsc_reason = failure_cause(last_exc)
            if cause:
                _log(config, "[to] cycle %d: cause: %s" % (cyc, cause))
            end_failure = {
                "cycle": int(cyc),
                "exception": (type(last_exc).__name__
                              if last_exc is not None else None),
                "cause": cause,
                "petsc_reason": petsc_reason,
                "attempts": int(n_try),
                "design_rescues": int(n_bisect),
                "reductions": int(n_reductions_cycle),
            }
            stop = "failure"
            x = x_old1.copy()
            break
        x = x_eval

        dJ_dx = filtering.chain_rule(
            model.dof_to_grid(np.asarray(dJ_drho.dat.data_ro)), rec.dproj,
            model.H, model.hs)
        dg_dx = {d: filtering.chain_rule(
            model.dof_to_grid(np.asarray(dg_drho[d].dat.data_ro)), rec.dproj,
            model.H, model.hs) for d in config.compliant_dofs}

        g_val = optimizer.se_constraints(config, rec.alpha)
        dg_val = np.vstack([dg_dx[d] for d in config.compliant_dofs])

        # Discriminator : cos(grad J, grad g)
        # at the design just evaluated — the angle that decides whether a
        # first-order DOC-for-tz trade-off exists. Near -1 at a homogeneous
        # design is the nonlinear collapse's signature; away from -1 is the
        # opening the linear regime would give. Design-level gradients.
        cos_Jg = {}
        dj_norm = float(np.linalg.norm(dJ_dx))
        for d in config.compliant_dofs:
            dg_norm = float(np.linalg.norm(dg_dx[d]))
            denom = dj_norm * dg_norm
            cos_Jg[d] = (float(np.dot(dJ_dx, dg_dx[d]) / denom)
                         if denom > 0.0 else float("nan"))

        # After a rescue the design sits nearer the last-good design, so cap the
        # next MMA step (the damp half of damp-then-bisect).
        move = config.rescue_move_limit if n_bisect else config.move_limit
        if cyc > 1:
            x_new, asy_low, asy_up = optimizer.mma_step(
                config, cyc, x, x_old1, x_old2, rec.J_obj, dJ_dx,
                g_val, dg_val, asy_low, asy_up, move=move)
        else:
            x_new = x

        # Volume free-fall damper (max_vf_drop_per_cycle, OFF by default): a path
        # control that shrinks an over-large MMA step toward the design just
        # evaluated, so the design cannot free-fall into an unsolvable near-void
        # skeleton before the β window. The problem is unchanged; only the
        # trajectory. Recorded per cycle as vf_drop_proposed / vf_shrink.
        x_new, vf_info = optimizer.volume_fraction_drop_damper(config, x_new, x)
        if vf_info["applied"]:
            _log(config, "[to] cycle %d: vf damper — proposed drop %.4f > cap "
                 "%.4f; MMA step shrunk by %.3f" %
                 (cyc, vf_info["vf_drop"], vf_info["cap"], vf_info["shrink"]))

        # Symmetry (optimise.symmetry, OFF by default): replace the design by its
        # average over the group of the named physical mirror planes. This sits
        # **after** the MMA update and the vf damper and **before** the snapshot,
        # so the projected design is the `x_next` the snapshot carries and an
        # exact resume re-enters with it. The group average is the orthogonal
        # projector onto the invariant subspace: an invariant design passes
        # through unchanged, and the vf damper (a convex combination with the
        # previous, invariant design) preserves the subspace too. Cycle 1 has no
        # MMA step (`x_new` is the design the cycle evaluated), so there the
        # projection moves that design — by at most the full range — and the
        # result is what cycle 2 evaluates, not an MMA step.
        symmetry_corr = 0.0
        symmetry_mirror = (float("nan"),) * 3
        if config.symmetry:
            x_unproj = x_new
            x_new = filtering.symmetry_project(x_new, config.n, config.symmetry)
            symmetry_corr = float(np.mean(np.abs(x_new - x_unproj)))
            # Measure the residual on the physical density of the design this
            # projection produced, not on `rec.rho_phys`, which belongs to the
            # design this cycle evaluated (cycle 1's pre-projection design,
            # later the previous cycle's). The filter and the Heaviside preserve
            # the mirror subspace for any beta, so the forced planes read ~0
            # from cycle 1 on; `z` stays free because the faces differ. One
            # sparse matvec per symmetric cycle, beside a solve.
            _, rho_next, _ = filtering.filter_project(
                x_new, model.H, model.hs, beta)
            symmetry_mirror = filtering.mirror_errors(rho_next, config.n)

        alpha = rec.alpha
        K = {m: optimizer.stiffness(alpha[m] * model.W0[m], ceilings[m])
             for m in MOTIONS}
        a_doc = np.mean([alpha[m] for m in config.doc])
        a_dof = np.mean([alpha[d] for d in config.compliant_dofs])
        rho = rec.rho_phys
        sel = a_doc / a_dof if a_dof > 0 else float("inf")
        row = {
            "cycle": cyc, "beta": beta,
            "J_obj": rec.J_obj, "sel": sel,
            "alpha_doc_mean": a_doc, "alpha_dof_mean": a_dof,
            "rho_mean": float(np.mean(rho)), "rho_std": float(np.std(rho)),
            "grey_fraction": float(np.mean((rho > 0.2) & (rho < 0.8))),
            "g_max": float(np.max(g_val)) if g_val.size else 0.0,
            "grad_norm": float(np.linalg.norm(dJ_dx)),
            "cos_Jg": (float(np.mean(list(cos_Jg.values())))
                       if cos_Jg else float("nan")),
            "forward_s": t_fwd, "adjoint_s": t_adj,
            "wall_s": time.time() - t_cyc,
            "rescue_attempts": n_bisect,
            "retry_attempts": n_try,
            "reductions_cycle": n_reductions_cycle,
            "reductions_total": n_reductions,
            # instrumentation: the peak resident set of this cycle
            # (VmHWM high-water mark, max across ranks) beside the per-motion
            # resolved step counts, so "died of memory" is separable from "the
            # ceiling was still too high" and RSS can be read against the step
            # count that drives the taped adjoint's memory.
            "peak_rss_gb": peak_rss_gb(),
            "steps_tz": len(rec.schedules.get("tz", [])),
            # Path control (max_vf_drop_per_cycle): the *proposed* mean-design
            # drop this cycle and the factor the step was shrunk by (1.0 = inert);
            # the cap itself is fixed by config and repeated for a self-contained
            # per-cycle record.
            "vf_drop_cap": float(vf_info["cap"]),
            "vf_drop_proposed": float(vf_info["vf_drop"]),
            "vf_shrink": float(vf_info["shrink"]),
            # Symmetry (optimise.symmetry): how far the projection moved the
            # design this cycle and the mirror residual of the physical density
            # of the projected design, per physical plane. NaN when symmetry is
            # off, so the columns are always present and `history.csv` alone
            # shows whether the projection ran and how much it corrected.
            "symmetry_corr": float(symmetry_corr),
            "mirror_err_x": symmetry_mirror[0],
            "mirror_err_y": symmetry_mirror[1],
            "mirror_err_z": symmetry_mirror[2],
        }
        for m in MOTIONS:
            row["alpha_%s" % m] = alpha[m]
            row["K_%s" % m] = K[m]
            row["load_%s" % m] = ceilings[m]
            # the resolved step count of every motion beside its
            # ceiling, so the memory trace can be read against each motion's
            # increment count, not just ``tz``'s.
            row["steps_%s" % m] = len(rec.schedules.get(m, []))
        for d in config.compliant_dofs:
            row["cos_Jg_%s" % d] = cos_Jg[d]
        history.append(row)
        # the per-increment force response of this cycle (adaptive ramp
        # only; empty for the fixed schedule). One small payload per motion.
        response_cycles[str(cyc)] = {
            m: [[float(f), float(w)] for f, w in rec.responses.get(m, [])]
            for m in MOTIONS}
        # With symmetry on, report how far the projection moved the design and the
        # residual mirror error of the density of the projected design: the forced
        # planes should sit at ~0, and `z` stays free because the faces differ.
        symmetry_note = ""
        if config.symmetry:
            symmetry_note = (" symmetry(corr=%.2e x=%.1e y=%.1e z=%.1e)"
                             % ((symmetry_corr,) + symmetry_mirror))
        _log(config, "[to] cycle %3d beta=%5.2f J=%+.5f sel=%.3f "
             "alpha_doc=%.4f alpha_dof=%.4f rho_std=%.3f g=%+.4f cos=%.3f "
             "|grad|=%.3e rescue=%d red=%d/%d steps_tz=%d rss=%.2fGB "
             "fwd=%.0fs adj=%.0fs "
             "wall=%.0fs ceilings=%s%s"
             % (cyc, beta, rec.J_obj, sel, a_doc, a_dof, row["rho_std"],
                row["g_max"], row["cos_Jg"], row["grad_norm"], n_bisect,
                n_reductions, config.ceiling_reduce_budget,
                row["steps_tz"], row["peak_rss_gb"], t_fwd, t_adj,
                row["wall_s"],
                ",".join("%s=%.3g" % (m, ceilings[m]) for m in MOTIONS),
                symmetry_note))

        # The cycle is now *recorded*: pin the state it was evaluated with. The
        # endgame writes its artefacts from this, not from the live ``model.W0``
        # /``ceilings``/``beta``, which a later failed cycle mutates.
        last = {"cycle": int(cyc), "beta": float(beta),
                "W0": dict(model.W0), "ceilings": dict(ceilings),
                "x": np.array(x, dtype=float)}

        # ``x_new`` is the design cycle ``cyc+1`` would evaluate (at cycle 1 the
        # evaluated design, projected if symmetry is on); store it so a resume
        # re-enters without recomputing the step.
        converged = bool(np.max(np.abs(x_new - x)) < 1e-4 and cyc > 2)
        if _is_root():
            # History *before* the snapshot: a snapshot on disk then always has
            # its own history row on disk, so a kill between the two writes can
            # never open a seam at the restart cycle (which a snapshot-first
            # order would). A partially written history.csv is replaced atomically.
            _write_history(out_dir, history)
            _write_response(out_dir, scales, response_cycles)
            save_cycle_snapshot(
                out_dir, config, cyc,
                beta=beta, rho=rho, x=x, x_next=x_new,
                x_old1_next=x, x_old2_next=x_old1,
                asy_low=asy_low, asy_up=asy_up,
                converged=converged,
                ceilings=ceilings, n_reductions=n_reductions,
                reduction_log=reduction_log,
                climb_walled=climb_walled, n_climbs=n_climbs,
                climb_log=climb_log)

        if converged:
            _log(config, "[to] converged: max |dx| < 1e-4 at cycle %d" % cyc)
            stop = "converged"
            x = x_new
            break
        x_old2 = x_old1
        x_old1 = x
        x = x_new
        cyc += 1

    # --- the endgame: describe the last *recorded* cycle -------------------
    # `ceilings` here is the end state (a failed cycle may have lowered it after
    # the last row); `last` is what the run recorded and what summary.json and
    # to_final.npz must describe, so the export, the snapshot and the history
    # row name the same design, β, α reference and loads.
    end_ceilings = dict(ceilings)
    if last is not None:
        W0_final = dict(last["W0"])
        ceilings_final = dict(last["ceilings"])
        beta_final = float(last["beta"])
        # The design the cycle *evaluated* (not the MMA step it proposed for the
        # next one, which was never solved); the field is then refiltered at the
        # recorded β, so to_final.npz is that cycle's state in every field it
        # shares with `cycle_NNN.npz`. Absent only on a resume from a snapshot
        # older than the last row — then the live design is the best available.
        if last.get("x") is not None:
            x = last["x"]
    else:                                       # no cycle completed at all
        W0_final = dict(model.W0)
        ceilings_final = dict(ceilings)
        beta_final = beta_of_cycle(config, min(cyc, config.n_cycles))
    if stop == "n_cycles" and stop_after is not None and cyc > stop_after:
        stop = "stop_after"
    end_state = {
        # the last cycle that is in history.csv — the state the artefacts above
        # describe; `failure.cycle` is the cycle that did *not* get recorded.
        "cycle": last["cycle"] if last is not None else None,
        "stopped": stop,
        "ceilings": {m: float(end_ceilings[m]) for m in MOTIONS},
        "failure": end_failure,
    }

    _, rho_final, _ = filtering.filter_project(
        x, model.H, model.hs, beta_final, config.heaviside_eta)
    if _is_root():
        write_final(out_dir, config, x=x, rho=rho_final, beta=beta_final,
                    W0=W0_final, W0_full=W0_full, ceilings=ceilings_final,
                    scales=scales)
        write_ceilings(out_dir, config, ceilings=end_ceilings, scales=scales,
                       reduction_log=reduction_log, n_reductions=n_reductions,
                       climb_log=climb_log, climb_walled=climb_walled)
        write_summary(out_dir, build_summary(
            config, cells=int(model.n_cells), history=history, W0=W0_final,
            W0_full=W0_full, ceilings=ceilings_final, beta=beta_final,
            reduction_log=reduction_log, n_reductions=n_reductions,
            climb_log=climb_log, climb_walled=climb_walled,
            end_state=end_state, first_cycle=first_cyc, resume=resume,
            resume_exact=resume_exact, init_from=init_from,
            init_from_key=init_from_key, source_cycle=source_cycle,
            stop_after=stop_after, wall_s=time.time() - t_start,
            commit=git_commit(), preset=preset))
    _log(config, "[to] end state: %s at cycle %s; artefacts describe cycle %s "
         "(beta=%.6g)"
         % (stop, end_failure["cycle"] if end_failure is not None
            else end_state["cycle"], end_state["cycle"], beta_final))
    _log(config, "[to] done: %d cycles in %.0fs -> %s"
         % (len(history), time.time() - t_start, out_dir))
    return Result(design=x, rho=rho_final, config=config, W0=W0_final,
                  scales=scales, history=history, ceilings=ceilings_final,
                  reductions=list(reduction_log))


def _is_root():
    """True on rank 0; the replicated arrays are written once, not per rank."""
    from mpi4py import MPI
    return MPI.COMM_WORLD.rank == 0


def _peak_rss_kb():
    """This process's peak resident set (``VmHWM``) in kB; -1 if unreadable.

    ``VmHWM`` is the kernel's high-water mark of resident memory, so unlike
    ``VmRSS`` it never falls — the per-cycle trace is monotone and a resumed run
    starts from its own process's mark.
    """
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1])
    except OSError:
        pass
    return -1.0


def peak_rss_gb():
    """Max peak RSS across ranks in GB ; -1 if unreadable.

    The loop's memory is the **largest** rank's, not rank 0's, so the local
    ``VmHWM`` is reduced with ``MPI.MAX``. Readable off-cluster (no MPI) it
    returns the single process's value.
    """
    local = _peak_rss_kb()
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        if comm.size > 1:
            local = comm.allreduce(local, op=MPI.MAX)
    except Exception:                                                # noqa: BLE001
        pass
    if local < 0.0:
        return -1.0
    return round(local / (1024.0 * 1024.0), 4)


def _write_history(out_dir, history):
    """Rewrite ``history.csv`` atomically (temp file + rename).

    A kill mid-write then leaves the previous, complete CSV in place rather
    than a truncated one — a resume reads a whole file or not at all.
    """
    if not history:
        return
    path = os.path.join(out_dir, "history.csv")
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _write_response(out_dir, scales, response_cycles):
    """Rewrite ``response.json`` atomically (temp file + rename).

    The per-cycle **force response** tensors : for each cycle and each
    motion, the ``[frac, W]`` pairs the adaptive probe assembled, with the motion's
    displacement ``scale`` so a reader can turn the slope into a reaction force.
    Written with the same temp-then-rename discipline as ``history.csv`` so a kill
    leaves the previous complete file. Skipped when there is nothing to write.
    """
    if not response_cycles:
        return
    payload = {"motions": list(MOTIONS), "scales": scales,
               "cycles": response_cycles}
    path = os.path.join(out_dir, "response.json")
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _load_response(out_dir):
    """Read ``response.json`` back (a resume continues the curve, not restarts it)."""
    path = os.path.join(out_dir, "response.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as fh:
            return json.load(fh).get("cycles", {})
    except (ValueError, OSError):
        return {}



def _log(config, message):
    from mpi4py import MPI
    if MPI.COMM_WORLD.rank == 0:
        print(message, flush=True)
