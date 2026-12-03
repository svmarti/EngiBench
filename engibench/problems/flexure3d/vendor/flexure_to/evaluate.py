"""Forward-only FEA of a frozen density field — the as-printed geometry.

Print export turns the optimiser's *continuum* field into a **binary** cell set
(``rho >= cutoff``, default 0.5) and the part is printed from that set. But every
number the pipeline stores — ``history.csv``'s ``alpha_<axis>`` / ``K_<axis>``,
``response.json``'s force curve — was computed on the continuum field, where the
intermediate cells still carry a blended modulus
(``E = E_void + rho (E_solid - E_void)``, :mod:`flexure_to.material`). This module
re-solves the six motions on the **frozen** field (no tape, no optimiser, no
filter/projection) so the printed design's response — and its change against the
continuum — can be read.

Public interface
----------------
``binarise`` · ``export_mask`` · ``field_metrics`` · ``evaluate_field`` ·
``compare`` · ``config_from_summary`` · ``run_evaluation`` (the
``flexure_to.cli evaluate`` run mode). ``exported_geometry``, ``check_state``,
``endpoint_force`` and ``endpoint_span`` are the smaller pieces those are built
from.

``numpy`` is needed for the field helpers and the config reconstruction (and it
is optional at import time, so the package still imports on a bare ``python3``);
``export_mask`` / ``exported_geometry`` additionally need ``scipy`` through
:mod:`flexure_to.export`. The Firedrake path lives in :func:`evaluate_field` /
:func:`run_evaluation` and imports its machinery lazily.

The run's physics is the pair ``(geometric_nonlinear, material_nonlinear)``.
V1.1 records both switches *and* the derived ``regime`` label in
``summary.json``; older runs recorded only the label. :func:`config_from_summary`
reads whichever is there and refuses a summary whose two statements disagree —
a printed-vs-continuum delta computed under the wrong physics would be a
difference of physics, not of geometry.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from typing import Dict, Optional, Tuple

try:  # keep the module importable without numpy (mirrors flexure_to.export)
    import numpy as np
except Exception:  # pragma: no cover - exercised only on a bare interpreter
    np = None

from .config import ALL_DOFS, MOTIONS, Config


class EvaluationError(ValueError):
    """The evaluator refused its input (a config error, not an internal bug)."""


#: The printed entry is exact 0/1, and its KSP could not reach the continuum
#: run's ``linear_rtol`` on that contrast: the full-load probe failed at
#: ``1e-8`` on every motion, while a 1 % probe converged at ``1e-6`` (the
#: full-load artefact is the confirmation). These are named, not hidden: a run
#: tighter than either value is relaxed for the printed entry only, while a
#: looser run setting wins.
PRINTED_LINEAR_RTOL = 1e-6
PRINTED_LINEAR_MAX_IT = 1000


def printed_solver_settings(config: Config) -> Dict[str, float]:
    """The effective linear-solver settings for the printed entry.

    ``max`` is deliberate in both keys: the printed solve gets a reachable
    tolerance only where the run's own setting is tighter, and a run that is
    already looser (or allows more iterations) keeps its own value.
    """
    return {
        "linear_rtol": max(float(config.linear_rtol), PRINTED_LINEAR_RTOL),
        "linear_max_it": max(int(config.linear_max_it), PRINTED_LINEAR_MAX_IT),
    }


def _portable(path: Optional[str], run_dir: str) -> Optional[str]:
    """A path as the run sees it, so the report ships with the run.

    An artefact that records an absolute path from the machine that ran it
    cannot be committed to a portable tree; a reader needs the name, not the
    machine. Paths inside the run directory become relative (``.`` for the
    directory itself), anything else falls back to its basename.
    """
    if not path:
        return path
    root = os.path.abspath(run_dir)
    full = os.path.abspath(path)
    try:
        rel = os.path.relpath(full, root)
    except ValueError:          # different drive on Windows
        return os.path.basename(full)
    return rel if not rel.startswith("..") else os.path.basename(full)


# ---------------------------------------------------------------------------
# Pure-numpy field helpers (unit-tested on the host, no Firedrake)
# ---------------------------------------------------------------------------


def _require_numpy():
    if np is None:  # pragma: no cover - bare interpreter only
        raise RuntimeError("flexure_to.evaluate needs numpy")


def binarise(rho_grid, cutoff: float):
    """The raw printed cell set: ``rho >= cutoff`` -> 1, else 0.

    ``rho_grid`` is the run's saved ``(n, n, n)`` field (its layout is the mesh's
    grid order; ``rho_grid.reshape(-1)`` is what ``Model.set_rho_grid`` wants), so
    the result has the same shape and layout and feeds the FEA unchanged.
    """
    _require_numpy()
    return (np.asarray(rho_grid, dtype=np.float64) >= float(cutoff)).astype(np.float64)


def exported_geometry(rho_grid, cutoff: float, *, pitch: float = 1.0,
                      fixed_face: str = "zmin", moved_face: str = "zmax"):
    """The exporter's kept geometry at ``cutoff`` — the cells the ``.3mf`` has.

    The raw threshold set **plus** ``export.isosurface``'s diagonal-contact
    repair and fixed->moved load-path component cull. ``pitch`` is the element
    size in millimetres (``cube_size_mm / n``), so the gate's millimetre checks
    are meaningful.
    """
    _require_numpy()
    from . import export

    geom = export.isosurface(
        rho_grid, level=float(cutoff), pitch=float(pitch),
        resolve_diagonals=True, smooth=0, keep_load_path=True,
        fixed_face=fixed_face, moved_face=moved_face)
    if not np.asarray(geom.solid).any():
        raise ValueError(
            "the exporter's kept set at cutoff %g is empty; nothing to solve"
            % float(cutoff))
    return geom


def export_mask(rho_grid, cutoff: float, *, fixed_face: str = "zmin",
                moved_face: str = "zmax"):
    """The cell set the exporter actually keeps, in the run's grid layout.

    Returns a ``(n, n, n)`` array in the same layout as ``rho_grid``
    (``Geometry.solid`` is ``(nx, ny, nz)``; the saved field is
    ``(nz, ny, nx)``, so it is transposed back here).
    """
    geom = exported_geometry(rho_grid, cutoff, fixed_face=fixed_face,
                             moved_face=moved_face)
    return np.transpose(np.asarray(geom.solid), (2, 1, 0)).astype(np.float64)


def field_metrics(field, cutoff: float = 0.5) -> Dict[str, float]:
    """``rho_mean`` / ``rho_std`` / ``solid_fraction`` of a field (any layout).

    ``solid_fraction`` counts cells at or above the evaluated print ``cutoff``,
    so the continuum entry and the printed entry are measured on the same
    threshold (the printed entry is already binary, so for ``raw`` the two
    necessarily agree; for ``export`` the repair and cull show up as a change).
    """
    _require_numpy()
    f = np.asarray(field, dtype=np.float64)
    return {
        "rho_mean": float(f.mean()),
        "rho_std": float(f.std()),
        "solid_fraction": float(np.mean(f >= float(cutoff))),
    }


def _endpoint_points(response):
    """The usable ``(fraction, energy)`` points of a response, sorted."""
    points = []
    for frac, energy in response or ():
        try:
            t, w = float(frac), float(energy)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and math.isfinite(w) and t > 0.0:
            points.append((t, w))
    points.sort()
    return points


def _quadratic_tangent(points, scale: float) -> Optional[float]:
    """The last-three-point tangent, or ``None`` when the fit is degenerate."""
    if len(points) < 3:
        return None
    (t0, w0), (t1, w1), (t2, w2) = points[-3:]
    x0, x1, x2 = t0 * scale, t1 * scale, t2 * scale
    d0 = (x0 - x1) * (x0 - x2)
    d1 = (x1 - x0) * (x1 - x2)
    d2 = (x2 - x0) * (x2 - x1)
    if d0 == 0.0 or d1 == 0.0 or d2 == 0.0:
        return None
    return float(w0 * (x2 - x1) / d0
                 + w1 * (x2 - x0) / d1
                 + w2 * (2.0 * x2 - x0 - x1) / d2)


def endpoint_force(response, scale: float) -> Optional[float]:
    """Reaction force at the driven face: ``dW/d(scale * t)`` at the end.

    ``response`` is the probe's ``[(frac, W), ...]`` (``W`` in mJ = N*mm), so the
    slope gives N for a translation and N*mm for a rotation.

    A backward difference over the last step is only a *chord*, and the adaptive
    ramp's last step is whatever remains of the path (18.75 % of it by default),
    which biases the chord low by half the step — enough to turn the secant into
    a fake "terminal force" on every motion whose ramp did not subdivide. A
    quadratic through the last three points is a tangent to second order, so it
    is used whenever three points exist; the chord is the two-point fallback.
    ``None`` when fewer than two points are usable.

    Kept numerically identical to ``tools/force_target.end_force`` — the tool is
    stdlib-only and cannot import this module, so a test pins the two together.
    """
    if response is None or scale <= 0.0:
        return None
    points = _endpoint_points(response)
    if len(points) < 2:
        return None
    tangent = _quadratic_tangent(points, scale)
    if tangent is not None:
        return tangent
    (t1, w1), (t0, w0) = points[-1], points[-2]
    dd = (t1 - t0) * float(scale)
    if dd <= 0.0:
        return None
    return float((w1 - w0) / dd)


#: Two endpoint-force estimates are comparable only when the strokes their fits
#: cover are within this ratio.
FORCE_SPAN_RATIO = 2.0


def endpoint_span(response, scale: float) -> Optional[float]:
    """The stroke the :func:`endpoint_force` estimate covers, in mm or rad.

    The span follows the fit ``endpoint_force`` actually used: the last three
    points when their quadratic is non-degenerate, otherwise the last two. Two
    ramps that ended on different steps can produce forces that are not
    comparable even when both estimates are valid; recording the span makes that
    visible instead of letting ``F_rel`` imply a like-for-like comparison.
    """
    if response is None or scale <= 0.0:
        return None
    points = _endpoint_points(response)
    if len(points) < 2:
        return None
    first = -3 if _quadratic_tangent(points, scale) is not None else -2
    span = (points[-1][0] - points[first][0]) * float(scale)
    return span if span > 0.0 else None


# ---------------------------------------------------------------------------
# Config reconstruction from the run's summary.json (numpy-only, testable)
# ---------------------------------------------------------------------------

#: Summary keys that are a straight copy onto a :class:`Config` field.
#: ``regime`` is absent by design: it is a read-only label over the two
#: switches (``config.regime``), so it is translated, never assigned.
_SUMMARY_FIELDS = (
    "n", "compliant_dofs", "translation_load_mm", "translation_load_by_motion",
    "rotation_load_rad", "filter_radius", "beta_end_value", "load_ramp",
    "n_cycles", "material_law", "max_vf_drop_per_cycle",
    "rescue_max_attempts",
)

#: The four quadrants a regime label can name. Mirrors ``Config.regime``:
#: ``(True, True) -> finite``, ``(False, False) -> linear``, and the two mixed
#: quadrants get their own label.
_REGIME_QUADRANTS = {
    "finite": (True, True),
    "linear": (False, False),
    "geo-only": (True, False),
    "mat-only": (False, True),
}


def _coerce_ramp(value):
    """JSON ''{dof: [start, n]}'' -> Config's ``{dof: (start, n)}``."""
    if not isinstance(value, dict):
        return value
    return {k: (float(v[0]), int(v[1])) if isinstance(v, (list, tuple)) else v
            for k, v in value.items()}


def _physics_from_summary(summary: dict) -> Optional[Tuple[bool, bool]]:
    """The run's ``(geometric, material)`` physics as its summary states it.

    Reads the two switches when present and the derived ``regime`` label when
    present, then holds them against each other. ``None`` means the summary
    records no physics at all (a run from before the split, or no summary), in
    which case the caller falls back to the :class:`Config` defaults.

    Raises :class:`ValueError` when the summary names physics it cannot mean:
    an unknown label, half a switch pair, or a label that contradicts the
    switches. Guessing here would solve the printed field under different
    physics than the run used, and the delta would be attributed to geometry.
    """
    geo = summary.get("geometric_nonlinear")
    mat = summary.get("material_nonlinear")
    if (geo is None) != (mat is None):
        raise ValueError(
            "summary.json records only one of geometric_nonlinear=%r and "
            "material_nonlinear=%r; the run's physics is a pair, so half of it "
            "cannot be applied" % (geo, mat))
    pair = None if geo is None else (bool(geo), bool(mat))

    label = summary.get("regime")
    if label is None:
        return pair
    named = _REGIME_QUADRANTS.get(str(label))
    if named is None:
        raise ValueError(
            "summary.json names regime %r, which is not one of %s; the "
            "evaluator cannot tell which physics the run solved"
            % (label, ", ".join(sorted(_REGIME_QUADRANTS))))
    if pair is not None and pair != named:
        raise ValueError(
            "summary.json disagrees with the state it records: regime=%r means "
            "(geometric_nonlinear, material_nonlinear) = %r, but the summary "
            "says %r. Refusing to guess which physics to solve — regenerate the "
            "summary, or correct the conflicting field."
            % (label, named, pair))
    return pair if pair is not None else named


def check_state(summary: dict, state: dict) -> Optional[Tuple[bool, bool]]:
    """Refuse when ``summary.json`` and the run's own ``run.yaml`` disagree.

    ``state`` is the run file's resolved dotted settings
    (``params.resolved_settings``). Only the facts the evaluator cannot
    reconstruct from elsewhere are checked: the mesh size and the two physics
    switches. A disagreement means one of the two files is stale, and the
    printed FEA would either solve a different mesh or the wrong physics.

    A missing summary (a bare snapshot) or a state without the keys is not a
    disagreement: there is nothing to hold against anything.
    """
    pair = _physics_from_summary(summary)
    if not state or not summary:
        return pair
    geo = state.get("material.geometric_nonlinear")
    mat = state.get("material.material_nonlinear")
    if pair is not None and geo is not None and mat is not None:
        stated = (bool(geo), bool(mat))
        if stated != pair:
            raise ValueError(
                "summary.json and run.yaml disagree on the physics: the "
                "summary says (geometric, material) = %r, run.yaml says %r. "
                "Re-run from the run file that produced the summary."
                % (pair, stated))
    n_summary = summary.get("n")
    n_state = state.get("mesh.n")
    if n_summary is not None and n_state is not None \
            and int(n_summary) != int(n_state):
        raise ValueError(
            "summary.json and run.yaml disagree on the mesh: summary n=%d, "
            "run.yaml mesh.n=%d" % (int(n_summary), int(n_state)))
    return pair


def config_from_summary(summary: dict, overrides: Optional[dict] = None) -> Config:
    """Build the run's :class:`Config` from its ``summary.json`` (+ overrides).

    A summary written since the resolved-settings change carries ``settings``,
    the whole run file as dotted keys. That record is resolved through
    :mod:`flexure_to.params` — the same resolver :command:`run` uses — so a
    printed-part re-solve sees the run's material, mesh and solver settings,
    not this tree's defaults. Older summaries have no ``settings``; for those
    :data:`_SUMMARY_FIELDS` stays the fallback.

    In both paths the top-level ``compliant_dofs`` and ``cap`` records win over
    the settings, and the physics switches still come from the validated
    top-level pair (or legacy ``regime`` label). ``overrides`` are applied last,
    so an explicit CLI override always wins.
    """
    from . import params

    kwargs: Dict[str, object] = {}
    settings = summary.get("settings")
    if isinstance(settings, dict) and settings:
        config, _ = params.resolve_mapping(settings)
    else:
        config = Config()
        for key in _SUMMARY_FIELDS:
            if summary.get(key) is not None:
                kwargs[key] = summary[key]
        if "translation_load_by_motion" in kwargs:
            kwargs["translation_load_by_motion"] = {
                k: float(v) for k, v in kwargs["translation_load_by_motion"].items()}
        if "translation_load_ramp" in summary:
            kwargs["translation_load_ramp"] = _coerce_ramp(
                summary["translation_load_ramp"])
        elif summary.get("translation_ramp_start"):
            # Older runs: ``translation_ramp_start`` ({dof: start_mm}) and a single
            # ``translation_ramp_end_cycle``. Same interpolation as
            # ``Config.translation_load_of_cycle``: cycle 1 is ``start``, the full
            # value is reached at ``end_cycle``. Ignoring these ran the motion at the
            # full load the design was never solved at — and the ramp diverged.
            starts = summary["translation_ramp_start"]
            end = summary.get("translation_ramp_end_cycle")
            n_ramp = int(end) if end else int(
                kwargs.get("n_cycles", Config().n_cycles))
            kwargs["translation_load_ramp"] = {
                d: (float(v), n_ramp) for d, v in starts.items()}

    # The top-level record stays authoritative for these three: the cap is
    # partial runtime state, the compliant set is the run's design choice, and
    # the switch pair is validated against ``regime`` before either is applied.
    if summary.get("compliant_dofs") is not None:
        compliant = summary["compliant_dofs"]
        kwargs["compliant_dofs"] = (tuple(compliant)
                                    if isinstance(compliant, list) else compliant)
    cap = summary.get("cap")
    if isinstance(cap, dict) and cap:
        constraints = list(config.se_constraints)
        for dof, val in cap.items():
            constraints[ALL_DOFS.index(dof)] = float(val)
        kwargs["se_constraints"] = tuple(constraints)

    pair = _physics_from_summary(summary)
    if pair is not None:
        kwargs["geometric_nonlinear"], kwargs["material_nonlinear"] = pair

    kwargs.update(overrides or {})
    return config.with_overrides(**kwargs)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _finite(value) -> Optional[float]:
    """``float(value)`` or ``None`` when it is not finite (a failed motion)."""
    v = float(value)
    return v if np.isfinite(v) else None


def _summarise(config, W, W0, loads, response, metrics, iters) -> dict:
    """One field's report entry from its energies, loads and response.

    ``alpha = W / W0`` and ``K = 2 W / load**2`` both use the amplitude the
    motion was solved at (``loads``, the run's own per-cycle ceiling), which is
    the same basis ``history.csv`` records — so a continuum entry and the run's
    own row are directly comparable.
    """
    from . import optimizer

    alpha = {m: _finite(W[m] / W0[m]) for m in MOTIONS}
    K = {m: _finite(optimizer.stiffness(W[m], loads[m])) for m in MOTIONS}
    F: Dict[str, Optional[float]] = {
        m: endpoint_force(response.get(m, []), loads[m]) for m in MOTIONS}
    F_span: Dict[str, Optional[float]] = {
        m: endpoint_span(response.get(m, []), loads[m]) for m in MOTIONS}
    J_obj = (None if any(alpha[m] is None for m in MOTIONS)
             else float(optimizer.se_objective(config, alpha)))
    missing = [m for m in MOTIONS if alpha[m] is None]
    sel = _sel(alpha, config.compliant_dofs)
    if sel is not None:
        sel_reason = None
    elif missing:
        sel_reason = ("no mean over a partial set: %s did not solve"
                      % ", ".join(missing))
    elif not [d for d in ALL_DOFS if d not in config.compliant_dofs]:
        sel_reason = "no mean: the DOC set is empty"
    else:
        sel_reason = "no mean: the compliant mean is not positive"
    return {
        "W": {m: _finite(W[m]) for m in MOTIONS},
        "alpha": alpha, "K": K, "F": F, "F_span": F_span,
        "sel": sel, "sel_reason": sel_reason,
        "complete": not missing,
        "J_obj": J_obj,
        "iters": int(iters),
        **metrics,
        "response": {m: [[float(t), float(w)] for t, w in response.get(m, [])]
                     for m in MOTIONS},
    }


def _sel(alpha: Dict[str, Optional[float]], compliant_dofs=None) -> Optional[float]:
    """``mean(alpha_DOC) / mean(alpha_compliant)`` (the run's ``sel``).

    The means are defined over the whole DOC and compliant sets. A partial set
    has a different denominator, so it is not a mean of the quantity the run
    reports: when any member did not solve, the result is ``None`` and
    ``entry['sel_reason']`` names the missing motions. ``None`` also when the
    compliant mean is not positive.
    """
    compliant = tuple(compliant_dofs or Config().compliant_dofs)
    doc = [d for d in ALL_DOFS if d not in compliant]
    missing = [d for d in doc + list(compliant) if alpha.get(d) is None]
    if missing:
        return None
    a_doc = [alpha[d] for d in doc]
    a_dof = [alpha[d] for d in compliant]
    if not a_dof or not a_doc:
        return None
    m_dof = sum(a_dof) / len(a_dof)
    return (sum(a_doc) / len(a_doc)) / m_dof if m_dof > 0 else None


def _spans_comparable(span_a, span_b) -> bool:
    """Whether two endpoint-force spans are within :data:`FORCE_SPAN_RATIO`."""
    if span_a is None or span_b is None:
        return False
    a, b = float(span_a), float(span_b)
    if a <= 0.0 or b <= 0.0:
        return False
    return max(a, b) / min(a, b) <= FORCE_SPAN_RATIO


def _entry_partial(entry: dict) -> list:
    """Motions missing an ``alpha`` or recorded as failed in one field entry."""
    alpha = entry.get("alpha") or {}
    missing = {m for m in MOTIONS if alpha.get(m) is None}
    missing.update(m for m in (entry.get("failures") or {}) if m in MOTIONS)
    return sorted(missing)


def compare(continuum: dict, printed: dict) -> dict:
    """The delta ``printed`` vs ``continuum`` for the headline numbers.

    Every entry is ``None`` where a motion's printed forward did not solve. A
    comparison whose either side is partial carries ``complete: false`` and
    names the missing motions; the aggregate ``sel_rel`` is then ``None``
    rather than a ratio of two differently-sized means.
    """
    partial = sorted(set(_entry_partial(continuum))
                     | set(_entry_partial(printed)))
    sel_reason = None
    if partial:
        sel_reason = ("comparison is partial: %s did not solve"
                      % ", ".join(partial))
    elif continuum.get("sel") is None or printed.get("sel") is None:
        reasons = ["%s: %s" % (label, entry.get("sel_reason") or "no sel")
                   for label, entry in (("continuum", continuum),
                                        ("printed", printed))
                   if entry.get("sel") is None]
        sel_reason = "; ".join(reasons)
    delta: Dict[str, object] = {
        "sel_rel": (None if partial
                    else _rel(printed.get("sel"), continuum.get("sel"))),
        "sel_reason": sel_reason,
        "solid_fraction": printed["solid_fraction"] - continuum["solid_fraction"],
        "alpha": {}, "K_rel": {}, "W_rel": {}, "F_rel": {},
        "complete": not partial,
        "incomplete_motions": partial,
    }
    continuum_span = continuum.get("F_span") or {}
    printed_span = printed.get("F_span") or {}
    delta["F_span"] = {
        "continuum": {m: continuum_span.get(m) for m in MOTIONS},
        "printed": {m: printed_span.get(m) for m in MOTIONS},
    }
    delta["force_comparable"] = {
        m: _spans_comparable(continuum_span.get(m), printed_span.get(m))
        for m in MOTIONS}
    continuum_alpha = continuum.get("alpha") or {}
    printed_alpha = printed.get("alpha") or {}
    continuum_K = continuum.get("K") or {}
    printed_K = printed.get("K") or {}
    continuum_W = continuum.get("W") or {}
    printed_W = printed.get("W") or {}
    continuum_F = continuum.get("F") or {}
    printed_F = printed.get("F") or {}
    for m in MOTIONS:
        delta["alpha"][m] = _diff(printed_alpha.get(m), continuum_alpha.get(m))
        delta["K_rel"][m] = _rel(printed_K.get(m), continuum_K.get(m))
        delta["W_rel"][m] = _rel(printed_W.get(m), continuum_W.get(m))
        delta["F_rel"][m] = _rel(printed_F.get(m), continuum_F.get(m))
    return delta


def _diff(value, base) -> Optional[float]:
    if value is None or base is None:
        return None
    return float(value) - float(base)


def _rel(value, base) -> Optional[float]:
    if value is None or base in (None, 0):
        return None
    return float(value) / float(base) - 1.0


def _history_cross_check(row: dict, continuum: dict,
                         cycle: Optional[int] = None) -> Optional[dict]:
    """The continuum entry against the run's own ``history.csv`` row.

    ``None`` when the row records no finite ``alpha_<motion>`` to compare, so a
    legacy or failed row skips the guard rather than raising over an empty
    sequence. Otherwise the worst absolute relative difference decides ``ok``.
    """
    check = {}
    for m in MOTIONS:
        try:
            stored_a = float(row.get("alpha_%s" % m, "nan"))
            stored_k = float(row.get("K_%s" % m, "nan"))
        except (TypeError, ValueError):
            continue
        value = continuum["alpha"][m]
        stiffness = continuum["K"][m]
        rel_a = (value / stored_a - 1.0
                 if value is not None and np.isfinite(stored_a)
                 and stored_a != 0.0 else None)
        rel_k = (stiffness / stored_k - 1.0
                 if stiffness is not None and np.isfinite(stored_k)
                 and stored_k != 0.0 else None)
        entry = {"history_alpha": stored_a, "continuum_alpha": value,
                 "alpha_rel": rel_a}
        if rel_k is not None:
            entry.update({"history_K": stored_k,
                          "continuum_K": stiffness, "K_rel": rel_k})
        check["alpha_%s" % m] = entry
    rels = [abs(v["alpha_rel"]) for v in check.values()
            if v["alpha_rel"] is not None]
    if not rels:
        return None
    worst = max(rels)
    return {
        "cycle": int(float(row.get("cycle", cycle or 0))),
        "per_motion": check, "worst_rel": worst,
        "ok": bool(worst <= 1e-3),
    }


def _read_history_row(run_dir: str, cycle: Optional[int]) -> Optional[dict]:
    """The per-cycle ``history.csv`` row for ``cycle`` (else the last row).

    A requested cycle that the file does not record is refused: substituting
    another row would evaluate the field at that row's loads and ``W0`` while
    reporting the requested cycle, and the cross-check would still pass.
    """
    path = os.path.join(run_dir, "history.csv")
    if not os.path.isfile(path):
        return None
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    if not rows:
        return None
    if cycle is None:
        return rows[-1]
    for row in rows:
        try:
            if int(float(row.get("cycle", "nan"))) == int(cycle):
                return row
        except (TypeError, ValueError):
            continue
    raise EvaluationError(
        "%s has no row for cycle %d; the loads and W0 of another cycle cannot "
        "stand in for it" % (path, int(cycle)))


def _loads_from_row(row, fallback: dict) -> Dict[str, float]:
    """The per-motion amplitude a history row was solved at.

    ``history.csv`` records the loop's prescribed amplitude per motion
    (``load_<axis>``), which is the mutable ceiling — the exact load the run's
    ``alpha``/``K`` were computed at. ``fallback`` (the config's load for the
    cycle) covers a legacy row without those cells.
    """
    loads = {}
    for m in MOTIONS:
        try:
            value = float(row.get("load_%s" % m, "nan")) if row else float("nan")
        except (TypeError, ValueError):
            value = float("nan")
        loads[m] = float(value) if np.isfinite(value) and value > 0.0 \
            else float(fallback[m])
    return loads


def _w0_from_history(row) -> Optional[dict]:
    """The six solid-reference energies from a history row's ``W0_<axis>`` cells.

    Returns ``None`` unless every motion's cell is present, finite and positive
    (a legacy run without the columns, or a diverged reference), so the caller
    falls back to the run's tabulated reference or recomputes.
    """
    if not row:
        return None
    out = {}
    for m in MOTIONS:
        try:
            value = float(row.get("W0_%s" % m, "nan"))
        except (TypeError, ValueError):
            return None
        if not np.isfinite(value) or value <= 0.0:
            return None
        out[m] = value
    return out


def _w0_from_grid(run_dir: str, loads: dict) -> Optional[dict]:
    """``W0`` read off the run's tabulated ``w0_grid.json`` at ``loads``.

    This is the run's own basis at *any* cycle (the loop reads alpha's
    reference off the same grid, exactly, because every ceiling is a grid
    point). ``None`` when the file is absent or a load is not a grid point —
    a ramped amplitude, for instance.
    """
    path = os.path.join(run_dir, "w0_grid.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as fh:
            grid = json.load(fh).get("motions", {})
    except (OSError, ValueError, AttributeError):
        return None
    out = {}
    for m in MOTIONS:
        entry = grid.get(m)
        if not isinstance(entry, dict):
            return None
        for load, w0 in zip(entry.get("loads", []), entry.get("W0", [])):
            if abs(float(load) - float(loads[m])) <= 1e-9 * max(
                    1.0, abs(float(loads[m]))):
                if not np.isfinite(float(w0)) or float(w0) <= 0.0:
                    return None
                out[m] = float(w0)
                break
        else:
            return None
    return out


def _w0_from_summary(summary: dict, loads: dict) -> Optional[dict]:
    """The summary's ``W0`` — valid only when it was read at these loads.

    ``summary.json``'s ``W0`` is the last recorded cycle's, read off the grid at
    that cycle's ceilings; it is the right basis only when the evaluated loads
    are those ceilings.
    """
    w0 = summary.get("W0")
    ceilings = summary.get("ceilings")
    if not isinstance(w0, dict) or not isinstance(ceilings, dict):
        return None
    out = {}
    for m in MOTIONS:
        try:
            value = float(w0[m])
            ceiling = float(ceilings[m])
        except (KeyError, TypeError, ValueError):
            return None
        if abs(ceiling - float(loads[m])) > 1e-9 * max(1.0, abs(float(loads[m]))):
            return None
        if not np.isfinite(value) or value <= 0.0:
            return None
        out[m] = value
    return out


# ---------------------------------------------------------------------------
# The Firedrake evaluation
# ---------------------------------------------------------------------------


def _flat_field(rho_grid, cutoff, geometry, rho_floor: float = 0.0):
    """A grid-ordered flat field for ``Model.set_rho_grid`` from a saved field.

    ``cutoff is None`` keeps the field as given (the continuum); otherwise the
    cells are binarised (``geometry='raw'``) or the exporter's repaired/culled
    set is used (``geometry='export'``). ``rho_floor`` lifts the binarised void
    to the printed solve's density floor (the continuum's ``optimise.x_min`` by
    default); it never touches the continuum entry.
    """
    _require_numpy()
    rho = np.asarray(rho_grid, dtype=np.float64)
    if cutoff is None:
        return rho.reshape(-1)
    if geometry == "raw":
        mask = binarise(rho, cutoff)
    elif geometry == "export":
        mask = export_mask(rho, cutoff)
    else:
        raise ValueError("unknown eval geometry %r (raw|export)" % geometry)
    if rho_floor > 0.0:
        mask = np.maximum(mask, float(rho_floor))
    return mask.reshape(-1)


def _log(message: str):
    """Print on rank 0 only (the eval runs under MPI on Euler)."""
    try:
        from mpi4py import MPI
        if MPI.COMM_WORLD.rank != 0:
            return
    except Exception:                                                    # noqa: BLE001
        pass
    print(message, flush=True)


def evaluate_field(model, rho_grid, *, cutoff=None, geometry: str = "raw",
                   cycle: Optional[int] = None, loads: Optional[dict] = None,
                   label: Optional[str] = None,
                   W0: Optional[dict] = None,
                   solid_cutoff: Optional[float] = None,
                   rho_floor: float = 0.0) -> dict:
    """Solve the six motions on a frozen field (Firedrake, no tape).

    ``W0`` is the six solid-reference energies used to normalise ``alpha``; it
    defaults to ``model.W0``. ``cutoff=None`` evaluates the field as given (the
    continuum); a cutoff binarises it. ``loads`` is the per-motion prescribed
    amplitude (the run's own ceilings); it defaults to the config's load for
    ``cycle``. ``solid_cutoff`` is the print threshold the reported
    ``solid_fraction`` counts against (default: ``cutoff``, or 0.5 for the
    continuum entry, which has no binarising cutoff of its own). ``rho_floor``
    is the printed solve's minimum density, applied to the binarised void.
    """
    from . import solver

    config = model.config
    W0 = W0 if W0 is not None else model.W0
    if W0 is None:
        raise RuntimeError("pass W0=... or set model.W0 before evaluate_field")
    if loads is None:
        loads = {m: float(solver.motion_load(config, m, cycle)) for m in MOTIONS}
    if solid_cutoff is None:
        solid_cutoff = 0.5 if cutoff is None else float(cutoff)
    flat = _flat_field(rho_grid, cutoff, geometry, rho_floor)
    model.set_rho_grid(flat)
    for motion in model.motions.values():
        motion.reset_cache()
    _log("[eval] field %s: %d cells, solid (rho>=%g) = %.4f"
         % (label or geometry, flat.size, float(solid_cutoff),
            float(np.mean(flat >= float(solid_cutoff)))))

    W, response, iters = {}, {}, 0
    failures: Dict[str, dict] = {}
    for name in MOTIONS:
        motion = model.motions[name]
        scale = float(loads[name])
        t_m = time.time()
        try:
            if config.load_ramp == "adaptive":
                _, se, it, resp = motion.forward_adaptive(
                    scale, config.ramp_dt0, config.ramp_dt_min,
                    config.ramp_dt_max, config.ramp_grow)
            else:
                se, it = motion.forward(scale, config.load_steps_for(name))
                resp = []
            W[name] = float(se)
            response[name] = resp
            iters += int(it)
            _log("[eval]   %-4s load=%.4g W=%.7g (%d incr, %.0fs)"
                 % (name, scale, W[name], len(resp) or 0, time.time() - t_m))
        except Exception as exc:                                         # noqa: BLE001
            # The frozen (especially binarised) field can be harder than the
            # continuum: a motion the run reached — with its design-only rescue —
            # may be unsolvable here. That *is* a printed-vs-continuum result, so
            # record it and evaluate the other five rather than aborting.
            frac = float(getattr(exc, "frac", 0.0))
            failures[name] = {
                "error": type(exc).__name__, "reached_frac": frac,
                "message": str(exc)[:240]}
            W[name] = float("nan")
            response[name] = []
            _log("[eval]   %-4s FAILED (%s) at load frac=%.4g — %s"
                 % (name, type(exc).__name__, frac, str(exc)[:120]))

    entry = _summarise(config, W, W0, loads, response,
                       field_metrics(flat, solid_cutoff), iters)
    entry["loads"] = {m: float(loads[m]) for m in MOTIONS}
    entry["failures"] = failures
    return entry


# ---------------------------------------------------------------------------
# The run mode
# ---------------------------------------------------------------------------


def _run_config(run_dir: str, summary: dict, overrides: Optional[dict] = None):
    """``(config, config_source, state_source, run_file)`` for a run directory.

    ``summary.json`` is the primary record. When it is absent, the ``run.yaml``
    beside the snapshot rebuilds the run's physics, mesh and loads; the
    :class:`Config` defaults are a *different* run, so with neither file the
    evaluation is refused rather than solved under them.
    """
    from . import params

    run_file = os.path.join(run_dir, "run.yaml")
    has_run_file = os.path.isfile(run_file)
    try:
        if summary:
            config = config_from_summary(summary, overrides)
            config_source = ("summary.json + CLI overrides" if overrides
                             else "summary.json")
            state_source = ""
            if has_run_file:
                # The run file beside the summary is the state the summary
                # describes; a disagreement means one of the two is stale.
                _, state = params.resolve(run_file)
                check_state(summary, state)
                state_source = os.path.abspath(run_file)
            return config, config_source, state_source, run_file
        if has_run_file:
            config, _ = params.resolve(run_file)
            if overrides:
                config = config.with_overrides(**overrides)
            return (config,
                    "run.yaml + CLI overrides" if overrides else "run.yaml",
                    os.path.abspath(run_file), run_file)
        raise EvaluationError(
            "cannot reconstruct the run: %s has no summary.json and no "
            "run.yaml, so its physics, mesh and loads are unknown. Evaluate a "
            "run directory, or put run.yaml beside the snapshot." % run_dir)
    except EvaluationError:
        raise
    except ValueError as exc:            # ConfigError, check_state, resolve
        raise EvaluationError(str(exc)) from exc


def _exit_code(mismatch: bool, incomplete: bool) -> int:
    """The stable code for the evaluator's two non-success outcomes.

    A history mismatch means the reconstruction is wrong (``2``, configuration);
    a motion that did not reach its load is a failed solve (``3``).
    """
    from .cli import EXIT_CONFIG, EXIT_SOLVE_FAILED

    if mismatch:
        return EXIT_CONFIG
    if incomplete:
        return EXIT_SOLVE_FAILED
    return 0


def _check_snapshot_cycle(run_dir: str, snapshot: str, cycle: Optional[int],
                          key: str = "rho_grid") -> None:
    """Refuse ``--from`` when it is not the field of the requested ``--cycle``.

    ``--cycle N`` also selects the history row whose loads and ``W0`` are used.
    If the explicit snapshot differs from ``cycle_NNN.npz``, that row describes
    another design and the continuum guard would be comparing two designs rather
    than catching a reconstruction error; refuse before paying for the solve.
    """
    if cycle is None:
        return
    cycle_path = os.path.join(run_dir, "cycle_%03d.npz" % int(cycle))
    if not os.path.isfile(cycle_path) or os.path.abspath(cycle_path) == \
            os.path.abspath(snapshot):
        return
    from . import export

    try:
        stored = export.load_density(cycle_path, key=key)
        given = export.load_density(snapshot, key=key)
    except export.ExportError:
        return                       # the field loader reports the real error
    if np.asarray(given).shape != np.asarray(stored).shape or \
            not np.array_equal(given, stored):
        raise EvaluationError(
            "snapshot %s is not the field of cycle %d (%s): the cycle's "
            "history row and loads describe a different design, so the "
            "continuum cross-check would compare two designs. Pass the cycle "
            "snapshot, or omit --from." % (snapshot, int(cycle), cycle_path))


def _cycle_names(run_dir: str):
    """Sorted cycle numbers present as ``cycle_NNN.npz`` under ``run_dir``."""
    return sorted(
        int(os.path.basename(p).split("_")[1].split(".")[0])
        for p in os.listdir(run_dir)
        if p.startswith("cycle_") and p.endswith(".npz"))


def _resolve_inputs(args):
    """``(run_dir, snapshot_path, cycle)`` from ``--run`` / ``--from``.

    ``--run`` may name either the directory holding ``summary.json`` and
    ``cycle_*.npz`` (a run's inner ``run/`` dir) or its parent; the parent is
    descended into when it has no cycle files of its own.
    """
    run_dir = getattr(args, "eval_run", None)
    snapshot = getattr(args, "eval_from", None)
    cycle = getattr(args, "eval_cycle", None)
    if snapshot is None:
        if not run_dir:
            raise EvaluationError("pass --run DIR or --from NPZ")
        if not _cycle_names(run_dir) and os.path.isdir(os.path.join(run_dir, "run")):
            run_dir = os.path.join(run_dir, "run")
        cycles = _cycle_names(run_dir)
        if not cycles:
            raise EvaluationError("no cycle_*.npz under %s" % run_dir)
        cycle = int(cycle) if cycle is not None else cycles[-1]
        snapshot = os.path.join(run_dir, "cycle_%03d.npz" % cycle)
    if run_dir is None:
        run_dir = os.path.dirname(os.path.abspath(snapshot))
    if cycle is None:
        base = os.path.basename(snapshot)
        if base.startswith("cycle_"):
            cycle = int(base.split("_")[1].split(".")[0])
    return run_dir, snapshot, cycle


def _resolve_rho(model, field, key: str, beta: float):
    """The (n, n, n) physical density for an evaluated snapshot field.

    ``rho_grid`` is already the projected density; ``x_grid`` is the design
    variable and runs through the cone filter + Heaviside at ``beta`` first (the
    same ``filtering.filter_project`` the loop uses).
    """
    if key == "rho_grid":
        return np.asarray(field, dtype=np.float64)
    if key == "x_grid":
        from . import filtering

        _, rho, _ = filtering.filter_project(
            np.asarray(field, dtype=np.float64).reshape(-1), model.H, model.hs,
            float(beta), model.config.heaviside_eta)
        return rho.reshape((model.n,) * 3)
    raise ValueError("unknown eval key %r (rho_grid|x_grid)" % key)


def run_evaluation(overrides: dict, args) -> int:
    """The ``evaluate`` (``--eval-run``) run mode.

    Loads a frozen field, rebuilds the run's Config (``summary.json``, else the
    ``run.yaml`` beside it), evaluates the **continuum** field and the
    **printed** field at the run's own per-motion loads, and writes
    ``evaluation.json`` on rank 0. Returns ``0`` on success, ``2`` when the
    reconstruction is refused or the continuum entry cannot reproduce the run's
    ``history.csv``, and ``3`` when any motion — continuum or printed — could not
    reach its load.
    """
    from mpi4py import MPI

    from . import export, solver
    from .model import Model

    is_root = MPI.COMM_WORLD.rank == 0
    t0 = time.time()
    run_dir, snapshot, cycle = _resolve_inputs(args)

    summary = {}
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path) as fh:
            summary = json.load(fh)
    config, config_source, state_source, run_file = _run_config(
        run_dir, summary, overrides)

    key = getattr(args, "eval_key", "rho_grid") or "rho_grid"
    cutoff = getattr(args, "eval_cutoff", None)
    if cutoff is None:
        cutoff = 0.5
    geometry = getattr(args, "eval_geometry", "export") or "export"
    rho_floor = getattr(args, "eval_rho_floor", None)
    if rho_floor is None:
        rho_floor = float(config.x_min)
    rho_floor = float(rho_floor)
    _check_snapshot_cycle(run_dir, snapshot, cycle, key)

    # One grid check for both readers of a saved field: the exporter and this
    # evaluator must both agree with the run's mesh.n.
    try:
        field = export.grid_of(
            export.load_density(snapshot, key=key), config.n, run_file=run_file)
    except ValueError as exc:
        raise EvaluationError(str(exc)) from exc

    if is_root:
        print("[eval] run=%s snapshot=%s cycle=%s key=%s cutoff=%g geometry=%s"
              % (run_dir, os.path.basename(snapshot), cycle, key, cutoff,
                 geometry))
        print("[eval] config: n=%d dofs=%s cap=%s regime=%s load_ramp=%s"
              % (config.n, config.compliant_dofs,
                 list(config.active_se_constraints.values()),
                 config.regime, config.load_ramp))

    model = Model(config)
    printed_settings = printed_solver_settings(config)
    printed_model = Model(config.with_overrides(**printed_settings))
    beta = getattr(args, "eval_beta", None)
    if beta is None:
        beta = float(summary.get("beta_end_value", config.beta_end_value))
    rho = _resolve_rho(model, field, key, beta)

    # The load each motion was solved at: history.csv's own per-cycle cells,
    # else the config's load for that cycle. W0 is read at the same amplitude,
    # so alpha is normalised exactly as the run normalised it.
    row = _read_history_row(run_dir, cycle)
    fallback = {m: float(solver.motion_load(config, m, cycle)) for m in MOTIONS}
    loads = _loads_from_row(row, fallback)
    W0 = _w0_from_history(row)
    w0_source = "history.csv W0_<axis> (the run's own basis)"
    if W0 is None:
        W0 = _w0_from_grid(run_dir, loads)
        w0_source = "w0_grid.json at this cycle's loads"
    if W0 is None:
        W0 = _w0_from_summary(summary, loads)
        w0_source = "summary.json W0 (the last recorded cycle's basis)"
    if W0 is None:
        model.W0 = solver.solid_reference(model, loads=loads)
        W0 = model.W0
        w0_source = "recomputed solid_reference at this cycle's loads"

    geoms = ["raw", "export"] if geometry == "both" else [geometry]
    fields = {"continuum": evaluate_field(
        model, rho, cutoff=None, cycle=cycle, loads=loads,
        label="continuum", W0=W0, solid_cutoff=cutoff)}
    for g in geoms:
        fields[g] = evaluate_field(printed_model, rho, cutoff=cutoff, geometry=g,
                                   cycle=cycle, loads=loads,
                                   label="printed/" + g, W0=W0,
                                   solid_cutoff=cutoff, rho_floor=rho_floor)
    continuum = fields["continuum"]
    deltas = {g: compare(continuum, fields[g]) for g in geoms}

    # The exported set's gate verdict, from the same geometry the .3mf carries.
    gate = None
    if "export" in geoms:
        try:
            geom = exported_geometry(rho, cutoff,
                                     pitch=config.cube_size_mm / float(config.n))
        except ValueError as exc:
            raise EvaluationError(str(exc)) from exc
        gate = export.printability_gate(geom).to_dict()

    # What each entry actually solved with: the continuum keeps the run's own
    # setting; the printed entries get the reachable one.
    field_solver = {"continuum": {
        "linear_rtol": float(model.config.linear_rtol),
        "linear_max_it": int(model.config.linear_max_it)}}
    for g in geoms:
        field_solver[g] = {
            "linear_rtol": float(printed_model.config.linear_rtol),
            "linear_max_it": int(printed_model.config.linear_max_it)}

    report = {
        "kind": "printed-fea",
        "meta": {
            "run_dir": ".",
            "snapshot": _portable(snapshot, run_dir),
            "run_file": _portable(state_source, run_dir),
            "cycle": cycle, "key": key, "beta": float(beta),
            "cutoff": float(cutoff),
            "rho_floor": float(rho_floor),
            "geometry": geometry, "n": config.n,
            "compliant_dofs": list(config.compliant_dofs),
            "doc": list(config.doc),
            "config_source": config_source,
            "W0_source": w0_source,
            "field_solver": field_solver,
            "load_ramp": config.load_ramp, "regime": config.regime,
            "geometric_nonlinear": config.geometric_nonlinear,
            "material_nonlinear": config.material_nonlinear,
            "wall_s": time.time() - t0,
        },
        "fields": fields,
        "delta": deltas,
    }
    if gate is not None:
        report["gate"] = gate

    # Built-in cross-check: the continuum entry must reproduce the run's own
    # numbers at the evaluated cycle (same field, config and loads). A mismatch
    # means the reconstruction is wrong, so the run mode reports it and refuses.
    if row is not None:
        check = _history_cross_check(row, continuum, cycle)
        if check is not None:
            report["continuum_vs_history"] = check
            if is_root:
                print("[eval] continuum vs history.csv: worst |rel| = %.2e -> %s"
                      % (check["worst_rel"], "OK" if check["ok"] else "MISMATCH"))

    incomplete = {name: entry["failures"]
                  for name, entry in fields.items() if entry.get("failures")}
    partial_comparisons = {g: deltas[g]["incomplete_motions"]
                           for g in geoms if deltas[g]["incomplete_motions"]}
    report["complete"] = not incomplete and not partial_comparisons
    if is_root:
        if incomplete or partial_comparisons:
            print("[eval] INCOMPLETE: a motion could not reach full load "
                  "-> fields=%s comparisons=%s"
                  % ({g: sorted(f) for g, f in incomplete.items()},
                     {g: sorted(f) for g, f in partial_comparisons.items()}))
        for g in geoms:
            _print_table(g, continuum, fields[g], deltas[g])
        if gate is not None:
            print("[eval] export gate: %s"
                  % ("PASS" if gate["ok"] else "FAIL"))
        out = getattr(args, "eval_out", None) or os.path.join(
            run_dir, "evaluation.json")
        _write_json(out, report)
        print("[eval] wrote %s" % out)

    mismatch = bool(report.get("continuum_vs_history")) and \
        not report["continuum_vs_history"]["ok"]
    return _exit_code(mismatch, not report["complete"])


def _print_table(geometry, continuum, printed, delta):
    def fmt(value, spec):
        return "n/a" if value is None else (spec % value)

    continuum_failed = set(continuum.get("failures") or ())
    printed_failed = set(printed.get("failures") or ())
    continuum_alpha = continuum.get("alpha") or {}
    printed_alpha = printed.get("alpha") or {}
    continuum_K = continuum.get("K") or {}
    printed_K = printed.get("K") or {}
    continuum_F = continuum.get("F") or {}
    printed_F = printed.get("F") or {}
    delta_alpha = delta.get("alpha") or {}
    delta_K = delta.get("K_rel") or {}
    delta_F = delta.get("F_rel") or {}
    spans = delta.get("F_span") or {}
    continuum_span = spans.get("continuum") or {}
    printed_span = spans.get("printed") or {}
    comparable = delta.get("force_comparable") or {}
    markers = {m: [] for m in MOTIONS}
    for m in continuum_failed:
        markers[m].append("continuum FAILED")
    for m in printed_failed:
        markers[m].append("printed FAILED")
    incomplete = bool(continuum_failed or printed_failed
                      or not delta.get("complete", True))
    print("[eval] --- printed/%s vs continuum%s ---"
          % (geometry, " [INCOMPLETE]" if incomplete else ""))
    for m in MOTIONS:
        print("[eval] %-6s a=%s K=%s | a=%s K=%s | da=%s dK/K=%s "
              "| F=%s/%s dF/F=%s span=%s/%s force_comparable=%s%s"
              % (m, fmt(continuum_alpha.get(m), "%.5f"),
                 fmt(continuum_K.get(m), "%.4g"),
                 fmt(printed_alpha.get(m), "%.5f"),
                 fmt(printed_K.get(m), "%.4g"),
                 fmt(delta_alpha.get(m), "%+.5f"),
                 fmt(delta_K.get(m), "%+.3f"),
                 fmt(continuum_F.get(m), "%.4g"),
                 fmt(printed_F.get(m), "%.4g"),
                 fmt(delta_F.get(m), "%+.3f"),
                 fmt(continuum_span.get(m), "%.4g"),
                 fmt(printed_span.get(m), "%.4g"),
                 "yes" if comparable.get(m) else "no",
                 ("  [" + ", ".join(markers[m]) + "]") if markers[m] else ""))
    print("[eval] sel   continuum=%s printed=%s (rel %s)%s"
          % (fmt(continuum.get("sel"), "%.4f"),
             fmt(printed.get("sel"), "%.4f"),
             fmt(delta.get("sel_rel"), "%+.3f"),
             "" if delta.get("complete", True) else "  [INCOMPLETE]"))
    print("[eval] solid continuum=%.4f printed=%.4f"
          % (continuum["solid_fraction"], printed["solid_fraction"]))
    print("[eval] F is N for a translation and N*mm for a rotation; span is mm "
          "or rad. F and span are continuum/printed. force_comparable=no when a "
          "span is missing or the spans differ by more than %gx."
          % FORCE_SPAN_RATIO)


def _write_json(path: str, payload: dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


if __name__ == "__main__":  # pragma: no cover
    from .cli import main
    raise SystemExit(main())
