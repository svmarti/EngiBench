"""Objective, constraints, MMA and the density update.

Ported and cleaned from the earlier research pipeline: the strain-energy
objective path, Svanberg's ``mma.py`` call and the off-by-default force-shape
objective (seam 3) all originate there.

Two conventions this module fixes relative to that pipeline
----------------------------------------------------------
* **Objective direction.** ``J = -sum(alpha_DOC)`` over the degrees of
  constraint (the directions that must stay stiff), matching the
  ``Maximize_Strain_Energy_Objective`` / ``-sum(SE)`` convention — *not* the
  ``+SE`` sign the earlier code used.
* **Constraint sign.** ``Strain_Energy_Constraint`` returns ``alpha - cap``,
  which is already the ``f <= 0`` feasible sign ``mmasub`` documents, so the cap
  is handed to MMA **unnegated**. The earlier update negated it, turning the cap
  ``alpha_j <= cap`` into a floor ``alpha_j >= cap`` — the port defect this
  release fixes.

``alpha_j = W_j / W_j^0`` is normalised against six solid-reference energies
(``solver.solid_reference``), so ``alpha = 1`` on the solid cube.
"""

from __future__ import annotations

import numpy as np

from .config import ALL_DOFS, Config

# ---------------------------------------------------------------------------
# MMA (Svanberg) — the density update
# ---------------------------------------------------------------------------
def mma_step(config: Config, cycle, densities, densities_old1, densities_old2,
             objective_value, objective_gradient,
             constraint_values, constraint_sensitivities,
             asy_low, asy_up, mma_module=None,
             move=None, x_min=None):
    """One MMA update. Returns ``(x_new, low_new, upp_new)``.

    Calling convention for the vendored :mod:`flexure_to.mma`:

    * ``constraint_values`` is ``current - target`` (the pipeline's
      ``constraints.py`` sign), **unnegated**: it is already ``f <= 0`` feasible.
    * everything is on the design scale ``[x_min, 1]``; the asymptote seed for
      ``old1 == old2`` is ``1e-3`` of that range, not a physical length.
    * ``a0 = 1``, ``c = 1000``, ``a = d = 0`` — the inherited pipeline values.

    ``mma_module`` is injectable so the numpy-only tests can drive a stub; the
    real call imports :mod:`flexure_to.mma` (which pulls scipy) lazily.
    """
    if mma_module is None:
        from . import mma as mma_module
    if move is None:
        move = config.move_limit
    if x_min is None:
        x_min = config.x_min

    n = densities.size
    constraint_values = np.atleast_1d(constraint_values)
    constraint_sensitivities = np.atleast_2d(constraint_sensitivities)
    m = constraint_values.size

    xval = np.asarray(densities, dtype=float).reshape((-1, 1))
    xmin = np.full((n, 1), x_min)
    xmax = np.full((n, 1), 1.0)

    d = 0.001
    if np.all(np.abs(densities_old2 - densities_old1) < d):
        xold1 = np.asarray(densities_old1, dtype=float).reshape((-1, 1))
        xold2 = (np.asarray(densities_old1, dtype=float) - d).reshape((-1, 1))
    else:
        xold1 = np.asarray(densities_old1, dtype=float).reshape((-1, 1))
        xold2 = np.asarray(densities_old2, dtype=float).reshape((-1, 1))

    f0val = float(np.atleast_1d(objective_value)[0])
    df0dx = np.asarray(objective_gradient, dtype=float).reshape((-1, 1))
    # UNNEGATED: current - target is already mmasub's f_i(x) <= 0 feasible sign.
    fval = constraint_values.reshape((m, 1))
    dfdx = np.asarray(constraint_sensitivities, dtype=float)

    low = np.asarray(asy_low, dtype=float).reshape((-1, 1)) \
        if np.size(asy_low) == n else xmin.copy()
    upp = np.asarray(asy_up, dtype=float).reshape((-1, 1)) \
        if np.size(asy_up) == n else xmax.copy()

    a0 = config.mma_a0
    a = np.zeros((m, 1))
    c = np.full((m, 1), config.mma_c)
    dvec = np.zeros((m, 1))

    xmma, ymma, zmma, lam, xsi, eta, mu, zet, s, low_new, upp_new = \
        mma_module.mmasub(m, n, cycle, xval, xmin, xmax, xold1, xold2,
                          f0val, df0dx, fval, dfdx, low, upp, a0, a, c, dvec,
                          move)

    return xmma.flatten(), low_new.flatten(), upp_new.flatten()


# ---------------------------------------------------------------------------
# Volume free-fall damper (path control)
# ---------------------------------------------------------------------------
def volume_fraction_drop_damper(config: Config, x_new, x_prev):
    """Cap the per-cycle drop of the design volume fraction. Path control.

    Ports the earlier pipeline's ``max_vf_drop_per_cycle`` guard. When the MMA
    step would remove more than ``config.max_vf_drop_per_cycle`` of the mean
    *design* value, the whole step is
    shrunk toward the previous design ``x_prev`` —
    ``x = x_prev + shrink * (x_new - x_prev)`` with ``shrink = cap / drop`` — so the
    direction is kept and only its length is reduced. The per-cell MMA move limit
    cannot catch a *uniform* thinning; this is the aggregate guard. It limits how
    far the design may move per cycle, not what the problem asks for, so the
    optimum is unchanged and a run that sets it is a labelled fix probe.

    ``0.0`` disables it (returns ``x_new`` unchanged). Pure numpy. Returns
    ``(x_damped, info)`` where ``info`` is always a dict with ``cap`` (the
    configured cap), ``vf_drop`` (the *proposed* mean-density drop this cycle),
    ``shrink`` (the applied factor, ``1.0`` when inert) and ``applied`` (bool) —
    so the history records every proposed drop and every cap event.
    """
    cap = float(config.max_vf_drop_per_cycle)
    info = {"cap": cap, "vf_drop": 0.0, "shrink": 1.0, "applied": False}
    x_new = np.asarray(x_new, dtype=float)
    if cap <= 0.0 or x_new.size == 0:
        return x_new, info
    vf_drop = (float(np.sum(x_prev)) - float(np.sum(x_new))) / float(x_new.size)
    info["vf_drop"] = vf_drop
    if vf_drop <= cap:
        return x_new, info
    shrink = cap / vf_drop
    x_prev = np.asarray(x_prev, dtype=float)
    info["shrink"] = shrink
    info["applied"] = True
    return x_prev + shrink * (x_new - x_prev), info


# ---------------------------------------------------------------------------
# Objective and constraints (seam 8: the DOF/DOC set decides both)
# ---------------------------------------------------------------------------
def se_objective(config: Config, alphas):
    """``J = -sum(alpha_DOC)`` from the per-DOF normalised strain energies.

    ``alphas`` may be plain floats or taped pyadjoint values; the sum is left
    uncoerced so :func:`solver.record` can build a ``ReducedFunctional`` on it.
    """
    return -sum(alphas[m] for m in config.doc)


def se_constraints(config: Config, alphas):
    """The active ``alpha_j`` caps as ``current - target``, one per compliant DOF.

    Returned in the pipeline's sign (``> 0`` violated), ready for
    :func:`mma_step`, which hands it to MMA unnegated.
    """
    return np.array([alphas[d] - config.se_constraints[ALL_DOFS.index(d)]
                     for d in config.compliant_dofs], dtype=float)


def stiffness(se, load):
    """``K = 2 SE / d^2`` — the flexure stiffness of one motion."""
    return 2.0 * se / max(load ** 2, 1e-30)


# ---------------------------------------------------------------------------
# The force-shape (linearity) maths. Not wired into the loop.
# ---------------------------------------------------------------------------
# numpy-only port of the force-shape objective from the earlier pipeline: a
# scale-invariant mismatch between each compliant DOF's per-increment energy
# rates (~ force) and a target force-shape curve. Wiring it in needs per-frame
# SE on the tape (the endpoint-only ReducedFunctional does not carry them), so
# it is not a run setting; these functions are here to be used by an analysis.
CURVE_NAMES = ("linear", "power", "s_curve", "relu", "polynomial")
_DENSE_N = 2001


def get_curve(name, params=None):
    """Build the normalised target force-shape curve ``g(t)`` on ``t in [0, 1]``.

    Returns ``(g, label)``; ``g(1) = 1`` so a fitted force scale reads as "force
    at full displacement". Raises ``ValueError`` for an unknown name, unused
    params, or a shape that is negative / vanishes at full load.
    """
    params = dict(params or {})
    name = str(name).lower()

    if name == "linear":
        base, label = (lambda t: t), "linear"
    elif name == "power":
        p = float(params.pop("power", 2.0))
        if p <= 0.0:
            raise ValueError("power curve needs power > 0")
        base = lambda t, p=p: np.power(t, p)
        label = "power(p=%g)" % p
    elif name in ("s_curve", "s-curve"):
        k = float(params.pop("steepness", 10.0))
        t0 = float(params.pop("midpoint", 0.5))
        if k <= 0.0:
            raise ValueError("s_curve needs steepness > 0")
        base = lambda t, k=k, t0=t0: (1.0 / (1.0 + np.exp(-k * (t - t0)))
                                      - 1.0 / (1.0 + np.exp(k * t0)))
        label = "s_curve(k=%g, mid=%g)" % (k, t0)
    elif name == "relu":
        t0 = float(params.pop("kink", 0.3))
        if not 0.0 <= t0 < 1.0:
            raise ValueError("relu curve needs 0 <= kink < 1")
        base = lambda t, t0=t0: np.maximum(0.0, (t - t0) / (1.0 - t0))
        label = "relu(kink=%g)" % t0
    elif name == "polynomial":
        coeffs = [float(c) for c in params.pop("coefficients", (1.0,))]
        if not coeffs:
            raise ValueError("polynomial curve needs a non-empty coefficients list")

        def base(t, coeffs=coeffs):
            t = np.asarray(t, dtype=float)
            out = np.zeros_like(t)
            for k, c in enumerate(coeffs):
                out += c * np.power(t, k + 1)
            return out
        label = "polynomial(%s)" % ",".join("%g" % c for c in coeffs)
    else:
        raise ValueError("unknown linearity curve '%s' (choose from %s)"
                         % (name, ", ".join(CURVE_NAMES)))
    if params:
        raise ValueError("unused params for curve '%s': %s"
                         % (name, sorted(params.keys())))

    end = float(np.asarray(base(np.array([1.0])))[0])
    if end <= 0.0:
        raise ValueError("curve '%s' must be positive at full load" % label)

    def g(t, base=base, end=end):
        return np.asarray(base(np.asarray(t, dtype=float)), dtype=float) / end

    if float(np.min(g(np.linspace(0.0, 1.0, 201)))) < -1e-9:
        raise ValueError("curve '%s' goes negative on [0,1]" % label)
    return g, label


def energy_shape(g, t):
    """``G(t) = integral_0^t g(s) ds`` at the frame load fractions ``t``."""
    tt = np.linspace(0.0, 1.0, _DENSE_N)
    gg = g(tt)
    G = np.concatenate([[0.0], np.cumsum(0.5 * (gg[1:] + gg[:-1]) * np.diff(tt))])
    return np.interp(np.asarray(t, dtype=float), tt, G)


def shape_objective(W, G, t):
    """Scale-invariant force-shape mismatch on the energy increments.

    ``W``, ``G``, ``t`` are per-frame cumulative energies, target energy shape
    and load fractions (``t_0 = 0`` included). Returns ``(J, dJ/dW, c_star)``;
    all zeros for degenerate input. The reference formulation: a
    dt-weighted least squares of the increment rates, so ``J = 1 - R^2`` of the
    force-vs-target fit and ``sqrt(J)`` is the RMS relative force deviation.
    """
    W = np.asarray(W, dtype=float).ravel()
    G = np.asarray(G, dtype=float).ravel()
    t = np.asarray(t, dtype=float).ravel()
    dt = np.diff(t)
    if W.size < 4 or dt.size == 0 or float(np.min(dt)) <= 0.0:
        return 0.0, np.zeros_like(W), 0.0
    f = np.diff(W) / dt
    q = np.diff(G) / dt
    sqq = float(np.dot(dt * q, q))
    sff = float(np.dot(dt * f, f))
    if sqq <= 0.0 or sff <= 0.0:
        return 0.0, np.zeros_like(W), 0.0

    c_star = float(np.dot(dt * f, q)) / sqq
    r = f - c_star * q
    J = float(np.dot(dt * r, r)) / sff
    dJdf = 2.0 * dt * (r - J * f) / sff
    dJdx = dJdf / dt
    dJdW = np.zeros_like(W)
    dJdW[1:] += dJdx
    dJdW[:-1] -= dJdx
    return J, dJdW, c_star
