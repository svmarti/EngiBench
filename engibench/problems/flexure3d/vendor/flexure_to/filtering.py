"""Cone filter + projection and their forward/backward chain rule.

Derived from the earlier implementation's ``filtering.py`` minus its Abaqus
imports, and validated by the numpy-only ``check_chain_rule`` self-test that runs
before any expensive solve.

Everything is in **grid order**: ``index = i + n*j + n*n*k``, so a flat vector
reshapes to a 3D array ``[i, j, k]`` with ``order='C'``. The mesh's DG0 dofs are
permuted relative to this; :mod:`flexure_to.model` owns the two maps.

The one trap this module exists to make non-silent: ``rho_filt[a] = sum_b H[a,b]
x[b] / hs[a]``, so the reverse chain rule is ``H^T (g / hs)`` — the row sum is
divided in *before* the transpose. Dividing after the transpose is a different
operator and is wrong wherever ``hs`` varies (every boundary cell).
"""

from __future__ import annotations

import numpy as np

from .config import SYMMETRY_AXES, SYMMETRY_PLANES


def build_cone_filter(n, rmin):
    """The 3D cone filter matrix ``H`` and its row sums ``hs``, in grid order.

    ``H`` row/col = ``i + n*j + n*n*k``. Includes the self weight ``w = rmin``.
    """
    from scipy.sparse import coo_matrix

    I, J, V = [], [], []
    rint = int(np.floor(rmin))

    for i in range(n):
        ii_min, ii_max = max(i - rint, 0), min(i + rint, n - 1)
        for j in range(n):
            jj_min, jj_max = max(j - rint, 0), min(j + rint, n - 1)
            for k in range(n):
                kk_min, kk_max = max(k - rint, 0), min(k + rint, n - 1)
                row = i + n * j + n * n * k
                for ii in range(ii_min, ii_max + 1):
                    for jj in range(jj_min, jj_max + 1):
                        for kk in range(kk_min, kk_max + 1):
                            dist = np.sqrt((i - ii) ** 2 + (j - jj) ** 2
                                           + (k - kk) ** 2)
                            if dist < rmin:
                                col = ii + n * jj + n * n * kk
                                I.append(row)
                                J.append(col)
                                V.append(rmin - dist)

    nc = n * n * n
    H = coo_matrix((V, (I, J)), shape=(nc, nc)).tocsr()
    hs = np.asarray(H.sum(axis=1)).ravel()
    return H, hs


def heaviside(x, beta, eta=0.5):
    """Smooth Heaviside projection (seam 2) and its derivative ``d(proj)/dx``.

    ``beta <= 0`` is the identity (the beta-ramp seam holds it at 0 early).
    """
    x = np.asarray(x, dtype=float)
    if beta <= 0.0:
        return x, np.ones_like(x)
    denominator = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    shifted = np.tanh(beta * (x - eta))
    value = (np.tanh(beta * eta) + shifted) / denominator
    derivative = beta * (1.0 - shifted ** 2) / denominator
    return value, derivative


def filter_project(x, H, hs, beta, eta=0.5, eps=1e-12):
    """``x`` (design, grid order) -> ``(rho_filt, rho_phys, dproj/drho_filt)``."""
    rho_filt = H.dot(np.asarray(x, dtype=float)) / (hs + eps)
    rho_phys, dproj = heaviside(rho_filt, beta, eta)
    return rho_filt, rho_phys, dproj


def chain_rule(grad_phys, dproj, H, hs, eps=1e-12):
    """``dJ/dx`` from ``dJ/d(rho_phys)``: ``H^T (g * dproj / hs)``.

    Row sum divided in **before** the transpose — see the module docstring.
    """
    return H.T.dot(np.asarray(grad_phys, dtype=float) * dproj / (hs + eps))


def symmetry_project(x, n, planes=SYMMETRY_PLANES):
    """Project a grid-order design onto the mirror subspace of ``planes``.

    The mirror planes are the **physical** ``x = 0`` and ``y = 0`` reflections of
    the ``n x n x n`` design block; ``config.SYMMETRY_AXES`` maps each plane name
    to the array axis it reflects. With their product (a 180-degree rotation
    about ``z``) the planes generate a four-element group, and the average over
    that group is the orthogonal projector onto the invariant subspace (linking
    the design variables across the symmetry axes). The average is idempotent and
    an already-invariant design comes back unchanged, so applying it every cycle
    costs nothing after the first.

    ``planes`` is a subset of ``config.SYMMETRY_PLANES``; an empty sequence is
    the identity. An unknown plane is refused here as well as in
    :class:`Config`: the helper is called with run-file names, so it refuses a
    name ``Config`` would, rather than quietly projecting onto the wrong axis.
    """
    a = np.asarray(x, dtype=float).reshape((n, n, n))
    out = a
    for plane in planes:
        try:
            axis = SYMMETRY_AXES[plane]
        except KeyError:
            raise ValueError(
                "unknown mirror plane %r; valid planes: %s"
                % (plane, list(SYMMETRY_PLANES))) from None
        out = out + np.flip(out, axis=axis)
    return (out / float(2 ** len(planes))).reshape(-1)


def mirror_errors(x, n):
    """Per-axis mirror error ``mean|rho - M_axis rho|`` of a grid-order field.

    The ``x`` and ``y`` entries are the planes :func:`symmetry_project` can force
    onto, so a run with symmetry on holds them at ~0; ``z`` is reported for
    continuity only, because the two faces differ (see ``config.SYMMETRY_AXES``).
    """
    a = np.asarray(x, dtype=float).reshape((n, n, n))
    ex = float(np.abs(a - a[:, :, ::-1]).mean())     # physical x (axis 2)
    ey = float(np.abs(a - a[:, ::-1, :]).mean())     # physical y (axis 1)
    ez = float(np.abs(a - a[::-1, :, :]).mean())     # physical z (axis 0)
    return ex, ey, ez


def check_chain_rule(n, rmin, beta=0.0, eta=0.5, seed=1, h=1e-6):
    """Numpy-only self-test of filter+project+chain rule vs a central difference.

    Returns ``(relative error, absolute fd, absolute adjoint)``. Cheap (no
    Firedrake), so it runs on every start and makes the chain rule non-silently
    wrong.
    """
    rng = np.random.default_rng(seed)
    H, hs = build_cone_filter(n, rmin)
    nc = n * n * n
    x = rng.random(nc)
    w = rng.standard_normal(nc)          # dphi/d(rho_phys) for phi = <w, rho_phys>

    def phi(xx):
        _, rho_phys, _ = filter_project(xx, H, hs, beta, eta)
        return float(w @ rho_phys)

    _, _, dproj = filter_project(x, H, hs, beta, eta)

    v = rng.standard_normal(nc)
    fd = (phi(x + h * v) - phi(x - h * v)) / (2.0 * h)
    adj = float(chain_rule(w, dproj, H, hs) @ v)
    rel = abs(fd - adj) / max(abs(fd), abs(adj), 1e-30)
    return rel, fd, adj
