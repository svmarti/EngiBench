"""The constitutive interface: the material law behind a DG0 density.

The two kernels are the modulus map ``E(rho)`` and the void-nu blend (seams 1
and 6 in :mod:`flexure_to.config`); the law itself is seam 9. Ported and cleaned
from the earlier pipeline's material kernel, which is its Abaqus-free
discrete-material path.

Interface
---------
``constitutive(config, rho) -> (C10, C20, C30, kappa)`` where every return value
is a UFL expression of the DG0 density ``rho`` (so pyadjoint can differentiate the
residual through it). ``rho`` runs 0 (void) to 1 (solid): ``E(rho)`` is the linear
modulus map, the smoothstep void blend sets ``nu(E)`` and fades the C20/C30 terms,
``C10 = E / (4 (1 + nu))`` and ``kappa = 2 / D1 = E / (3 (1 - 2 nu))``.

``linear_lame(config, rho) -> (mu, kappa)`` is the small-strain linear-elastic
limit : the same ``E(rho)`` map and void-nu blend, ``mu = E / (2 (1 +
nu))``, ``kappa`` as above, and no C20/C30.

Nothing here imports Firedrake at module import (the two UFL helpers are imported
inside the law), so the package stays importable on a plain python3.
"""

from __future__ import annotations

from .config import Config


def modulus(config: Config, rho):
    """Per-cell Young's modulus ``E(rho)`` (seam 6: ``void_E_mpa`` a parameter).

    ``E = E_void + rho (E_solid - E_void)``: exactly the discrete-material map
    of the earlier pipeline, so ``rho = 1`` is the solid modulus and
    ``rho = 0`` the (soft) void modulus.
    """
    return config.void_E_mpa + rho * (config.solid_E_mpa - config.void_E_mpa)


def _ufl_min_max():
    try:
        from firedrake import max_value, min_value
    except ImportError:  # pragma: no cover - depends on the Firedrake build
        from ufl import max_value, min_value
    return max_value, min_value


def _void_nu(config: Config, E):
    """The smoothstep void blend (seam 1).

    ``s(E)`` runs 0 at the void modulus (a compressible neo-Hooke void) to 1 at
    ``void_blend_soft_E_mpa`` (the physical solid Poisson ratio, full Yeoh), so
    ``nu`` and the C20/C30 fade both ride on it. Copied verbatim from the same
    material kernel.
    """
    max_value, min_value = _ufl_min_max()
    t = (E - config.void_E_mpa) / (config.void_blend_soft_E_mpa - config.void_E_mpa)
    tc = max_value(min_value(t, 1.0), 0.0)
    s = tc * tc * (3.0 - 2.0 * tc)
    nu = config.void_poissons_ratio + s * (
        config.poissons_ratio - config.void_poissons_ratio)
    return nu, s


def linear_lame(config: Config, rho):
    """Small-strain linear-elastic Lamé parameters ``(mu, kappa)`` at density ``rho``.

    The linear limit of the isochoric compressible law : geometric and material nonlinearity are off, so the C20/C30 terms
    vanish and only the first-order modulus survives. The per-cell modulus map
    ``E(rho)`` and the void-nu blend are **kept** — they are material
    *properties*, not nonlinearity — so ``nu(rho)`` rides the same smoothstep as
    :func:`_yeoh`, and::

        mu    = E / (2 (1 + nu))
        kappa = E / (3 (1 - 2 nu))

    ``mu`` is the shear modulus and ``kappa`` the bulk modulus, so the momentum
    stress is ``2 mu eps_dev + p I`` and the pressure constraint
    ``tr(eps) - p/kappa`` (the small-strain limit of the finite-strain
    perturbed-Lagrangian Q1P0 residual in :mod:`flexure_to.solver`).
    ``mu`` equals ``2 C10`` of :func:`_yeoh`, so the linear and finite regimes
    share the same first-order modulus and the ``alpha`` normalisation stays
    comparable.
    """
    E = modulus(config, rho)
    if config.void_nu_blend:
        nu, _ = _void_nu(config, E)
    else:
        nu = config.poissons_ratio
    mu = E / (2.0 * (1.0 + nu))
    kappa = E / (3.0 * (1.0 - 2.0 * nu))
    return mu, kappa


def _yeoh(config: Config, rho):
    """Third-order isochoric Yeoh + perturbed-Lagrangian bulk term (seam 9)."""
    E = modulus(config, rho)
    if config.void_nu_blend:
        nu, s = _void_nu(config, E)
    else:
        nu = config.poissons_ratio
        s = 1.0
    C10 = E / (4.0 * (1.0 + nu))
    C20 = C10 * config.yeoh_c20_ratio * s
    C30 = C10 * config.yeoh_c30_ratio * s
    kappa = E / (3.0 * (1.0 - 2.0 * nu))
    return C10, C20, C30, kappa


#: Seam 9 — the registered constitutive laws, by ``config.material_law``.
LAWS = {"yeoh": _yeoh}


def constitutive(config: Config, rho):
    """Dispatch on the material-law seam and return ``(C10, C20, C30, kappa)``."""
    try:
        law = LAWS[config.material_law]
    except KeyError:
        raise ValueError(
            "unknown material_law %r (known: %s)"
            % (config.material_law, ", ".join(sorted(LAWS))))
    return law(config, rho)
