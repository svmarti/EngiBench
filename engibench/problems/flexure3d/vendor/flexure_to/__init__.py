"""Firedrake-native topology optimization for printed flexures.

Greenfield rebuild of the ``TO_fixtures`` pipeline (the Abaqus half is gone;
the previous implementation stays retrievable from the repository history). The
whole configuration contract is a single :class:`~flexure_to.config.Config`.
"""

from .config import ALL_DOFS, Config

#: The released version of this package; ``flexure_to.cli doctor`` prints it.
__version__ = "1.5.2"

__all__ = ["Config", "ALL_DOFS", "__version__"]
