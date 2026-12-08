"""Mesh, spaces, BCs, the rigid top-face coupling and the DG0 <-> grid map.

Ported and cleaned from the earlier pipeline's Firedrake mesh block, including
its distributed-safe face lookup. The earlier Abaqus model and its explicit
reference-point coupling are dropped: the rigid top-face kinematics of that
coupling are imposed directly as a Dirichlet condition on the top-face nodes (a
translation, or ``u = omega x (x - x_centre)`` for a rotation), which *is* the
coupling's kinematics, so no multiplier is needed.

The mesh is a uniform hex ``BoxMesh``, so a DG0 cell centroid maps exactly to a
structured grid index ``i + n*j + n*n*k``. A DG0 Function's ``.dat.data`` is in
dof order; writing a grid field in is a local scatter
(:meth:`Model.set_rho_grid`), while reading a dof gradient back to grid order is
an allreduce gather (:meth:`Model.dof_to_grid`) because under MPI each rank owns
only its cells' dofs.
"""

from __future__ import annotations

import numpy as np

from . import filtering, solver
from .config import Config


def grid_coords(n):
    """Structured ``(n^3, 3)`` integer grid in grid order ``i + n*j + n*n*k``."""
    return np.stack(np.meshgrid(np.arange(n), np.arange(n), np.arange(n),
                                indexing="ij"), axis=-1).reshape(-1, 3)


def initial_design(config: Config, n):
    """Seam 5 — the starting design in grid order (default ``solid``).

    ``solid`` (the inherited feasible start), ``uniform`` (``initial_design_params
    ["value"]``, default 0.4), ``hollow_cube`` and ``random`` (``["seed"]``).
    """
    n_cells = n ** 3
    kind = config.initial_design
    params = config.initial_design_params
    if kind == "solid":
        return np.ones(n_cells)
    if kind == "uniform":
        return np.full(n_cells, float(params.get("value", 0.4)))
    if kind == "hollow_cube":
        t = float(params.get("thickness", 0.2))
        v = (grid_coords(n) + 0.5) / n - 0.5
        return (np.max(np.abs(v), axis=1) >= 0.5 - t).astype(float)
    if kind == "random":
        seed = float(params.get("seed", 1.0))
        g = grid_coords(n)
        v = np.sin(g[:, 0] * 12.9898 + g[:, 1] * 78.233 + g[:, 2] * 37.719
                   + seed) * 43758.5453
        v = v - np.floor(v)
        return 0.05 + 0.95 * v
    raise ValueError("unknown initial_design %r" % kind)


class Model:
    """The built forward problem: mesh, Q1P0 spaces, density and six motions.

    Attributes
    ----------
    config, mesh, n, n_cells
    V, Q, W          : displacement (CG1), pressure (DG0) and mixed ``Q * V``
    rho              : the DG0 density Function the motions read
    motions          : ``{name: solver.Motion}`` for all six motions
    H, hs            : the cone filter matrix and its row sums (grid order)
    grid_of_dof      : local DG0 dof -> global grid index (rank-local under MPI)
    """

    def __init__(self, config: Config):
        from firedrake import (BoxMesh, Function, FunctionSpace,
                               SpatialCoordinate, VectorFunctionSpace)
        from mpi4py import MPI

        self.config = config
        self.n = config.n
        self.mesh = BoxMesh(config.n, config.n, config.n,
                            config.cube_size_mm, config.cube_size_mm,
                            config.cube_size_mm, hexahedral=True)
        # ``mesh.num_cells()`` is rank-local (owned + halo) under MPI, so it is
        # not the design-vector length. The mesh is an n^3 BoxMesh: the global
        # cell count is n^3, checked against the rank sum of the grid map below.
        self.n_cells = int(config.n) ** 3
        self.bottom_id, self.top_id = find_z_faces(self.mesh)
        if self.bottom_id is None or self.top_id is None \
                or self.bottom_id == self.top_id:
            raise RuntimeError("bad boundary ids bottom=%s top=%s"
                               % (self.bottom_id, self.top_id))

        DG0 = FunctionSpace(self.mesh, "DG", 0)
        CEN = VectorFunctionSpace(self.mesh, "DG", 0)
        cen = Function(CEN)
        cen.interpolate(SpatialCoordinate(self.mesh))
        cent = np.asarray(cen.dat.data_ro)
        h = config.cube_size_mm / config.n
        ijk = np.clip(np.floor(cent / h).astype(int), 0, config.n - 1)
        grid_of_dof = ijk[:, 0] + config.n * ijk[:, 1] + config.n * config.n * ijk[:, 2]
        # ``data_ro`` is rank-local under MPI (owned cells only), so the map is
        # built from the local centroids; the bijection is checked only in count,
        # across ranks. ``set_rho_grid`` scatters locally, ``dof_to_grid``
        # allreduces the dofs back to the replicated grid array.
        if np.unique(grid_of_dof).size != grid_of_dof.size:
            raise RuntimeError("cell centroid -> grid map is not injective on rank")
        n_global = int(MPI.COMM_WORLD.allreduce(int(grid_of_dof.size), op=MPI.SUM))
        if n_global != self.n_cells:
            raise RuntimeError(
                "cell centroid -> grid map covers %d of %d cells"
                % (n_global, self.n_cells))
        self.grid_of_dof = grid_of_dof
        self.n_local = int(grid_of_dof.size)

        self.rho = Function(DG0, name="rho")
        # Q1P0 / mean dilatation: pressure (DG0) first, displacement (CG1)
        # second, the ordering the Schur preset and Slate SCPC both require.
        self.Q = FunctionSpace(self.mesh, "DG", 0)
        self.V = VectorFunctionSpace(self.mesh, "CG", 1)
        self.W = self.Q * self.V

        self.H, self.hs = filtering.build_cone_filter(config.n, config.filter_radius)
        self.motions = solver.build_motions(config, self)
        self.W0 = None                 # filled by solver.solid_reference

    # -- density plumbing ---------------------------------------------------
    def set_rho_grid(self, rho_phys_grid):
        """Write a grid-ordered density into the DG0 control ``rho``."""
        self.rho.dat.data[:] = np.asarray(rho_phys_grid)[self.grid_of_dof]

    def dof_to_grid(self, a_dof):
        """A DG0-dof-ordered array -> grid order (MPI-safe gather).

        Each rank scatters its owned dofs into the global grid positions and the
        ranks are summed: every grid cell is owned by exactly one rank, so the
        result is the replicated grid-ordered field.
        """
        from mpi4py import MPI

        a_dof = np.asarray(a_dof)
        out = np.zeros(self.n_cells, dtype=a_dof.dtype)
        out[self.grid_of_dof] = a_dof
        MPI.COMM_WORLD.Allreduce(MPI.IN_PLACE, out, op=MPI.SUM)
        return out

    def design(self):
        """The starting design in grid order (seam 5)."""
        return initial_design(self.config, self.n)


def find_z_faces(mesh):
    """``(bottom_id, top_id)`` of the z ends of the cube.

    Distributed-safe : identify a boundary id by area + normal
    sign; fall back to BoxMesh's deterministic ``5 = z-``, ``6 = z+`` when the
    ``ds`` probe finds nothing under MPI.
    """
    from firedrake import Constant, FacetNormal, assemble, ds, dot

    N = FacetNormal(mesh)
    zhat = Constant((0.0, 0.0, 1.0))
    bottom_id = top_id = None
    for bid in range(1, 13):
        try:
            nz = float(assemble(dot(N, zhat) * ds(bid, degree=2)))
        except Exception:                                            # noqa: BLE001
            continue
        area = abs(nz)
        if area <= 1e-12:
            continue
        if nz < -0.5 * area:
            bottom_id = bid
        elif nz > 0.5 * area:
            top_id = bid
    if bottom_id is None or top_id is None:
        bottom_id, top_id = 5, 6
    return bottom_id, top_id
