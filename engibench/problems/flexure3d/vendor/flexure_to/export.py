"""Isosurface + printability gate + PrusaSlicer ``.3mf``.

This is the exporter for the fixture geometry. It turns a per-cell ``DG0``
density field (a plain ``(nx, ny, nz)`` array, grid-ordered ``i + nx*j +
nx*ny*k`` — the ``rho_grid`` key written by the old Firedrake runs) into a
**watertight** mesh with no detached islands and a PrusaSlicer ``.3mf``,
refusing to write unless a printability gate passes.

Route (see ``docs/architecture.md``):

1. binarise ``rho >= cutoff`` (default 0.5, or the run's recorded cutoff);
2. **repair diagonal-only voxel contacts** so the voxel surface is a manifold
   (two solid cells touching only at an edge or corner are joined; the fill is
   the minimal addition that makes every 2x2x2 block *well-composed*);
3. keep **every component that connects the fixed face to the moved face** (not
   merely the largest), so the export carries no detached island. A body may
   have several compliant legs; the two plates bond them into one part, and the
   gate accepts exactly those — a component reaching one face only, or
   neither, is an island and is refused;
4. build the closed voxel surface with outward-oriented quads and triangulate;
5. a light **Taubin** pass smooths the result without
   changing its topology;
6. run the printability gate (checks C1-C5, C8 plus a mesh-integrity
   check) **before writing**;
7. emit the PrusaSlicer ``.3mf`` — the single TPU body plus, by default, the
   fixture plates and their 2 mm interfaces, while supports are generated
   in the slicer, never modelled — plus a preview PNG of the solid projection
   and three mid-sections, so a cavity or a lost load path is visible.

Only ``numpy`` and ``scipy.ndimage`` are needed. Both imports are optional at
module import time so the scaffold smoke test still runs on a bare ``python3``;
the functions raise a clear error if they are missing.
"""

from __future__ import annotations

import binascii
import json
import os
import struct
import sys
import zlib
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

try:  # keep the module importable without numpy (the smoke test)
    import numpy as np
except Exception:  # pragma: no cover - exercised only on a bare interpreter
    np = None

try:
    from scipy import ndimage as _ndimage
except Exception:  # pragma: no cover
    _ndimage = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LEVEL: float = 0.5

#: Working line width on the Prusa XL. Only used to set the minimum-feature
#: floor; at n=40 it is dominated by the voxel pitch.
PRINT_LINE_WIDTH_MM: float = 0.4

#: A design is "near-solid" (the known failed cube) at this solid fraction.
#: Raised from 0.90 to 0.95 on 2026-10-27: a merely dense body is printable, so
#: C4 flags the essentially-solid start, not a design that is 91 % solid.
NEAR_SOLID_FRACTION: float = 0.95

#: Flag an enclosed void this large as an un-manufacturable cavity.
ENCLOSED_VOID_FLAG_FRACTION: float = 0.5

TAUBIN_LAMBDA: float = 0.5
TAUBIN_MU: float = -0.53
TAUBIN_ITERATIONS: int = 2

#: The Prusa XL's loaded toolheads: 2 PETG (fixture plates), 4 PolyDissolve S1
#: (soluble support) and 5 VarioShore (printed bodies). Toolheads 1 and 3 are
#: empty. FiberFlex 40D is the simulation reference and is never printed, so it
#: has no slot here.
PRUSA_EXTRUDER_PETG: int = 2
PRUSA_EXTRUDER_POLYDISSOLVE: int = 4
PRUSA_EXTRUDER_VARIOSHORE: int = 5

#: Single-body, single TPU material. Supports are Slice
#: config for a second extruder (PolyDissolve S1); they are never in the mesh.
SINGLE_MATERIAL_NAME: str = "solid_material"
PRUSA_FILL_PATTERN: str = "rectilinear"
PRUSA_SUPPORT_CONFIG: Dict[str, int] = {
    "support_material": 1,
    "support_material_extruder": PRUSA_EXTRUDER_POLYDISSOLVE,
    "support_material_interface_extruder": PRUSA_EXTRUDER_POLYDISSOLVE,
    "support_material_interface_layers": 5,
}

#: Fixture plates: PETG (extruder 2, the loaded XL's PETG slot). The plate
#: interfaces share it, so plates and interfaces follow one PETG slot.
PRUSA_PLATE_INFILL: str = "15%"
PLATE_INTERFACE_INFILL_MM: float = 2.0
#: The plate OBJ is authored in metres for a 40 mm cube; it is scaled so its
#: footprint matches the cube and its thickness follows this reference size.
FASTENER_PLATE_REFERENCE_SIZE_MM: float = 40.0
FASTENER_PLATE_OBJ: str = "fastener_plate.obj"

CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-'
    'package.relationships+xml"/><Default Extension="model" ContentType="'
    'application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
)
RELATIONSHIPS = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
    'relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    '</Relationships>'
)

_AXIS = {"x": 0, "y": 1, "z": 2}
_FACE_STEP = {"min": -1, "max": +1}


class ExportError(RuntimeError):
    """The density field cannot be turned into the requested artifact."""


class PrintabilityError(ExportError):
    """The gate failed and the ``.3mf`` was therefore not written."""

    def __init__(self, report: "GateReport") -> None:
        super().__init__("printability gate failed: " + "; ".join(report.failures))
        self.report = report


# ---------------------------------------------------------------------------
# Geometry / report containers
# ---------------------------------------------------------------------------


@dataclass
class Geometry:
    """The printable geometry plus the masks the gate needs.

    ``solid`` is the mask actually exported: binarised, diagonal-repaired and
    culled to the load-path component. ``rho`` is the original field. Meshes are
    in millimetres; ``triangles`` are 0-based, outward-oriented.
    """

    vertices: "np.ndarray"
    triangles: "np.ndarray"
    rho: "np.ndarray"
    solid: "np.ndarray"
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    pitch: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    level: float = LEVEL
    fixed_face: str = "zmin"
    moved_face: str = "zmax"
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def num_vertices(self) -> int:
        return int(len(self.vertices))

    @property
    def num_triangles(self) -> int:
        return int(len(self.triangles))

    @property
    def solid_fraction(self) -> float:
        return float(self.solid.mean()) if self.solid.size else 0.0

    def bounds(self) -> Tuple[float, float, float, float, float, float]:
        if not len(self.vertices):
            return (0.0,) * 6
        lo = self.vertices.min(axis=0)
        hi = self.vertices.max(axis=0)
        return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


@dataclass
class GateReport:
    """The printability gate's numbers and verdict."""

    checks: Dict[str, Dict[str, object]]
    numbers: Dict[str, float]
    failures: list
    warnings: list

    @property
    def ok(self) -> bool:
        return not self.failures

    def summary(self) -> str:
        lines = ["printability gate: %s" % ("PASS" if self.ok else "FAIL")]
        for name, check in self.checks.items():
            state = "ok" if check["ok"] else "FAIL"
            lines.append(
                "  %-14s %-4s value=%s threshold=%s"
                % (name, state, check.get("value"), check.get("threshold"))
            )
            # A check that cannot fail says so where a reader looks: this console
            # is what a run quotes, and the note used to live only in the dict.
            if check.get("note"):
                lines.append("  %-14s      %s" % ("", check["note"]))
        for line in self.failures:
            lines.append("  - %s" % line)
        for line in self.warnings:
            lines.append("  ~ %s" % line)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "checks": self.checks,
            "numbers": self.numbers,
            "failures": self.failures,
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Well-composedness: the minimal repair of diagonal-only voxel contacts
# ---------------------------------------------------------------------------

_CUBE_OFFSETS: Tuple[Tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)
)

#: Outward-oriented CCW quad for each exposed cube face, as node offsets.
_FACE_QUADS: Dict[Tuple[int, int], Tuple[Tuple[int, int, int], ...]] = {
    (0, +1): ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
    (0, -1): ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
    (1, +1): ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
    (1, -1): ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
    (2, +1): ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
    (2, -1): ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
}

_TABLES: Optional[Tuple[object, object]] = None


def _manhattan(a, b) -> int:
    return sum(abs(x - y) for x, y in zip(a, b))


def _chebyshev(a, b) -> int:
    return max(abs(x - y) for x, y in zip(a, b))


def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _build_tables():
    """Build the critical-code table and the minimal fill table.

    A 2x2x2 block is *critical* when two cells of the same colour (solid or
    void) touch diagonally — sharing an edge or a corner, Chebyshev distance
    <= 1 but Manhattan distance >= 2 — without a same-colour face-path inside
    the block joining them. Such a block makes the voxel boundary non-manifold.
    ``FILL[code]`` is the least-popcount set of cells to add that makes the
    block non-critical; adding it everywhere, repeatedly, yields a
    well-composed mask whose boundary is a closed 2-manifold.
    """
    critical = [False] * 256
    for code in range(256):
        colour = [(code >> bit) & 1 for bit in range(8)]
        parent = list(range(8))
        for a in range(8):
            for b in range(a + 1, 8):
                if colour[a] == colour[b] and _manhattan(
                    _CUBE_OFFSETS[a], _CUBE_OFFSETS[b]
                ) == 1:
                    ra, rb = _find(parent, a), _find(parent, b)
                    if ra != rb:
                        parent[ra] = rb
        for a in range(8):
            for b in range(a + 1, 8):
                if colour[a] != colour[b]:
                    continue
                if _chebyshev(_CUBE_OFFSETS[a], _CUBE_OFFSETS[b]) <= 1 and \
                        _manhattan(_CUBE_OFFSETS[a], _CUBE_OFFSETS[b]) >= 2:
                    if _find(parent, a) != _find(parent, b):
                        critical[code] = True
    popcount = [bin(c).count("1") for c in range(256)]
    fill = [0] * 256
    for code in range(256):
        if not critical[code]:
            continue
        best, best_extra = 255, 99
        for cand in range(256):
            if (cand & code) != code or critical[cand]:
                continue
            extra = popcount[cand] - popcount[code]
            if extra < best_extra:
                best_extra, best = extra, cand
        fill[code] = best ^ code
    return (np.asarray(critical, bool), np.asarray(fill, np.uint8))


def _tables():
    global _TABLES
    if _TABLES is None:
        _TABLES = _build_tables()
    return _TABLES


def _block_codes(solid):
    nx, ny, nz = solid.shape
    codes = np.zeros((nx - 1, ny - 1, nz - 1), np.uint8)
    for bit, (dx, dy, dz) in enumerate(_CUBE_OFFSETS):
        codes |= (
            solid[dx:dx + nx - 1, dy:dy + ny - 1, dz:dz + nz - 1].astype(np.uint8)
            << bit
        )
    return codes


def _make_well_composed(solid):
    """Return ``(repaired, added)``: diagonal-only contacts resolved monotonically."""
    critical, fill = _tables()
    out = np.array(solid, bool, copy=True)
    before = int(out.sum())
    for _ in range(10_000):
        if min(out.shape) < 2:
            break
        codes = _block_codes(out)
        bad = critical[codes]
        if not bad.any():
            break
        idx = np.argwhere(bad)
        adds = fill[codes[bad]]
        for bit, (dx, dy, dz) in enumerate(_CUBE_OFFSETS):
            selected = ((adds >> bit) & 1).astype(bool)
            if not selected.any():
                continue
            chosen = idx[selected]
            out[chosen[:, 0] + dx, chosen[:, 1] + dy, chosen[:, 2] + dz] = True
    return out, int(out.sum()) - before


# ---------------------------------------------------------------------------
# Surface extraction
# ---------------------------------------------------------------------------


def _shift(mask, axis, step):
    out = np.zeros_like(mask)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    if step > 0:
        src[axis] = slice(1, None)
        dst[axis] = slice(0, -1)
    else:
        src[axis] = slice(0, -1)
        dst[axis] = slice(1, None)
    out[tuple(dst)] = mask[tuple(src)]
    return out


def _voxel_quads(solid):
    """Node-index quads for the boundary of ``solid`` (outside counts as void)."""
    ny, nz = solid.shape[1], solid.shape[2]
    stride_y, stride_z = nz + 1, 1
    scale = (ny + 1) * (nz + 1)
    quads = []
    for (axis, step), offsets in _FACE_QUADS.items():
        exposed = solid & ~_shift(solid, axis, step)
        cells = np.argwhere(exposed)
        if not len(cells):
            continue
        nodes = [
            (cells[:, 0] + dx) * scale + (cells[:, 1] + dy) * stride_y +
            (cells[:, 2] + dz) * stride_z
            for dx, dy, dz in offsets
        ]
        quads.append(np.stack(nodes, axis=1))
    if not quads:
        return np.zeros((0, 4), np.int64)
    return np.concatenate(quads, axis=0)


def _mesh_from_quads(quads, shape, origin, pitch):
    ny, nz = shape[1], shape[2]
    unique, inverse = np.unique(quads.ravel(), return_inverse=True)
    inverse = inverse.reshape(-1, 4)
    triangles = np.vstack([inverse[:, [0, 1, 2]], inverse[:, [0, 2, 3]]])

    scale = (ny + 1) * (nz + 1)
    i = unique // scale
    rem = unique % scale
    j = rem // (nz + 1)
    k = rem % (nz + 1)
    vertices = np.column_stack([i, j, k]).astype(np.float64)
    vertices = vertices * np.asarray(pitch, float) + np.asarray(origin, float)
    return vertices, triangles


def _taubin(vertices, triangles, lam=TAUBIN_LAMBDA, mu=TAUBIN_MU,
            iterations=TAUBIN_ITERATIONS):
    """Light Taubin smoothing; topology (hence watertightness) is untouched."""
    if iterations <= 0 or not len(triangles):
        return vertices
    edges = np.vstack([
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
    ])
    degree = np.zeros(len(vertices))
    np.add.at(degree, edges[:, 0], 1.0)
    np.add.at(degree, edges[:, 1], 1.0)
    degree[degree == 0] = 1.0
    out = vertices.astype(np.float64, copy=True)
    for _ in range(int(iterations)):
        for factor in (lam, mu):
            acc = np.zeros_like(out)
            np.add.at(acc, edges[:, 0], out[edges[:, 1]])
            np.add.at(acc, edges[:, 1], out[edges[:, 0]])
            out = out + factor * (acc / degree[:, None] - out)
    return out


def _parse_face(face):
    axis = _AXIS[face[0].lower()]
    step = _FACE_STEP[face[1:].lower()]
    return axis, step


def _face_layer_mask(solid, face):
    axis, step = _parse_face(face)
    index = 0 if step < 0 else solid.shape[axis] - 1
    layer = np.zeros_like(solid)
    if axis == 0:
        layer[index, :, :] = solid[index, :, :]
    elif axis == 1:
        layer[:, index, :] = solid[:, index, :]
    else:
        layer[:, :, index] = solid[:, :, index]
    return layer


def _keep_load_path_component(solid, fixed_face, moved_face):
    """Keep the component joining the fixed and moved faces; else the largest."""
    structure = _ndimage.generate_binary_structure(3, 1)
    labels, count = _ndimage.label(solid, structure=structure)
    fixed_labels = set(np.unique(labels[_face_layer_mask(solid, fixed_face)])) - {0}
    moved_labels = set(np.unique(labels[_face_layer_mask(solid, moved_face)])) - {0}
    connecting = sorted(fixed_labels & moved_labels)
    sizes = np.bincount(labels.ravel())
    if connecting:
        keep = set(connecting)
        reason = "load-path component"
    else:
        keep = {int(np.argmax(sizes[1:]) + 1)} if count else set()
        reason = "largest component (no fixed-to-moved load path found)"
    mask = np.isin(labels, list(keep)) if keep else np.zeros_like(solid)
    return mask, labels, {
        "components": int(count),
        "load_path_found": bool(connecting),
        "kept_reason": reason,
        "kept_labels": sorted(int(v) for v in keep),
    }


def isosurface(rho, level: float = LEVEL, *, pitch=1.0, origin=(0.0, 0.0, 0.0),
               resolve_diagonals: bool = True, smooth: int = TAUBIN_ITERATIONS,
               keep_load_path: bool = True, fixed_face: str = "zmin",
               moved_face: str = "zmax") -> Geometry:
    """Isosurface a per-cell ``DG0`` density field at ``rho >= level``.

    ``rho`` is the run's grid-ordered density in the mesh's flat order
    (``x + nx*y + nx*ny*z``, x fastest -> a C-order reshape is ``(nz, ny, nx)``);
    it is re-ordered to ``(nx, ny, nz)`` here. ``pitch`` and
    ``origin`` give the millimetre lattice; ``fixed_face`` / ``moved_face`` name
    the two boundary faces the load path must join (``"zmin"``/``"zmax"`` for the
    encastre bottom and the driven top).
    """
    _require()
    field = np.asarray(rho, dtype=np.float64)
    if not np.isfinite(field).all():
        raise ExportError(
            "density field contains non-finite values (NaN or inf); a NaN "
            "compares false against the level and would be exported as void")
    if field.ndim != 3:
        raise ExportError(
            "rho must be a 3-D array in the saved (nz, ny, nx) order, got %r"
            % (field.shape,))
    # the run saves ``rho_grid`` in the mesh's flat grid order
    # (``x + nx*y + nx*ny*z``, x fastest), so a C-order ``reshape((n,)*3)``
    # makes it ``(nz, ny, nx)`` -- axis 0 is z and axis 2 is x. Re-order to
    # ``(nx, ny, nz)`` here so the mesh vertices, the ``zmin``/``zmax``
    # fixed/moved face test, and the fixture plates all land on the physical
    # FEA axes (z = the fixed-bottom / driven-top actuation axis).
    field = np.ascontiguousarray(field.transpose(2, 1, 0))
    if isinstance(pitch, (int, float)):
        pitch = (float(pitch),) * 3

    raw = field >= level
    meta: Dict[str, object] = {"solid_cells_raw": int(raw.sum())}
    if resolve_diagonals:
        solid, added = _make_well_composed(raw)
        meta["diagonal_repair_added"] = added
    else:
        solid = raw
        meta["diagonal_repair_added"] = 0

    if keep_load_path and solid.any():
        solid, _, info = _keep_load_path_component(solid, fixed_face, moved_face)
        meta.update(info)
    else:
        meta["components"] = None
        meta["load_path_found"] = None
        meta["kept_reason"] = "all components"
    meta["kept_cells"] = int(solid.sum())
    meta["dropped_cells"] = int(raw.sum()) + int(meta["diagonal_repair_added"]) \
        - int(solid.sum())

    quads = _voxel_quads(solid)
    vertices, triangles = _mesh_from_quads(quads, solid.shape, origin, pitch)
    if smooth and len(vertices):
        vertices = _taubin(vertices, triangles, iterations=int(smooth))

    return Geometry(
        vertices=vertices,
        triangles=triangles,
        rho=field,
        solid=solid,
        origin=tuple(float(v) for v in origin),
        pitch=tuple(float(v) for v in pitch),
        level=float(level),
        fixed_face=fixed_face,
        moved_face=moved_face,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Mesh diagnostics
# ---------------------------------------------------------------------------


def _edge_keys(triangles, num_vertices):
    edges = np.vstack([
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
    ])
    edges = np.sort(edges, axis=1)
    return edges[:, 0].astype(np.int64) * num_vertices + edges[:, 1]


def mesh_is_watertight(geometry: Geometry) -> Tuple[bool, int]:
    """True iff every mesh edge is shared by exactly two triangles.

    Returns ``(watertight, non_manifold_edges)``; a closed 2-manifold has no
    edge used once (a hole) or more than twice (a non-manifold fin).
    """
    _require()
    if not geometry.num_triangles:
        return False, 0
    keys = _edge_keys(geometry.triangles, geometry.num_vertices)
    _, counts = np.unique(keys, return_counts=True)
    bad = int((counts != 2).sum())
    return bad == 0, bad


def mesh_component_count(geometry: Geometry) -> int:
    """Vertex-connected components of the triangle mesh."""
    _require()
    if not geometry.num_triangles:
        return 0
    parent = list(range(geometry.num_vertices))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tri in geometry.triangles:
        ra = find(int(tri[0]))
        for other in tri[1:]:
            rb = find(int(other))
            if ra != rb:
                parent[rb] = ra
    used = np.unique(geometry.triangles)
    return len({find(int(v)) for v in used})


# ---------------------------------------------------------------------------
# Printability gate (checks C1-C5, C8)
# ---------------------------------------------------------------------------


def printability_gate(geometry: Geometry, *, line_width_mm: float = PRINT_LINE_WIDTH_MM,
                      near_solid_fraction: float = NEAR_SOLID_FRACTION,
                      enclosed_void_fraction: float = ENCLOSED_VOID_FLAG_FRACTION
                      ) -> GateReport:
    """Run the gate on the geometry that would be written.

    C1 every 6-connected component joins the fixed and the moved face (a body
    may have several compliant legs — the plates bond them into one part — but
    not a component that reaches one face only or neither), C2 at least one
    fixed-to-moved load path, C3 enclosed void, C4 solid fraction, C5 minimum
    feature versus the print floor, plus a mesh-integrity check that the
    exported surface is closed.
    """
    _require()
    solid = geometry.solid
    pitch = np.asarray(geometry.pitch, float)
    total = int(solid.size)
    failures: list = []
    warnings: list = []
    checks: Dict[str, Dict[str, object]] = {}
    numbers: Dict[str, float] = {}

    if total == 0 or not solid.any():
        return GateReport(
            checks={"connectivity": {
                "ok": False, "value": "components=0",
                "threshold": "every component joins the fixed and the moved face"}},
            numbers={"solid_fraction": 0.0},
            failures=["no solid cells at rho >= %g" % geometry.level],
            warnings=[],
        )

    structure6 = _ndimage.generate_binary_structure(3, 1)
    labels6, components6 = _ndimage.label(solid, structure=structure6)
    _, components26 = _ndimage.label(solid, structure=np.ones((3, 3, 3), bool))
    numbers["components_6"] = int(components6)
    numbers["components_26"] = int(components26)

    fixed = _face_layer_mask(solid, geometry.fixed_face)
    moved = _face_layer_mask(solid, geometry.moved_face)
    fixed_labels = set(np.unique(labels6[fixed])) - {0}
    moved_labels = set(np.unique(labels6[moved])) - {0}
    load_path = bool(fixed_labels & moved_labels) and bool(fixed.any()) and bool(moved.any())

    # C1: *every* 6-connected component must join both faces. A body may be
    # several compliant legs -- the two plates bond them into one part -- so a
    # second component is not an island when it too runs fixed to moved. A
    # component on one face alone, or on neither, still is: it would print
    # detached from the plate it does not reach.
    component_labels = set(range(1, int(components6) + 1))
    spanning_labels = (fixed_labels & moved_labels) & component_labels
    fixed_only = fixed_labels - moved_labels
    moved_only = moved_labels - fixed_labels
    on_neither = component_labels - fixed_labels - moved_labels
    stranded = fixed_only | moved_only | on_neither
    connectivity_ok = bool(component_labels) and not stranded
    numbers["components_spanning"] = len(spanning_labels)
    numbers["components_stranded"] = len(stranded)
    checks["connectivity"] = {
        "ok": connectivity_ok,
        "value": "components=%d spanning=%d fixed_only=%d moved_only=%d neither=%d"
                 % (components6, len(spanning_labels), len(fixed_only),
                    len(moved_only), len(on_neither)),
        "threshold": "every component joins the fixed and the moved face",
    }
    if not connectivity_ok:
        failures.append(
            "C1: %d of %d face-connected solid components do not join both "
            "faces (%d on the fixed face only, %d on the moved face only, "
            "%d on neither)"
            % (len(stranded), components6, len(fixed_only), len(moved_only),
               len(on_neither)))
    if components26 != components6:
        warnings.append("C1: %d 26-connected vs %d 6-connected components "
                        "(diagonal-only contacts survived)" % (components26, components6))
    if not load_path:
        failures.append("C2: solid does not connect the fixed face (%s) to the "
                        "moved face (%s)" % (geometry.fixed_face, geometry.moved_face))

    void_labels, void_count = _ndimage.label(~solid, structure=structure6)
    exterior = set()
    for axis in range(3):
        for index in (0, -1):
            plane = np.take(void_labels, index, axis=axis)
            exterior |= set(np.unique(plane))
    sizes = np.bincount(void_labels.ravel())
    enclosed_sizes = [
        int(sizes[label]) for label in range(1, void_count + 1)
        if label not in exterior
    ]
    largest_enclosed = max(enclosed_sizes) if enclosed_sizes else 0
    largest_fraction = largest_enclosed / float(total)
    numbers["enclosed_void_count"] = len(enclosed_sizes)
    numbers["largest_enclosed_void_fraction"] = largest_fraction
    enclosed_ok = largest_fraction < enclosed_void_fraction
    checks["enclosed_void"] = {
        "ok": enclosed_ok,
        "value": "count=%d largest=%.3f" % (len(enclosed_sizes), largest_fraction),
        "threshold": "< %.2f of domain" % enclosed_void_fraction,
    }
    if not enclosed_ok:
        failures.append("C3: enclosed void is %.1f%% of the domain (>= %.0f%%)"
                        % (100 * largest_fraction, 100 * enclosed_void_fraction))

    fraction = float(solid.mean())
    numbers["solid_fraction"] = fraction
    solid_ok = fraction < near_solid_fraction
    checks["solid_fraction"] = {
        "ok": solid_ok,
        "value": "%.4f" % fraction,
        "threshold": "< %.2f" % near_solid_fraction,
    }
    if not solid_ok:
        failures.append("C4: solid fraction %.3f is near-solid (>= %.2f), the "
                        "known degenerate cube" % (fraction, near_solid_fraction))

    edt = _ndimage.distance_transform_edt(solid, sampling=pitch)
    ridge = solid & (edt > 0) & (edt >= _ndimage.maximum_filter(edt, size=3) - 1e-9)
    thickness = 2.0 * edt[ridge] if ridge.any() else np.array([0.0])
    min_feature = float(np.percentile(thickness, 5))
    floor = max(2.0 * float(pitch.max()), 2.0 * float(line_width_mm))
    numbers["min_feature_mm"] = min_feature
    numbers["min_feature_min_mm"] = float(thickness.min())
    numbers["print_floor_mm"] = floor
    feature_ok = min_feature >= floor
    # The thinnest member this voxel mesh can represent measures exactly 2h, and
    # the floor is max(2h, 2*line_width). Whenever 2*line_width <= 2h the floor is
    # at or below that minimum, so the test cannot fail: it records the geometry,
    # it does not certify a minimum feature. Say which one it is.
    discriminating = floor > 2.0 * float(pitch.max()) + 1e-12
    checks["min_feature"] = {
        "ok": feature_ok,
        "value": "%.3f mm (min %.3f)" % (min_feature, float(thickness.min())),
        "threshold": ">= %.3f mm (max(2h, 2x%.2f))" % (floor, line_width_mm),
        "discriminating": discriminating,
    }
    if not discriminating:
        checks["min_feature"]["note"] = (
            "the floor is at or below 2h, the thinnest member this mesh can "
            "represent, so this check cannot fail at this resolution")
    if not feature_ok:
        failures.append("C5: minimum feature %.3f mm below the print floor %.3f mm"
                        % (min_feature, floor))

    watertight, bad_edges = mesh_is_watertight(geometry)
    mesh_components = mesh_component_count(geometry)
    numbers["mesh_non_manifold_edges"] = bad_edges
    numbers["mesh_components"] = mesh_components
    # "No holes" is closedness. A deliberate enclosed cavity adds a second,
    # still-closed inner shell and is C3's business, not a hole.
    mesh_ok = watertight
    checks["surface_integrity"] = {
        "ok": mesh_ok,
        "value": "watertight=%s shells=%d bad_edges=%d"
                 % (watertight, mesh_components, bad_edges),
        "threshold": "closed 2-manifold (every edge in two faces)",
    }
    if not mesh_ok:
        failures.append("C8: exported surface has holes / non-manifold edges "
                        "(watertight=%s, bad edges=%d)" % (watertight, bad_edges))

    if geometry.meta.get("diagonal_repair_added"):
        warnings.append("diagonal-only contacts repaired by adding %d cell(s)"
                        % int(geometry.meta["diagonal_repair_added"]))
    numbers["dropped_cells"] = int(geometry.meta.get("dropped_cells", 0))

    return GateReport(checks=checks, numbers=numbers, failures=failures,
                      warnings=warnings)


# ---------------------------------------------------------------------------
# Fixture plates
# ---------------------------------------------------------------------------

def _box(x0, x1, y0, y1, z0, z1):
    """Axis-aligned box as ``(vertices, faces)``, 0-based faces."""
    vertices = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    faces = [
        (4, 5, 6, 7), (0, 3, 2, 1), (0, 1, 5, 4),
        (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5),
    ]
    return vertices, faces


def _combine(meshes):
    """Concatenate ``(vertices, faces)`` meshes, offsetting face indices."""
    vertices, faces = [], []
    for mesh_vertices, mesh_faces in meshes:
        offset = len(vertices)
        vertices.extend(tuple(float(value) for value in vertex)
                        for vertex in mesh_vertices)
        faces.extend(tuple(int(index) + offset for index in face)
                     for face in mesh_faces)
    return vertices, faces


def _read_obj(path):
    """Read a triangular/quad OBJ into ``(vertices, faces)``; faces are 0-based."""
    vertices, faces = [], []
    with open(path) as source:
        for line in source:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append(tuple(float(value) for value in fields[1:4]))
            elif fields[0] == "f":
                faces.append(tuple(int(value.split("/")[0]) - 1
                                   for value in fields[1:]))
    return vertices, faces


def _plates(bounds):
    """Return the two mounting plates as one ``(vertices, faces)`` mesh.

    The ``fastener_plate.obj`` asset is authored in metres (40 mm square); it is
    scaled so its footprint fills the cube and placed just below ``zmin`` and
    just above ``zmax`` — the inherited placement, ported unchanged. The engraved label
    is deliberately **absent**; labels are added by hand.
    """
    source_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               FASTENER_PLATE_OBJ)
    vertices, faces = _read_obj(source_path)
    source_x = [point[0] for point in vertices]
    source_y = [point[1] for point in vertices]
    source_z = [point[2] for point in vertices]
    x0, x1, y0, y1, z0, z1 = bounds
    source_width = max(source_x) - min(source_x)
    source_depth = max(source_y) - min(source_y)
    source_height = max(source_z) - min(source_z)
    if source_width <= 0.0 or source_depth <= 0.0 or source_height <= 0.0:
        raise ExportError("%s has invalid dimensions" % FASTENER_PLATE_OBJ)
    scale_x = (x1 - x0) / source_width
    scale_y = (y1 - y0) / source_depth
    scale_z = FASTENER_PLATE_REFERENCE_SIZE_MM / max(source_width, source_depth)
    center_x = (min(source_x) + max(source_x)) / 2.0
    center_y = (min(source_y) + max(source_y)) / 2.0
    plate_height = source_height * scale_z

    def placed(base_z):
        return [
            ((x - center_x) * scale_x + (x0 + x1) / 2.0,
             (y - center_y) * scale_y + (y0 + y1) / 2.0,
             (z - min(source_z)) * scale_z + base_z)
            for x, y, z in vertices
        ], faces

    bottom = placed(z0 - plate_height)
    top = placed(z1)
    return _combine((bottom, top))


def _plate_interface_modifiers(bounds, thickness=PLATE_INTERFACE_INFILL_MM):
    """The 2 mm solid interface layers under the bottom and over the top plate."""
    x0, x1, y0, y1, z0, z1 = bounds
    return [
        ("plate_interface_bottom",) +
        _box(x0, x1, y0, y1, z0 - thickness, z0) +
        (PRUSA_EXTRUDER_PETG, "100%", "Modifier"),
        ("plate_interface_top",) +
        _box(x0, x1, y0, y1, z1, z1 + thickness) +
        (PRUSA_EXTRUDER_PETG, "100%", "Modifier"),
    ]


def _append_plate_volumes(volumes, plates, bounds):
    """Append the plates and their interfaces, in the inherited order."""
    return volumes + [
        ("plates", plates[0], plates[1], PRUSA_EXTRUDER_PETG,
         PRUSA_PLATE_INFILL, "ModelPart"),
    ] + _plate_interface_modifiers(bounds)


def cube_bounds(geometry: Geometry) -> Tuple[float, float, float, float, float, float]:
    """The cube the density grid spans, in millimetres (plates are sized to it)."""
    lo = np.asarray(geometry.origin, dtype=float)
    hi = lo + np.asarray(geometry.rho.shape, dtype=float) \
        * np.asarray(geometry.pitch, dtype=float)
    return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


# ---------------------------------------------------------------------------
# PrusaSlicer .3mf
# ---------------------------------------------------------------------------


def _triangles(faces):
    for face in faces:
        face = [int(index) for index in face]
        for index in range(1, len(face) - 1):
            yield face[0], face[index], face[index + 1]


def _mesh_xml(vertices, triangles):
    lines = ["<mesh><vertices>"]
    lines.extend(
        '<vertex x="%s" y="%s" z="%s"/>' % (v[0], v[1], v[2]) for v in vertices
    )
    lines.append("</vertices><triangles>")
    lines.extend(
        '<triangle v1="%d" v2="%d" v3="%d"/>' % tri for tri in triangles
    )
    lines.append("</triangles></mesh>")
    return lines


def _prusa_print_config():
    lines = ["; generated by flexure_to.export ", ""]
    lines.extend(
        "; %s = %s" % (key, PRUSA_SUPPORT_CONFIG[key])
        for key in sorted(PRUSA_SUPPORT_CONFIG)
    )
    return "\n".join(lines) + "\n"


def _write_archive(path, model_lines, metadata):
    import zipfile

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", CONTENT_TYPES)
        archive.writestr("_rels/.rels", RELATIONSHIPS)
        archive.writestr("3D/3dmodel.model", "\n".join(model_lines))
        for name, content in metadata.items():
            archive.writestr(name, content)


def _assemble_object(volumes):
    """One 3MF object from named volumes.

    ``volumes`` are ``(name, vertices, faces, extruder, infill, volume_type)``
    (faces triangles or quads); returns ``(vertices, triangles, specs)`` where
    ``specs`` are ``(name, first_triangle, last_triangle, extruder, infill,
    volume_type)`` with the triangle indices already offset into the object.
    """
    vertices, triangles, specs = [], [], []
    for name, mesh_vertices, mesh_faces, extruder, infill, volume_type in volumes:
        offset = len(vertices)
        vertices.extend(tuple(float(value) for value in vertex)
                        for vertex in mesh_vertices)
        first = len(triangles)
        triangles.extend(
            (int(a) + offset, int(b) + offset, int(c) + offset)
            for a, b, c in _triangles(mesh_faces)
        )
        specs.append((name, first, len(triangles) - 1, int(extruder),
                      str(infill), str(volume_type)))
    return vertices, triangles, specs


def _write_3mf(path, geometry: Geometry, run_name: str,
               volume_name: str = SINGLE_MATERIAL_NAME,
               extruder: int = PRUSA_EXTRUDER_VARIOSHORE,
               infill: str = "100%", fixture_plates=None):
    # 3MF triangle indices are zero-based (unlike OBJ, which is one-based); the
    # internal ``geometry.triangles`` are already zero-based, so they are written
    # through unchanged. lib3mf rejects the OBJ-style +1 with "Invalid model node
    # index" (the last vertex is referenced one past the end), and PrusaSlicer
    # then reports "Loading of a model failed".
    #
    # ``fixture_plates`` is ``None`` for the bare single-body model, or the
    # plate bounds to append the fixture plates and their interfaces.
    body = (volume_name, geometry.vertices, geometry.triangles, extruder, infill,
            "ModelPart")
    volumes = [body]
    if fixture_plates is not None:
        plate_mesh = _plates(fixture_plates)
        volumes = _append_plate_volumes(volumes, plate_mesh, fixture_plates)
    vertices, triangles, specs = _assemble_object(volumes)

    model = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xmlns="http://schemas.microsoft.com/'
        '3dmanufacturing/core/2015/02"><resources>',
        '<object id="1" type="model">',
        '<metadata type="object" key="name" value="%s"/>' % run_name,
    ]
    model.extend(_mesh_xml(vertices, triangles))
    model.extend([
        "</object></resources>",
        '<build><item objectid="1"/></build></model>',
    ])
    config = [
        '<?xml version="1.0" encoding="UTF-8"?><config>',
        '<object id="1" instances_count="1">',
    ]
    for name, first, last, spec_extruder, spec_infill, volume_type in specs:
        config.extend([
            '<volume firstid="%d" lastid="%d">' % (first, last),
            '<metadata type="volume" key="name" value="%s"/>' % name,
            '<metadata type="volume" key="volume_type" value="%s"/>'
            % volume_type,
            '<metadata type="volume" key="extruder" value="%d"/>'
            % spec_extruder,
            '<metadata type="volume" key="fill_density" value="%s"/>'
            % spec_infill,
            '<metadata type="volume" key="fill_pattern" value="%s"/>'
            % PRUSA_FILL_PATTERN,
            "</volume>",
        ])
    config.extend(["</object>", "</config>"])
    _write_archive(path, model, {
        "Metadata/Slic3r_PE.config": _prusa_print_config(),
        "Metadata/Slic3r_PE_model.config": "\n".join(config),
    })


# ---------------------------------------------------------------------------
# Dependency-free preview PNG + OBJ
# ---------------------------------------------------------------------------


def _png_chunk(kind, data):
    checksum = binascii.crc32(kind + data) & 0xffffffff
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)


def write_png(path, rgb):
    """Write an ``(H, W, 3)`` ``uint8`` array as a PNG (no matplotlib)."""
    _require()
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width = image.shape[0], image.shape[1]
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(path, "wb") as output:
        output.write(b"\x89PNG\r\n\x1a\n")
        output.write(_png_chunk(b"IHDR", header))
        output.write(_png_chunk(b"IDAT", zlib.compress(raw, 9)))
        output.write(_png_chunk(b"IEND", b""))


def preview_panels(geometry: Geometry):
    """The four tiles of the preview PNG: silhouette, then three mid-sections.

    A hollow design projects to one filled square — the silhouette of the
    release's coarse example is a flat block of one colour — so the projection
    alone cannot show a sealed cavity or a lost load path. The three mid-sections
    can: a tile is dark where the exported solid is, so a cavity is the light
    region inside it. The tiles are in the exporter's own axes, ``(nx, ny, nz)``
    with ``z`` the actuation axis (``zmin`` fixed, ``zmax`` driven).
    """
    solid = np.asarray(geometry.solid, bool)            # (nx, ny, nz)
    nx, ny, nz = solid.shape
    return [
        ("projection along x", solid.any(axis=0)),      # (ny, nz) — the old silhouette
        ("section at mid-z", solid[:, :, nz // 2]),     # (nx, ny) — the plan view
        ("section at mid-y", solid[:, ny // 2, :]),     # (nx, nz)
        ("section at mid-x", solid[nx // 2, :, :]),     # (ny, nz)
    ]


def write_preview(path, geometry: Geometry, scale: int = 4):
    """A PNG strip of the exported solid: silhouette plus three mid-sections.

    Islands and holes stay visible in the projection; a cavity shows as the light
    region inside a section. Grey separates the tiles, dark is solid, light is
    void. ``scale`` magnifies one cell to ``scale`` pixels.
    """
    _require()
    tiles = preview_panels(geometry)
    size = max(int(tile.shape[0]) for _, tile in tiles)
    solid_rgb = np.array([40, 40, 40], np.uint8)
    void_rgb = np.array([250, 250, 250], np.uint8)
    gap_rgb = np.array([170, 170, 170], np.uint8)
    strip: list[np.ndarray] = []
    for index, (_, tile) in enumerate(tiles):
        if index:
            strip.append(np.tile(gap_rgb, (size, 1, 1)))     # one column between tiles
        image = np.where(np.asarray(tile, bool)[..., None], solid_rgb, void_rgb)
        pad = size - image.shape[0]
        if pad > 0:                                          # a non-cubic mask, centred
            image = np.concatenate([np.tile(void_rgb, (pad, image.shape[1], 1)), image])
        strip.append(image)
    image = np.concatenate(strip, axis=1)
    factor = max(1, int(scale))
    image = np.kron(image, np.ones((factor, factor, 1), np.uint8))
    write_png(path, image)


def write_obj(geometry: Geometry, path: str):
    """Write the exported surface as an OBJ (millimetres, 1-based)."""
    with open(path, "w") as output:
        output.write("# flexure_to.export surface, rho >= %g; units mm\n"
                     % geometry.level)
        output.writelines(
            "v %g %g %g\n" % (v[0], v[1], v[2]) for v in geometry.vertices
        )
        output.writelines(
            "f %d %d %d\n" % (a + 1, b + 1, c + 1)
            for a, b, c in geometry.triangles
        )


def grid_of(field, n=None, *, run_file: str = ""):
    """The field as an ``(n, n, n)`` grid, refusing a grid that disagrees.

    One check for both readers of a saved field — ``cli export`` and the
    printed-FEA evaluator. A field that is not a cube, or whose edge is not the
    run's ``mesh.n``, describes a different discretisation: exporting it would
    rescale the part and re-solving it would answer for another mesh. ``n=None``
    derives the edge from the cell count (a bare ``.npz`` sized with
    ``--cube-mm``); with an ``n``, a different edge is refused.
    """
    _require()
    arr = np.asarray(field)
    size = int(arr.size)
    edge = int(round(size ** (1.0 / 3.0)))
    for cand in (edge - 1, edge + 1):          # float rounding at large sizes
        if cand > 0 and cand ** 3 == size:
            edge = cand
    if edge ** 3 != size:
        raise ValueError(
            "density field has %d cells, not a cube: %r" % (size, arr.shape))
    if n is not None and int(n) != edge:
        raise ValueError(
            "density field is %d^3 cells but %s has mesh.n=%d; the field and "
            "the run describe different meshes"
            % (edge, run_file or "run.yaml", int(n)))
    return arr.reshape((edge, edge, edge))


def load_density(path: str, key: str = "rho_grid"):
    """Load a ``rho_grid`` field from a run's ``.npz``.

    Every failure is an :class:`ExportError` naming the file, so a caller can
    tell "this input is broken" from "this design is not printable".
    """
    _require()
    try:
        data = np.load(path, allow_pickle=False)
    except Exception as exc:  # numpy raises ValueError/OSError/BadZipFile
        raise ExportError("%s: cannot read density field (%s: %s)"
                          % (path, type(exc).__name__, exc)) from exc
    if isinstance(data, np.ndarray):
        raise ExportError(
            "%s is a bare array (.npy), not a run archive (.npz) with a %r key"
            % (path, key))
    with data:
        keys = list(getattr(data, "files", []) or [])
        if key not in keys:
            raise ExportError("%s has no %r key (keys: %s)"
                              % (path, key, ", ".join(keys) or "none"))
        return data[key]


def recorded_cutoff(run_dir: str, default: float = LEVEL) -> float:
    """The cutoff a run recorded, or ``default`` when none is readable.

    ``flexure_to.cli evaluate`` writes the print threshold as ``meta.cutoff`` in
    ``<run>/evaluation.json``. A run that has not been evaluated has no recorded
    cutoff, so the exporter keeps its own default; a value outside ``0..1`` is
    treated as unreadable rather than trusted.
    """
    path = os.path.join(os.fspath(run_dir), "evaluation.json")
    try:
        with open(path, "r") as fh:
            document = json.load(fh)
        value = ((document.get("meta") or {}) or {}).get("cutoff")
    except (OSError, ValueError, TypeError, AttributeError):
        return float(default)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = float(value)
        if 0.0 <= value <= 1.0:
            return value
    return float(default)


def write_3mf(config, geometry: Geometry, out_path: str, *,
              line_width_mm: float = PRINT_LINE_WIDTH_MM, force: bool = False,
              preview: bool = True, fixture_plates: bool = True,
              extruder: int = PRUSA_EXTRUDER_VARIOSHORE,
              name: str | None = None) -> GateReport:
    """Gate then write the PrusaSlicer ``.3mf`` (+ ``_preview.png``).

    The gate runs first and the file is **not** written on failure, unless
    ``force`` is set. ``config`` is accepted for call compatibility and is not
    read: the artefact's identity is ``name``. ``fixture_plates``
    (default on) appends the fixture mounting plates and their 2 mm
    interfaces to the single TPU body; no label is engraved (added by hand).
    """
    _require()
    report = printability_gate(geometry, line_width_mm=line_width_mm)
    if not report.ok and not force:
        raise PrintabilityError(report)

    out_path = os.fspath(out_path)
    stem, _ = os.path.splitext(out_path)
    # ``name`` is run identity, not the output filename: deriving it from the
    # filename made the same run export to different bytes.
    name = name or os.path.splitext(os.path.basename(out_path))[0] or "flexure"
    plates = cube_bounds(geometry) if fixture_plates else None
    _write_3mf(out_path, geometry, name, fixture_plates=plates,
               extruder=int(extruder))
    if preview:
        write_preview(stem + "_preview.png", geometry)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _require():
    if np is None or _ndimage is None:
        raise ExportError(
            "flexure_to.export needs numpy and scipy.ndimage; run it inside the "
            "Firedrake environment (or `pip install numpy scipy`)."
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Export a rho_grid .npz to a watertight .3mf with no "
                    "detached islands.")
    parser.add_argument("npz", help="run .npz with a rho_grid key")
    parser.add_argument("--key", default="rho_grid")
    parser.add_argument("--out", default=None, help="output .3mf (default: beside the npz)")
    parser.add_argument("--cube-mm", type=float, default=None,
                        help="cube edge; sets the pitch as cube/n")
    parser.add_argument("--n", type=int, default=None,
                        help="grid size for the pitch (default: the field's edge); "
                             "a value that differs from the field or run.yaml is refused")
    parser.add_argument("--cutoff", "--level", dest="cutoff", type=float, default=None,
                        help="binarisation cutoff, rho >= CUTOFF (default: the run's "
                             "recorded evaluation cutoff when readable, else %.2f); "
                             "--level is an alias" % LEVEL)
    parser.add_argument("--line-width-mm", type=float, default=PRINT_LINE_WIDTH_MM)
    parser.add_argument("--smooth", type=int, default=TAUBIN_ITERATIONS)
    parser.add_argument("--no-repair-diagonals", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="write even if the gate fails; a refused part goes "
                             "to <out>-inspection.3mf (an inspection copy, not a "
                             "certified part)")
    parser.add_argument("--obj", action="store_true", help="also write an OBJ")
    parser.add_argument("--no-plates", action="store_true",
                        help="omit the fixture plates ")
    args = parser.parse_args(argv)

    _require()
    field_dir = os.path.dirname(os.path.abspath(args.npz))
    run_file = os.path.join(field_dir, "run.yaml")
    cube_mm = args.cube_mm
    run_n = None
    if cube_mm is None and os.path.exists(run_file):
        import yaml

        try:
            with open(run_file, "r") as fh:
                document = yaml.safe_load(fh) or {}
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print("export: cannot read %s: %s" % (run_file, exc),
                  file=sys.stderr)
            return 2
        mesh = document.get("mesh") if isinstance(document, dict) else None
        mesh = mesh if isinstance(mesh, dict) else {}
        try:
            cube_mm = float(mesh.get("cube_size_mm", 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            print("export: %s: mesh.cube_size_mm is not a number (%s)"
                  % (run_file, exc), file=sys.stderr)
            return 2
        run_n = mesh.get("n")
    try:
        rho = grid_of(load_density(args.npz, key=args.key), run_n,
                      run_file=run_file if run_n is not None else "")
    except (ExportError, TypeError, ValueError, OverflowError) as exc:
        print("export: %s" % exc, file=sys.stderr)
        return 2
    edge = int(rho.shape[0])
    if args.n is not None and int(args.n) != edge:
        print("export: --n %d does not match the %d^3 density field in %s; "
              "the pitch would rescale the part"
              % (int(args.n), edge, args.npz), file=sys.stderr)
        return 2
    n = edge if args.n is None else int(args.n)
    if not cube_mm:
        print("export: the physical scale is unknown: pass --cube-mm, or keep "
              "run.yaml beside the field", file=sys.stderr)
        return 2
    cutoff = args.cutoff
    if cutoff is None:
        cutoff = recorded_cutoff(field_dir)
    if not 0.0 <= cutoff <= 1.0:
        print("export: --cutoff must be in 0..1, got %g" % cutoff,
              file=sys.stderr)
        return 2
    pitch = float(cube_mm) / float(n)
    out = args.out or (os.path.splitext(args.npz)[0] + ".3mf")
    geometry = isosurface(
        rho, level=cutoff, pitch=pitch, smooth=args.smooth,
        resolve_diagonals=not args.no_repair_diagonals,
    )
    inspection = False
    if args.force:
        # Only a forced write of a refused design is an inspection copy. Gate
        # once here to choose the name; write_3mf runs the same gate again.
        inspection = not printability_gate(
            geometry, line_width_mm=args.line_width_mm).ok
    if inspection:
        stem, ext = os.path.splitext(out)
        out = stem + "-inspection" + (ext or ".3mf")
    try:
        report = write_3mf(geometry=geometry, config=None, out_path=out,
                           line_width_mm=args.line_width_mm, force=args.force,
                           fixture_plates=not args.no_plates)
        # The gate runs inside write_3mf; an OBJ is written only after it has
        # accepted the part, so a refused design leaves no valid-looking OBJ.
        if args.obj:
            write_obj(geometry, os.path.splitext(out)[0] + ".obj")
    except PrintabilityError as exc:
        print(exc)
        return 1
    print(report.summary())
    if inspection:
        print("export: wrote inspection copy %s (--force: not a certified part)"
              % out)
    elif args.force:
        print("export: gate passed; wrote %s (--force was not needed)" % out)
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
