"""Spatial mesh: uniform cells per layer, sized by optical thickness.

cells per layer = max(MIN_CELLS, ceil(thickness * max_g Sigma_g / tau_max)), or the layer's `cells`.

First layer: the first-collision source varies as 1/r^2 near the point source, so cells there are
graded geometrically, width <= SOURCE_GRADING * r (not below FIRST_CELL_FRACTION of the uniform width
h), until they reach h; uniform cells of width <= h follow. Much smaller first cells (1e-3 h) add
decades of 1/r^2 dynamic range that made the c = 0.99, 120 mfp within-group GMRES stall. Without this, S16 with tau_max = 0.25
overestimates the collided flux at 0.5 mfp by ~20 % (exact one-group Green's function). A layer
with an explicit `cells` count is always uniform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MIN_CELLS = 10
SOURCE_GRADING = 0.1
FIRST_CELL_FRACTION = 0.1


@dataclass(frozen=True)
class Mesh:
    edges: np.ndarray  # n_cells+1 radii (cm), edges[0] = source cavity radius
    layer_of_cell: np.ndarray  # n_cells, layer index
    layer_faces: np.ndarray  # L+1 face indices; layer k spans faces layer_faces[k]..layer_faces[k+1]

    @property
    def n_cells(self) -> int:
        return len(self.edges) - 1

    @property
    def widths(self) -> np.ndarray:
        return np.diff(self.edges)

    @property
    def volumes(self) -> np.ndarray:
        return 4.0 * np.pi / 3.0 * np.diff(self.edges**3)

    @property
    def areas(self) -> np.ndarray:
        return 4.0 * np.pi * self.edges**2

    @property
    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    def cell_values(self, per_layer) -> np.ndarray:
        """Expand per-layer values (L, ...) to per-cell values (n_cells, ...)."""
        return np.asarray(per_layer)[self.layer_of_cell]


def _graded(r0: float, t: float, h: float) -> np.ndarray:
    """Edges (excluding r0) over [r0, r0 + t]: geometric near r0, then uniform with width <= h."""
    out = []
    r = r0
    end = r0 + t
    while True:
        dr = max(SOURCE_GRADING * r, FIRST_CELL_FRACTION * h)
        if dr >= h or r + dr >= end - 0.5 * h:
            break
        r += dr
        out.append(r)
    n = max(1, math.ceil((end - r) / h - 1e-9))
    out.extend(np.linspace(r, end, n + 1)[1:])
    return np.array(out)


def build_mesh(r0: float, thicknesses, sigma_max, tau_max: float = 1.0, cells=None) -> Mesh:
    """r0: cavity radius (cm); thicknesses, sigma_max (1/cm) and optional cells (int or None) per layer."""
    L = len(thicknesses)
    cells = [None] * L if cells is None else list(cells)
    edges = [np.array([float(r0)])]
    counts = []
    r = float(r0)
    for k, (t, s, c) in enumerate(zip(thicknesses, sigma_max, cells)):
        if c is not None:
            layer_edges = np.linspace(r, r + t, int(c) + 1)[1:]
        else:
            n = max(MIN_CELLS, math.ceil(t * s / tau_max))
            layer_edges = _graded(r, t, t / n) if k == 0 else np.linspace(r, r + t, n + 1)[1:]
        edges.append(layer_edges)
        counts.append(len(layer_edges))
        r += t
    edges = np.concatenate(edges)
    return Mesh(
        edges=edges,
        layer_of_cell=np.repeat(np.arange(L), counts),
        layer_faces=np.concatenate([[0], np.cumsum(counts)]),
    )


def build_problem_mesh(problem) -> Mesh:
    """Mesh for a loaded `Problem` (load.py), using the cross sections selected by the settings."""
    sim = problem.simulation
    tc = sim.settings.transport_correction
    return build_mesh(
        sim.source.radius_cm,
        [la.thickness_cm for la in sim.geometry],
        [float(problem.materials[la.name].total(tc).max()) for la in sim.geometry],
        sim.settings.max_cell_optical_thickness,
        [la.cells for la in sim.geometry],
    )
