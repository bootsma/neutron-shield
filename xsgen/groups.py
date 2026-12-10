"""Group structures, weighting spectra and exact group collapse (design §7.1, §7.3).

Collapse is exact for cross sections that are linear between grid points
(lin-lin pointwise data on the union of the nuclides' native grids):

    Sigma_g = int_g Sigma(E) w(E) dE / int_g w(E) dE

Each weighting supplies closed-form integrals of (linear sigma) x w over one
grid interval, so no fixed quadrature grid is involved.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class GroupError(ValueError):
    """Invalid group structure or weighting input."""


# --------------------------------------------------------------------------- group edges


def log_uniform_edges(emin: float, emax: float, n_groups: int) -> np.ndarray:
    if n_groups < 1 or not 0 < emin < emax:
        raise GroupError(f"need n_groups >= 1 and 0 < emin < emax, got {n_groups}, {emin}, {emax}")
    edges = np.geomspace(emin, emax, n_groups + 1)
    edges[0], edges[-1] = emin, emax
    return edges


def validate_edges(edges: np.ndarray) -> np.ndarray:
    edges = np.asarray(edges, dtype=float).ravel()
    if edges.size < 2:
        raise GroupError("need at least two group edges")
    if not (edges > 0).all():
        raise GroupError("group edges must be > 0 eV")
    if not (np.diff(edges) > 0).all():
        raise GroupError("group edges must be strictly ascending")
    return edges


def read_group_edges(path: str | Path) -> np.ndarray:
    """Whitespace/newline-separated edges in eV, ascending; '#' comments allowed."""
    tokens = [t for line in Path(path).read_text().splitlines() for t in line.split("#", 1)[0].split()]
    try:
        edges = np.array([float(t) for t in tokens])
    except ValueError as e:
        raise GroupError(f"{path}: {e}") from None
    return validate_edges(edges)


def force_boundaries(edges: np.ndarray, boundaries: list[float]) -> np.ndarray:
    """Make every library boundary a group edge (§7.3).

    The nearest interior edge (in log energy) is moved onto the boundary; if the
    nearest edge is an end point, or moving would break ordering, an edge is inserted.
    """
    edges = validate_edges(edges).copy()
    for b in boundaries:
        if not edges[0] < b < edges[-1] or np.any(np.isclose(edges, b, rtol=1e-12, atol=0)):
            continue
        i = int(np.argmin(np.abs(np.log(edges / b))))
        movable = 0 < i < len(edges) - 1 and edges[i - 1] < b < edges[i + 1]
        if movable:
            log.info("group edge %.6g eV moved to library boundary %.6g eV", edges[i], b)
            edges[i] = b
        else:
            log.info("group edge inserted at library boundary %.6g eV", b)
            edges = np.sort(np.append(edges, b))
    return edges


def refine_grid(edges: np.ndarray, points_per_group: int) -> np.ndarray:
    """Log-spaced points in every group, added to the native grid.

    The native grids make the collapse exact for lin-lin data; these points bound
    the error for the few non-linear pieces (e.g. coherent-elastic Bragg tails).
    """
    if points_per_group < 1:
        return np.asarray(edges, dtype=float)
    pts = [np.geomspace(lo, hi, points_per_group + 1) for lo, hi in zip(edges[:-1], edges[1:])]
    return np.unique(np.concatenate(pts))


# --------------------------------------------------------------------------- weighting


def _x_minus_log1p(x: np.ndarray) -> np.ndarray:
    """x - ln(1+x), accurate for small x."""
    small = x < 1e-3
    out = np.empty_like(x)
    xs = x[small]
    out[small] = xs**2 / 2 - xs**3 / 3 + xs**4 / 4 - xs**5 / 5
    out[~small] = x[~small] - np.log1p(x[~small])
    return out


class Weighting(ABC):
    name: str = ""

    def breakpoints(self, emin: float, emax: float) -> np.ndarray:
        """Points the integration grid must contain (where w is not smooth)."""
        return np.array([])

    @abstractmethod
    def interval_integrals(self, energy: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For sigma linear on each interval [E_k, E_k+1]:

        returns (int sigma*w dE, int w dE) per interval; sigma may have leading dims (..., n).
        """

    def metadata(self) -> dict:
        return {"weighting": self.name}

    def cache_key(self) -> str:
        """Identifies the weighting function itself (used to reuse per-nuclide results)."""
        return self.name


class InverseEWeighting(Weighting):
    """w(E) = 1/E (default, A1)."""

    name = "1/E"

    def interval_integrals(self, energy, sigma):
        e1, e2 = energy[:-1], energy[1:]
        x = (e2 - e1) / e1
        log_r = np.log1p(x)
        s1, s2 = sigma[..., :-1], sigma[..., 1:]
        num = s1 * log_r + (s2 - s1) * _x_minus_log1p(x) / x
        return num, log_r


class FlatWeighting(Weighting):
    """w(E) = 1 (testing)."""

    name = "flat"

    def interval_integrals(self, energy, sigma):
        de = np.diff(energy)
        return 0.5 * (sigma[..., :-1] + sigma[..., 1:]) * de, de


class TabulatedWeighting(Weighting):
    """User-supplied phi(E), lin-lin between points (e.g. solver flux for recollapse)."""

    name = "file"

    def __init__(self, energy: np.ndarray, phi: np.ndarray, source: str = ""):
        energy = np.asarray(energy, dtype=float)
        phi = np.asarray(phi, dtype=float)
        if energy.ndim != 1 or energy.shape != phi.shape or energy.size < 2:
            raise GroupError("weighting table needs two equal-length columns with >= 2 rows")
        if not (np.diff(energy) > 0).all() or not (energy > 0).all():
            raise GroupError("weighting energies must be > 0 and strictly ascending")
        if not (phi >= 0).all():
            raise GroupError("weighting phi must be >= 0")
        self.energy, self.phi, self.source = energy, phi, source

    @classmethod
    def from_file(cls, path: str | Path) -> TabulatedWeighting:
        try:
            data = np.loadtxt(path, comments="#", ndmin=2)
        except ValueError as e:
            raise GroupError(f"{path}: {e}") from None
        if data.shape[1] != 2:
            raise GroupError(f"{path}: expected two columns (E [eV], phi)")
        return cls(data[:, 0], data[:, 1], source=str(path))

    def breakpoints(self, emin, emax):
        if emin < self.energy[0] or emax > self.energy[-1]:
            raise GroupError(
                f"weighting table covers [{self.energy[0]:.4g}, {self.energy[-1]:.4g}] eV, "
                f"need [{emin:.4g}, {emax:.4g}] eV"
            )
        return self.energy[(self.energy > emin) & (self.energy < emax)]

    def interval_integrals(self, energy, sigma):
        w = np.interp(energy, self.energy, self.phi)
        de = np.diff(energy)
        w1, w2 = w[:-1], w[1:]
        s1, s2 = sigma[..., :-1], sigma[..., 1:]
        # Product of two linear functions is quadratic: Simpson is exact.
        num = de / 6 * (2 * s1 * w1 + s1 * w2 + s2 * w1 + 2 * s2 * w2)
        return num, 0.5 * (w1 + w2) * de

    def metadata(self):
        return {"weighting": self.name, "weighting_source": self.source}

    def cache_key(self):
        import hashlib

        return "file:" + hashlib.sha256(self.energy.tobytes() + self.phi.tobytes()).hexdigest()


def make_weighting(kind: str, path: str | Path | None = None) -> Weighting:
    if kind == "1/E":
        return InverseEWeighting()
    if kind == "flat":
        return FlatWeighting()
    if kind == "file":
        if path is None:
            raise GroupError("weighting 'file' needs a weighting file")
        return TabulatedWeighting.from_file(path)
    raise GroupError(f"unknown weighting '{kind}'; options: 1/E, flat, file")


# --------------------------------------------------------------------------- collapse


def collapse_sums(
    energy: np.ndarray, sigma: np.ndarray, edges: np.ndarray, weighting: Weighting
) -> tuple[np.ndarray, np.ndarray]:
    """Per-group (int sigma*w, int w) over the part of the groups covered by ``energy``.

    ``energy`` must be ascending and contain every group edge inside its span, so
    no interval straddles an edge. Sums from disjoint energy ranges can be added.
    """
    energy = np.asarray(energy, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if energy.size < 2 or not (np.diff(energy) > 0).all():
        raise GroupError("collapse grid must be strictly ascending with >= 2 points")
    inner = edges[(edges > energy[0]) & (edges < energy[-1])]
    if not np.isin(inner, energy).all():
        raise GroupError("collapse grid must contain every group edge inside its span")
    num, den = weighting.interval_integrals(energy, sigma)
    group = np.searchsorted(edges, energy[:-1], side="right") - 1
    valid = (group >= 0) & (group < len(edges) - 1)
    n_groups = len(edges) - 1
    den_g = np.bincount(group[valid], weights=den[valid], minlength=n_groups)
    flat_num = num.reshape(-1, num.shape[-1])
    num_g = np.stack([np.bincount(group[valid], weights=row[valid], minlength=n_groups) for row in flat_num])
    return num_g.reshape(sigma.shape[:-1] + (n_groups,)), den_g


def collapse(energy: np.ndarray, sigma: np.ndarray, edges: np.ndarray, weighting: Weighting) -> np.ndarray:
    """Group-averaged sigma; the grid must span all groups."""
    edges = validate_edges(edges)
    if energy[0] > edges[0] or energy[-1] < edges[-1]:
        raise GroupError("collapse grid does not span the group structure")
    num, den = collapse_sums(energy, sigma, edges, weighting)
    return num / den
