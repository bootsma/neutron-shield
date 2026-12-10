"""Secondary-neutron kernels at one incident energy (design §7.4).

A kernel maps an incident energy E to ``Kernel(p0, mu1, ebar)``:
p0[g'] is the probability that the emitted neutron lands in outgoing group g'
(normalized to 1; below the lowest edge lumped into group 0), mu1 its mean lab
cosine and ebar its mean lab energy. Multiplicity is applied by the caller.

Centre-of-mass emission with CM energy E'c and CM cosine mu (target AWR A):

    E_lab  = E'c + (E + 2 mu (A+1) sqrt(E E'c)) / (A+1)^2      (linear in mu)
    mu_lab = mu sqrt(E'c / E_lab) + sqrt(E / E_lab) / (A+1)

Because E_lab is linear in mu, the group masses for a fixed E'c are exact
differences of the angular CDF. Continuous CM spectra are integrated with
Gauss-Legendre nodes in E'c split at the group edges. Lab-frame tabulated
spectra are binned with their exact CDF.

Incident-energy interpolation follows OpenMC's sampling so that the result
matches Monte Carlo: angular tables are mixed linearly; tabular energy laws
(4, 44, 61) use unit-base ("scaled") interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import openmc.data as d

from xsgen.transfer.tables import (
    ISOTROPIC,
    Angular,
    EvaporationEnergy,
    KalbachMu,
    MixtureMu,
    NBodyEnergy,
    StackedTabularMu,
    TabularEnergy,
    as_tabular,
    TransferError,
    angular_from_univariate,
    check_single_region,
    gauss_legendre,
    incident_index,
    segment_quadrature,
)


@dataclass
class Kernel:
    p0: np.ndarray
    mu1: float
    ebar: float

    def scaled(self, w: float) -> Kernel:
        return Kernel(self.p0 * w, self.mu1 * w, self.ebar * w)

    def __add__(self, other: Kernel) -> Kernel:
        return Kernel(self.p0 + other.p0, self.mu1 + other.mu1, self.ebar + other.ebar)


def delta_kernel(e_out: float, mu1: float, edges: np.ndarray) -> Kernel:
    """All neutrons at one lab energy."""
    p0 = np.zeros(len(edges) - 1)
    p0[int(np.clip(np.searchsorted(edges, e_out, side="right") - 1, 0, len(p0) - 1))] = 1.0
    return Kernel(p0, mu1, e_out)


# =========================================================================== CM -> lab binning


def _mu_quadrature(ang: Angular) -> tuple[np.ndarray, np.ndarray]:
    bp = np.unique(np.clip(ang.breakpoints(), -1.0, 1.0))
    if bp.size <= 2:
        return gauss_legendre(32)
    bounds = np.unique(np.concatenate([[-1.0], bp, [1.0]]))
    return segment_quadrature(bounds, 4 if bounds.size <= 17 else 2)


def cm_bin(E: float, A: float, ecm: np.ndarray, w: np.ndarray, ang: Angular, edges: np.ndarray) -> Kernel:
    """Weighted sum over CM emission nodes (energies ``ecm``, weights ``w``) sharing one angular law.

    ``ang`` may carry per-node parameters (KalbachMu, StackedTabularMu), broadcast as (n, 1).
    The angular CDF is evaluated only at the group edges inside each node's lab-energy band.
    """
    ecm = np.maximum(np.atleast_1d(np.asarray(ecm, dtype=float)), 0.0)
    w = np.atleast_1d(np.asarray(w, dtype=float))
    ap1 = A + 1.0
    G = len(edges) - 1
    k = np.sqrt(E * ecm)
    centre = ecm + E / ap1**2
    half = 2 * k / ap1
    i0 = np.searchsorted(edges, centre - half, side="right")  # first edge above the band's bottom
    i1 = np.searchsorted(edges, centre + half, side="left")   # edges below the band's top
    count = np.maximum(i1 - i0, 0)
    m = int(count.max()) if count.size else 0
    col = np.arange(m)[None, :]
    inside = col < count[:, None]
    ei = np.minimum(i0[:, None] + col, len(edges) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu_e = ((edges[ei] - ecm[:, None]) * ap1**2 - E) / (2 * ap1 * k[:, None])
    mu_e = np.where(inside, np.clip(np.nan_to_num(mu_e, nan=-1.0, posinf=1.0, neginf=-1.0), -1.0, 1.0), 1.0)
    c = np.broadcast_to(ang.cdf(mu_e), mu_e.shape) if m else np.zeros((ecm.size, 0))
    c = np.where(inside, c, 1.0)
    c = np.concatenate([np.zeros((ecm.size, 1)), c, np.ones((ecm.size, 1))], axis=1)
    groups = np.clip(i0[:, None] - 1 + np.arange(m + 1)[None, :], 0, G - 1)
    p0 = np.bincount(groups.ravel(), weights=(w[:, None] * np.diff(c, axis=1)).ravel(), minlength=G)

    mu, wm = _mu_quadrature(ang)
    pdf = np.broadcast_to(ang.pdf(mu[None, :]), (ecm.size, mu.size))
    elab = ecm[:, None] + (E + 2 * mu[None, :] * ap1 * k[:, None]) / ap1**2
    elab = np.maximum(elab, 1e-300)
    mul = mu[None, :] * np.sqrt(ecm[:, None] / elab) + np.sqrt(E / elab) / ap1
    weight = pdf * wm[None, :]
    mu1 = w @ ((weight * mul).sum(axis=1) / weight.sum(axis=1))
    mean_cm = np.broadcast_to(np.asarray(ang.mean(), dtype=float), ecm.shape)
    ebar = w @ (ecm + E / ap1**2 + 2 * k * mean_cm / ap1)
    return Kernel(p0, float(mu1), float(ebar))


def two_body(E: float, A: float, ecm: float, ang: Angular, edges: np.ndarray) -> Kernel:
    return cm_bin(E, A, np.array([ecm]), np.array([1.0]), ang, edges)


# =========================================================================== angle tables vs E


class AngleTable:
    """openmc AngleDistribution, converted once; mixed linearly in E like OpenMC."""

    def __init__(self, angle: d.AngleDistribution | None):
        if angle is None or len(angle.energy) == 0:
            self.energy, self.mu = np.array([]), []
        else:
            self.energy = np.asarray(angle.energy, dtype=float)
            self.mu = [angular_from_univariate(m) for m in angle.mu]

    def at(self, E: float) -> Angular:
        if not self.mu:
            return ISOTROPIC
        i, r = incident_index(self.energy, E)
        if len(self.mu) == 1 or r == 0.0:
            return self.mu[i]
        if r == 1.0:
            return self.mu[i + 1]
        return MixtureMu([(1 - r, self.mu[i]), (r, self.mu[i + 1])])


def _tabular_mix(energy, tables, histogram: bool, E: float) -> list[tuple[float, int, TabularEnergy]]:
    """(weight, table index, outgoing table at E) with OpenMC's scaled interpolation."""
    i, r = incident_index(energy, E)

    def make(l, scale=None):
        t = tables[l]
        return TabularEnergy(t.x, t.p, t.interpolation == "histogram", scale)

    for t in tables:
        if type(t).__name__ != "Tabular":
            raise TransferError(f"outgoing energy table {type(t).__name__} (discrete lines?) not supported")
        if t.interpolation not in ("histogram", "linear-linear"):
            raise TransferError(f"outgoing energy interpolation '{t.interpolation}' not supported")
    if histogram or len(tables) == 1:
        return [(1.0, i, make(i))]
    xa, xb = tables[i].x, tables[i + 1].x
    e1 = xa[0] + r * (xb[0] - xa[0])
    ek = xa[-1] + r * (xb[-1] - xa[-1])
    out = []
    if r < 1.0:
        out.append((1 - r, i, make(i, (e1, ek))))
    if r > 0.0:
        out.append((r, i + 1, make(i + 1, (e1, ek))))
    return out


# =========================================================================== per-law kernels


KernelFn = Callable[[float], Kernel]


class UncorrelatedKernel:
    """UncorrelatedAngleEnergy: elastic (no energy law), law 3, law 4, law 9."""

    def __init__(self, dist: d.UncorrelatedAngleEnergy, A: float, cm: bool, edges: np.ndarray, what: str):
        self.A, self.cm, self.edges, self.what = A, cm, edges, what
        self.angle = AngleTable(dist.angle)
        self.energy = dist.energy
        energies = [self.angle.energy]
        e = self.energy
        if e is None or isinstance(e, d.LevelInelastic):
            if not cm:
                raise TransferError(f"{what}: two-body kinematics in the lab frame not supported")
            self.law = "elastic" if e is None else "level"
        elif isinstance(e, d.Evaporation):
            self.law = "evaporation"
        elif isinstance(e, d.ContinuousTabular):
            self.law = "tabular"
            self.histogram = check_single_region(e.breakpoints, e.interpolation, what)
            energies.append(np.asarray(e.energy, dtype=float))
        else:
            raise TransferError(f"{what}: energy law {type(e).__name__} not supported")
        self.energies = np.unique(np.concatenate(energies)) if energies else np.array([])

    def __call__(self, E: float) -> Kernel:
        A, edges = self.A, self.edges
        ang = self.angle.at(E)
        if self.law == "elastic":
            return two_body(E, A, E * A * A / (A + 1) ** 2, ang, edges)
        if self.law == "level":
            return two_body(E, A, max(self.energy.mass_ratio * (E - self.energy.threshold), 0.0), ang, edges)
        if self.law == "evaporation":
            emax = E - self.energy.u
            if emax <= 0:
                return two_body(E, A, 0.0, ang, edges) if self.cm else delta_kernel(0.0, 0.0, edges)
            dists = [(1.0, EvaporationEnergy(float(self.energy.theta(E)), emax))]
        else:
            dists = [(w, t) for w, _, t in _tabular_mix(self.energy.energy, self.energy.energy_out, self.histogram, E)]
        if self.cm:
            total = None
            for w, dist in dists:
                e, wn = dist.nodes(edges)
                k = cm_bin(E, A, e, wn * w, ang, edges)
                total = k if total is None else total + k
            return total
        p0 = sum(w * dist.group_masses(edges) for w, dist in dists)
        return Kernel(p0, float(ang.mean()), float(sum(w * dist.mean() for w, dist in dists)))


class KalbachKernel:
    """Law 44: tabular E' with Kalbach-Mann angular systematics."""

    def __init__(self, dist: d.KalbachMann, A: float, cm: bool, edges: np.ndarray, what: str):
        self.dist, self.A, self.cm, self.edges = dist, A, cm, edges
        self.histogram = check_single_region(dist.breakpoints, dist.interpolation, what)
        self.energies = np.asarray(dist.energy, dtype=float)
        self.r = [np.asarray(f.y, dtype=float) for f in dist.precompound]
        self.a = [np.asarray(f.y, dtype=float) for f in dist.slope]

    def _params(self, l: int, table: TabularEnergy, e: np.ndarray):
        k, t = table.locate(e)
        r, a = self.r[l], self.a[l]
        if table.histogram:
            return r[k], a[k]
        k1 = np.minimum(k + 1, r.size - 1)
        return r[k] + t * (r[k1] - r[k]), a[k] + t * (a[k1] - a[k])

    def __call__(self, E: float) -> Kernel:
        total = None
        for w, l, table in _tabular_mix(self.energies, self.dist.energy_out, self.histogram, E):
            e, wn = table.nodes(self.edges)
            r, a = self._params(l, table, e)
            ang = KalbachMu(r, a)
            if self.cm:
                k = cm_bin(E, self.A, e, wn * w, ang, self.edges)
            else:
                k = Kernel(w * table.group_masses(self.edges), float(w * wn @ ang.mean()), w * table.mean())
            total = k if total is None else total + k
        return total


class CorrelatedKernel:
    """Law 61: tabular E' with an angular table per outgoing energy."""

    def __init__(self, dist: d.CorrelatedAngleEnergy, A: float, cm: bool, edges: np.ndarray, what: str):
        self.dist, self.A, self.cm, self.edges = dist, A, cm, edges
        self.histogram = check_single_region(dist.breakpoints, dist.interpolation, what)
        self.energies = np.asarray(dist.energy, dtype=float)
        self._angles: dict[int, list[Angular]] = {}
        self._stacked: dict[int, dict] = {}
        self._means: dict[int, np.ndarray] = {}

    def _angs(self, l: int) -> list[Angular]:
        if l not in self._angles:
            self._angles[l] = [angular_from_univariate(m) for m in self.dist.mu[l]]
        return self._angles[l]

    def _stack(self, l: int, j: np.ndarray) -> StackedTabularMu:
        if l not in self._stacked:
            self._stacked[l] = StackedTabularMu.base([as_tabular(a) for a in self._angs(l)])
        return StackedTabularMu([], j, self._stacked[l])

    def __call__(self, E: float) -> Kernel:
        total = None
        for w, l, table in _tabular_mix(self.energies, self.dist.energy_out, self.histogram, E):
            angs = self._angs(l)
            e, wn = table.nodes(self.edges)
            k, _ = table.locate(e)
            if table.histogram:
                j = k
            else:  # OpenMC uses the angular table of the closer tabulated E' (in CDF)
                c = table.cdf(e)
                j = np.where(c - table.c[k] < table.c[k + 1] - c, k, k + 1)
            if self.cm:
                kk = cm_bin(E, self.A, e, wn * w, self._stack(l, j), self.edges)
                total = kk if total is None else total + kk
            else:
                if l not in self._means:
                    self._means[l] = np.array([float(a.mean()) for a in angs])
                means = self._means[l][j]
                kk = Kernel(w * table.group_masses(self.edges), float(w * wn @ means), w * table.mean())
                total = kk if total is None else total + kk
        return total


class NBodyKernel:
    """Law 66: N-body phase space, isotropic in CM."""

    def __init__(self, dist: d.NBodyPhaseSpace, A: float, cm: bool, edges: np.ndarray, what: str):
        if not cm:
            raise TransferError(f"{what}: N-body phase space in the lab frame not supported")
        self.dist, self.A, self.edges = dist, A, edges
        self.energies = np.array([])

    def __call__(self, E: float) -> Kernel:
        dist, A = self.dist, self.A
        ap = dist.total_mass
        emax = (ap - 1) / ap * (A / (A + 1) * E + dist.q_value)
        if emax <= 0:
            return two_body(E, A, 0.0, ISOTROPIC, self.edges)
        table = NBodyEnergy(int(dist.n_particles), emax)
        e, wn = table.nodes(self.edges)
        return cm_bin(E, A, e, wn, ISOTROPIC, self.edges)


def make_kernel(dist, A: float, cm: bool, edges: np.ndarray, what: str):
    if isinstance(dist, d.UncorrelatedAngleEnergy):
        return UncorrelatedKernel(dist, A, cm, edges, what)
    if isinstance(dist, d.KalbachMann):
        return KalbachKernel(dist, A, cm, edges, what)
    if isinstance(dist, d.CorrelatedAngleEnergy):
        return CorrelatedKernel(dist, A, cm, edges, what)
    if isinstance(dist, d.NBodyPhaseSpace):
        return NBodyKernel(dist, A, cm, edges, what)
    raise TransferError(f"{what}: distribution {type(dist).__name__} not supported")


class ProductKernel:
    """All distributions of one neutron product, weighted by their applicability."""

    def __init__(self, product, A: float, cm: bool, edges: np.ndarray, what: str):
        self.parts = [make_kernel(dist, A, cm, edges, what) for dist in product.distribution]
        self.applicability = list(product.applicability) if len(self.parts) > 1 else [None]
        self.energies = np.unique(np.concatenate([p.energies for p in self.parts]))

    def __call__(self, E: float) -> Kernel:
        if len(self.parts) == 1:
            return self.parts[0](E)
        total = None
        for part, app in zip(self.parts, self.applicability):
            w = float(app(E))
            if w > 0:
                k = part(E).scaled(w)
                total = k if total is None else total + k
        norm = total.p0.sum()
        return total.scaled(1 / norm)
