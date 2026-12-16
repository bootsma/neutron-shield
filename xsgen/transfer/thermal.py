"""Thermal kernels (design §7.4): free gas and S(alpha, beta) tables. Lab frame, upscatter allowed.

Free gas uses the analytic S(alpha, beta) of a Maxwellian target (isotropic CM),

    S(a, b) = exp(-(a + b)^2 / (4a)) / sqrt(4 pi a),
    a = (E + E' - 2 mu sqrt(E E')) / (A kT),   b = (E' - E) / kT,

with the double-differential cross section ~ sqrt(E'/E) S(a, b). Substituting
u = sqrt(a) removes the 1/sqrt(a) singularity: at fixed E' the mu-integral is
proportional to  int exp(-(u^2 + b)^2 / (4u^2)) du  over
[|sqrt(E) - sqrt(E')|, sqrt(E) + sqrt(E')] / sqrt(A kT). The kernel is
normalized numerically; the cross section itself comes from the library
(Doppler-broadened MT2), as in OpenMC's free-gas treatment.

Bound scattering uses OpenMC's processed thermal distributions and mirrors its
sampling: incoherent inelastic uses the nearer incident energy; elastic leaves
the energy unchanged.
"""

from __future__ import annotations

import numpy as np
import openmc.data as d

from xsgen.transfer.kernels import Kernel, delta_kernel
from xsgen.transfer.tables import TabularEnergy, TransferError, gauss_legendre

#: Free-gas kernel below this many kT (OpenMC's default), target at rest above.
FREE_GAS_CUTOFF_KT = 400.0


def free_gas_density(E: float, ep: np.ndarray, A: float, kT: float) -> tuple[np.ndarray, np.ndarray]:
    """Unnormalized P(E -> E') and its mu-weighted moment at outgoing energies ``ep`` (> 0)."""
    ep = np.asarray(ep, dtype=float)
    beta = (ep - E) / kT
    s = np.sqrt(E * ep)
    scale = np.sqrt(A * kT)
    umin = np.abs(np.sqrt(E) - np.sqrt(ep)) / scale
    umax = (np.sqrt(E) + np.sqrt(ep)) / scale
    up = np.sqrt(np.abs(beta))
    b = np.stack([umin, up - 8, up - 4, up - 2, up, up + 2, up + 4, up + 8, umax], axis=1)
    b = np.sort(np.clip(b, umin[:, None], umax[:, None]), axis=1)
    x, wg = gauss_legendre(16)
    half = 0.5 * (b[:, 1:] - b[:, :-1])
    u = (0.5 * (b[:, 1:] + b[:, :-1]))[..., None] + half[..., None] * x
    w = half[..., None] * wg
    u = np.maximum(u, 1e-100)
    f = np.exp(-((u * u + beta[:, None, None]) ** 2) / (4 * u * u)) * w
    mu = (E + ep[:, None, None] - A * kT * u * u) / (2 * s[:, None, None])
    return f.sum(axis=(1, 2)), (f * mu).sum(axis=(1, 2))


def free_gas_kernel(E: float, A: float, kT: float, edges: np.ndarray, n_points: int = 400) -> Kernel:
    vmax = 6.0 * np.sqrt(kT / A)  # target speed bound, in sqrt(eV) neutron-equivalent units
    lo = max(0.0, ((A - 1) * np.sqrt(E) - 2 * A * vmax) / (A + 1))
    hi = np.sqrt(E) + 2 * A * vmax / (A + 1)
    ep = np.linspace(lo, hi, n_points + 1) ** 2
    ep = np.unique(np.concatenate([ep, edges[(edges > ep[0]) & (edges < ep[-1])]]))
    ep = ep[ep > 0]
    i0, i1 = free_gas_density(E, ep, A, kT)
    de = np.diff(ep)
    mass = 0.5 * (i0[:-1] + i0[1:]) * de
    total = mass.sum()
    if not total > 0:
        raise TransferError(f"free-gas kernel vanished at E={E:g} eV")
    mid = 0.5 * (ep[:-1] + ep[1:])
    g = np.clip(np.searchsorted(edges, mid, side="right") - 1, 0, len(edges) - 2)
    p0 = np.bincount(g, weights=mass, minlength=len(edges) - 1) / total
    mu1 = float((0.5 * (i1[:-1] + i1[1:]) * de).sum() / total)
    return Kernel(p0, mu1, float(mid @ mass / total))


# --------------------------------------------------------------------------- S(alpha, beta) tables


def _energy_index(energy: np.ndarray, E: float) -> tuple[int, float]:
    """OpenMC's get_energy_index for thermal grids."""
    if E < energy[0]:
        return 0, 0.0
    i = int(min(np.searchsorted(energy, E, side="right") - 1, len(energy) - 1))
    f = (E - energy[i]) / (energy[i + 1] - energy[i]) if i + 1 < len(energy) else 0.0
    return i, float(f)


class IncoherentInelasticKernel:
    """Continuous incoherent inelastic (OpenMC's processed S(alpha,beta)).

    Mirrors IncoherentInelasticAE::sample in OpenMC: the table of the nearer incident
    energy E_l is used, and its outgoing energies are adjusted to the actual E:
    E' < E_l/2 is scaled by (2E/E_l - 1), E' >= E_l/2 is shifted by (E - E_l).
    """

    def __init__(self, dist: d.IncoherentInelasticAE, edges: np.ndarray):
        self.dist, self.edges = dist, edges
        self.energies = np.asarray(dist.energy, dtype=float)
        self._tables: dict[int, tuple] = {}

    def _table(self, l: int):
        if l not in self._tables:
            t = self.dist.energy_out[l]
            if t.interpolation != "linear-linear":
                raise TransferError(f"thermal outgoing interpolation '{t.interpolation}' not supported")
            x, p = np.asarray(t.x, dtype=float), np.asarray(t.p, dtype=float)
            mubar = np.array([float(np.dot(m.x, m.p) / np.sum(m.p)) for m in self.dist.mu[l]])
            table = TabularEnergy(x, p, histogram=False)
            # OpenMC interpolates the discrete cosines linearly in the CDF across each E' bin
            mu1 = float(np.diff(table.c) @ (0.5 * (mubar[:-1] + mubar[1:])))
            self._tables[l] = (x, table.p, mu1)
        return self._tables[l]

    def __call__(self, E: float) -> Kernel:
        i, f = _energy_index(self.energies, E)
        l = i + 1 if f > 0.5 else i
        x, p, mu1 = self._table(l)
        e_l = self.energies[l]
        half = 0.5 * e_l
        scale = 2.0 * E / e_l - 1.0
        if scale <= 0:
            raise TransferError(f"thermal inelastic: E={E:g} eV too far below table energy {e_l:g} eV")
        p_half = np.interp(half, x, p)
        below = x < half
        xb, pb = np.append(x[below], half), np.append(p[below], p_half)
        xa, pa = np.insert(x[~below], 0, half), np.insert(p[~below], 0, p_half)
        xs = np.concatenate([xb * scale, xa + (E - e_l)])
        xs[xb.size] = xs[xb.size - 1]  # the two pieces meet at E - E_l/2 (avoid rounding reversal)
        xs = np.maximum.accumulate(xs)
        ps = np.concatenate([pb / scale, pa])
        table = TabularEnergy(xs, ps, histogram=False)
        return Kernel(table.group_masses(self.edges), mu1, table.mean())


class IncoherentElasticKernel:
    """E' = E; p(mu) ~ exp(c mu), c = 2 E W (W: Debye-Waller integral)."""

    def __init__(self, dist: d.IncoherentElasticAE, edges: np.ndarray):
        self.w, self.edges = float(dist.debye_waller), edges
        self.energies = np.array([])

    def __call__(self, E: float) -> Kernel:
        c = 2 * E * self.w
        mu1 = 1 / np.tanh(c) - 1 / c if c > 1e-4 else c / 3
        return delta_kernel(E, float(mu1), self.edges)


class CoherentElasticKernel:
    """E' = E; Bragg edge i scatters with mu = 1 - 2 E_i / E, probability ~ its structure factor."""

    def __init__(self, dist: d.CoherentElasticAE, edges: np.ndarray):
        xs = dist.coherent_xs
        self.bragg = np.asarray(xs.bragg_edges, dtype=float)
        self.factors = np.asarray(xs.factors, dtype=float)  # cumulative
        self.edges = edges
        self.energies = np.array([])

    def __call__(self, E: float) -> Kernel:
        n = int(np.searchsorted(self.bragg, E, side="right"))
        if n == 0:
            return delta_kernel(E, 0.0, self.edges)
        p = np.diff(np.concatenate([[0.0], self.factors[:n]]))
        mu = 1 - 2 * self.bragg[:n] / E
        return delta_kernel(E, float(p @ mu / p.sum()), self.edges)


def thermal_elastic_kernel(dist, edges):
    if isinstance(dist, d.IncoherentElasticAE):
        return IncoherentElasticKernel(dist, edges)
    if isinstance(dist, d.CoherentElasticAE):
        return CoherentElasticKernel(dist, edges)
    raise TransferError(f"thermal elastic distribution {type(dist).__name__} not supported")


def thermal_inelastic_kernel(dist, edges):
    if isinstance(dist, d.IncoherentInelasticAE):
        return IncoherentInelasticKernel(dist, edges)
    raise TransferError(f"thermal inelastic distribution {type(dist).__name__} not supported")
