"""Angular and outgoing-energy distributions as exact CDFs (design §7.4).

Everything here works at one incident energy. Classes are deliberately small:
each offers a CDF (for exact group binning), a pdf (for quadrature of moments),
a mean, and its breakpoints (where the pdf is not smooth).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import betainc


class TransferError(RuntimeError):
    """A distribution cannot be processed (unsupported law, bad data)."""


@lru_cache(maxsize=None)
def gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights on [-1, 1]."""
    return np.polynomial.legendre.leggauss(n)


def segment_quadrature(bounds: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n-point Gauss-Legendre nodes and weights on each [bounds[k], bounds[k+1]]."""
    bounds = np.asarray(bounds, dtype=float)
    a, b = bounds[:-1], bounds[1:]
    keep = b > a
    a, b = a[keep], b[keep]
    x, w = gauss_legendre(n)
    half = 0.5 * (b - a)
    nodes = (0.5 * (a + b))[:, None] + half[:, None] * x[None, :]
    weights = half[:, None] * w[None, :]
    return nodes.ravel(), weights.ravel()


# =========================================================================== angular (mu in [-1, 1])


class Angular:
    """Distribution of a cosine. ``cdf``/``pdf`` broadcast over any array shape."""

    def cdf(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def pdf(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def mean(self) -> np.ndarray | float:
        raise NotImplementedError

    def breakpoints(self) -> np.ndarray:
        return np.array([-1.0, 1.0])


class Isotropic(Angular):
    def cdf(self, mu):
        return 0.5 * (np.clip(mu, -1.0, 1.0) + 1.0)

    def pdf(self, mu):
        return np.full(np.shape(mu), 0.5)

    def mean(self):
        return 0.0


ISOTROPIC = Isotropic()


class TabularMu(Angular):
    """Histogram or lin-lin tabulated pdf on [x0, xN] (normalized here)."""

    def __init__(self, x: np.ndarray, p: np.ndarray, histogram: bool):
        x = np.asarray(x, dtype=float)
        p = np.asarray(p, dtype=float)
        if x.size < 2 or x.shape != p.shape or np.any(np.diff(x) < 0):
            raise TransferError("tabular angular distribution needs >= 2 ascending points")
        self.x, self.histogram = x, histogram
        dx = np.diff(x)
        seg = p[:-1] * dx if histogram else 0.5 * (p[:-1] + p[1:]) * dx
        total = seg.sum()
        if not total > 0:
            raise TransferError("angular distribution integrates to zero")
        self.p = p / total
        self.c = np.concatenate([[0.0], np.cumsum(seg / total)])
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(dx > 0, np.diff(self.p) / dx, 0.0)
        self.slope = np.zeros_like(slope) if histogram else slope

    def _locate(self, mu):
        mu = np.asarray(mu, dtype=float)
        k = np.clip(np.searchsorted(self.x, mu, side="right") - 1, 0, self.x.size - 2)
        return mu, k, mu - self.x[k]

    def cdf(self, mu):
        mu, k, d = self._locate(mu)
        out = self.c[k] + self.p[k] * d + 0.5 * self.slope[k] * d * d
        return np.where(mu <= self.x[0], 0.0, np.where(mu >= self.x[-1], 1.0, out))

    def pdf(self, mu):
        mu, k, d = self._locate(mu)
        out = self.p[k] + self.slope[k] * d
        return np.where((mu < self.x[0]) | (mu > self.x[-1]), 0.0, out)

    def mean(self):
        nodes, weights = segment_quadrature(self.x, 3)  # exact for (linear pdf) x mu
        return float(np.sum(weights * nodes * self.pdf(nodes)))

    def breakpoints(self):
        return self.x


class DiscreteMu(Angular):
    """Discrete cosines (thermal tables); only the mean is used."""

    def __init__(self, x: np.ndarray, p: np.ndarray):
        p = np.asarray(p, dtype=float)
        self.x, self.p = np.asarray(x, dtype=float), p / p.sum()

    def mean(self):
        return float(np.dot(self.x, self.p))


class MixtureMu(Angular):
    def __init__(self, parts: list[tuple[float, Angular]]):
        parts = [(w, a) for w, a in parts if w > 0]
        total = sum(w for w, _ in parts)
        self.parts = [(w / total, a) for w, a in parts]

    def cdf(self, mu):
        return sum(w * a.cdf(mu) for w, a in self.parts)

    def pdf(self, mu):
        return sum(w * a.pdf(mu) for w, a in self.parts)

    def mean(self):
        return sum(w * a.mean() for w, a in self.parts)

    def breakpoints(self):
        return np.unique(np.concatenate([a.breakpoints() for _, a in self.parts]))


class KalbachMu(Angular):
    """Kalbach-Mann systematics, one (r, a) per node: arrays broadcast as (n, 1)."""

    def __init__(self, r: np.ndarray, a: np.ndarray):
        self.r = np.asarray(r, dtype=float)[:, None]
        self.a = np.maximum(np.asarray(a, dtype=float), 1e-8)[:, None]

    def cdf(self, mu):
        mu = np.clip(mu, -1.0, 1.0)
        a, r = self.a, self.r
        return (np.sinh(a * mu) + np.sinh(a) + r * (np.cosh(a * mu) - np.cosh(a))) / (2 * np.sinh(a))

    def pdf(self, mu):
        a, r = self.a, self.r
        return a / (2 * np.sinh(a)) * (np.cosh(a * mu) + r * np.sinh(a * mu))

    def mean(self):
        a = self.a[:, 0]
        r = self.r[:, 0]
        return r * np.where(a > 1e-4, 1 / np.tanh(a) - 1 / a, a / 3)


class StackedTabularMu(Angular):
    """Many tabular angular distributions, one per node (``idx`` selects), evaluated vectorized.

    Arrays broadcast as (n, m) like KalbachMu, so one cm_bin call handles all nodes of a law-61 table.
    """

    def __init__(self, dists: list[TabularMu], idx: np.ndarray, _base: dict | None = None):
        b = _base if _base is not None else self.base(dists)
        idx = np.asarray(idx)
        self.X, self.P, self.C, self.S = b["X"][idx], b["P"][idx], b["C"][idx], b["S"][idx]
        self.kmax, self.lo, self.hi = b["kmax"][idx], b["lo"][idx], b["hi"][idx]
        self._mean = b["mean"][idx]
        used = np.unique(idx)
        bp = np.unique(np.concatenate([b["x"][u] for u in used]))
        self._bp = bp if bp.size <= 33 else np.linspace(-1, 1, 33)
        # One global ascending array: row r shifted by 4r (cosines span 2), for a single searchsorted.
        n, K = self.X.shape
        self._shift = 4.0 * np.arange(n)[:, None]
        self._flat = (self.X + self._shift).ravel()
        self._K = K

    @staticmethod
    def base(dists: list[TabularMu]) -> dict:
        """Padded arrays for a set of distributions; build once, select rows per call."""
        K = max(d.x.size for d in dists)
        J = len(dists)
        X = np.empty((J, K))
        P, C, S = np.zeros((J, K)), np.ones((J, K)), np.zeros((J, K))
        for j, d in enumerate(dists):
            n = d.x.size
            X[j, :n], P[j, :n], C[j, :n], S[j, : n - 1] = d.x, d.p, d.c, d.slope
            X[j, n:] = d.x[-1]  # padded points repeat the end (zero-length segments)
        return {"X": X, "P": P, "C": C, "S": S, "x": [d.x for d in dists],
                "kmax": np.array([d.x.size - 2 for d in dists])[:, None],
                "lo": X[:, :1].copy(), "hi": np.array([d.x[-1] for d in dists])[:, None],
                "mean": np.array([d.mean() for d in dists])}

    def _locate(self, mu):
        n = self.X.shape[0]
        mu = np.broadcast_to(np.asarray(mu, dtype=float), (n, np.shape(mu)[-1]))
        pos = np.searchsorted(self._flat, np.clip(mu, -1.0, 1.0) + self._shift, side="right")
        rows = np.arange(n)[:, None]
        k = np.clip(pos - rows * self._K - 1, 0, self.kmax)
        return mu, k, rows, mu - self.X[rows, k]

    def cdf(self, mu):
        mu, k, r, d = self._locate(mu)
        out = self.C[r, k] + self.P[r, k] * d + 0.5 * self.S[r, k] * d * d
        return np.where(mu <= self.lo, 0.0, np.where(mu >= self.hi, 1.0, out))

    def pdf(self, mu):
        mu, k, r, d = self._locate(mu)
        out = self.P[r, k] + self.S[r, k] * d
        return np.where((mu < self.lo) | (mu > self.hi), 0.0, out)

    def mean(self):
        return self._mean

    def breakpoints(self):
        return self._bp


def as_tabular(ang: Angular) -> TabularMu:
    if isinstance(ang, TabularMu):
        return ang
    if isinstance(ang, Isotropic):
        return TabularMu(np.array([-1.0, 1.0]), np.array([0.5, 0.5]), histogram=True)
    raise TransferError(f"angular distribution {type(ang).__name__} cannot be stacked")


def angular_from_univariate(dist) -> Angular:
    """openmc.stats univariate -> Angular."""
    from openmc.stats import Discrete, Tabular, Uniform

    if isinstance(dist, Tabular):
        if dist.interpolation not in ("histogram", "linear-linear"):
            raise TransferError(f"angular interpolation '{dist.interpolation}' not supported")
        return TabularMu(dist.x, dist.p, dist.interpolation == "histogram")
    if isinstance(dist, Uniform) and np.isclose(dist.a, -1) and np.isclose(dist.b, 1):
        return ISOTROPIC
    if isinstance(dist, Discrete):
        return DiscreteMu(dist.x, dist.p)
    raise TransferError(f"angular distribution {type(dist).__name__} not supported")


# =========================================================================== outgoing energy


class EnergyDist:
    """Outgoing-energy distribution on [lo, hi] at one incident energy."""

    lo: float
    hi: float

    def cdf(self, e: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def pdf(self, e: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def mean(self) -> float:
        raise NotImplementedError

    def breakpoints(self) -> np.ndarray:
        return np.array([self.lo, self.hi])

    def group_masses(self, edges: np.ndarray) -> np.ndarray:
        """Probability per group; below edges[0] lumped into group 0, above edges[-1] into the top group."""
        c = self.cdf(edges)
        c[0], c[-1] = 0.0, 1.0
        return np.diff(c)

    def nodes(self, splits: np.ndarray, n: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Quadrature nodes and probability weights (sum 1) over the support, split at ``splits``."""
        b = np.unique(np.concatenate([self.breakpoints(), splits[(splits > self.lo) & (splits < self.hi)]]))
        e, w = segment_quadrature(b, n)
        w = w * self.pdf(e)
        total = w.sum()
        if not total > 0:
            raise TransferError("energy distribution integrates to zero")
        return e, w / total


class TabularEnergy(EnergyDist):
    """Histogram or lin-lin tabulated pdf, optionally linearly mapped onto [E1, EK]
    (ENDF unit-base / OpenMC 'scaled' interpolation between incident energies)."""

    def __init__(self, x: np.ndarray, p: np.ndarray, histogram: bool, scale_to: tuple[float, float] | None = None):
        x = np.asarray(x, dtype=float)
        p = np.asarray(p, dtype=float)
        if x.size < 2 or x.shape != p.shape or np.any(np.diff(x) < 0):
            raise TransferError("tabular energy distribution needs >= 2 ascending points")
        self.x0 = x  # original abscissa (law 61/44 parameters are tabulated on it)
        if scale_to is not None and x[-1] > x[0]:
            e1, ek = scale_to
            factor = (ek - e1) / (x[-1] - x[0])
            x = e1 + (x - x[0]) * factor
            p = p / factor
        self.x, self.histogram = x, histogram
        dx = np.diff(x)
        seg = p[:-1] * dx if histogram else 0.5 * (p[:-1] + p[1:]) * dx
        total = seg.sum()
        if not total > 0:
            raise TransferError("energy distribution integrates to zero")
        self.p = p / total
        self.c = np.concatenate([[0.0], np.cumsum(seg / total)])
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(dx > 0, np.diff(self.p) / dx, 0.0)
        self.slope = np.zeros_like(slope) if histogram else slope
        self.lo, self.hi = float(x[0]), float(x[-1])

    def locate(self, e):
        """(segment index, fraction of the segment) for energies inside the support."""
        e = np.asarray(e, dtype=float)
        k = np.clip(np.searchsorted(self.x, e, side="right") - 1, 0, self.x.size - 2)
        dx = self.x[k + 1] - self.x[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dx > 0, (e - self.x[k]) / dx, 0.0)
        return k, t

    def cdf(self, e):
        e = np.asarray(e, dtype=float)
        k = np.clip(np.searchsorted(self.x, e, side="right") - 1, 0, self.x.size - 2)
        d = e - self.x[k]
        out = self.c[k] + self.p[k] * d + 0.5 * self.slope[k] * d * d
        return np.where(e <= self.x[0], 0.0, np.where(e >= self.x[-1], 1.0, out))

    def pdf(self, e):
        e = np.asarray(e, dtype=float)
        k = np.clip(np.searchsorted(self.x, e, side="right") - 1, 0, self.x.size - 2)
        out = self.p[k] + self.slope[k] * (e - self.x[k])
        return np.where((e < self.x[0]) | (e > self.x[-1]), 0.0, out)

    def mean(self):
        nodes, weights = segment_quadrature(self.x, 3)
        return float(np.sum(weights * nodes * self.pdf(nodes)))

    def breakpoints(self):
        return self.x

    def segment_masses_in_groups(self, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mass of each (segment, group) overlap: returns (segment index, group index, mass) flattened."""
        pts = np.unique(np.concatenate([self.x, edges[(edges > self.lo) & (edges < self.hi)]]))
        c = self.cdf(pts)
        mass = np.diff(c)
        mid = 0.5 * (pts[:-1] + pts[1:])
        k, _ = self.locate(mid)
        return k, mid, mass


class EvaporationEnergy(EnergyDist):
    """p(E') ~ E' exp(-E'/theta) on [0, E - U] (ACE law 9)."""

    def __init__(self, theta: float, emax: float):
        if theta <= 0 or emax <= 0:
            raise TransferError("evaporation needs theta > 0 and E > U")
        self.theta, self.lo, self.hi = theta, 0.0, emax
        y = emax / theta
        self.norm = -np.expm1(-y) - y * np.exp(-y)

    def cdf(self, e):
        x = np.clip(np.asarray(e, dtype=float), 0.0, self.hi) / self.theta
        return (-np.expm1(-x) - x * np.exp(-x)) / self.norm

    def pdf(self, e):
        e = np.asarray(e, dtype=float)
        out = e * np.exp(-e / self.theta) / (self.theta**2 * self.norm)
        return np.where((e < 0) | (e > self.hi), 0.0, out)

    def mean(self):
        y = self.hi / self.theta
        # int_0^y x^2 e^-x dx = 2 - e^-y (y^2 + 2y + 2)
        return self.theta * (2 - np.exp(-y) * (y * y + 2 * y + 2)) / self.norm

    def breakpoints(self):
        pts = self.theta * np.array([0.0, 0.1, 0.3, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
        return np.unique(np.concatenate([pts[pts < self.hi], [self.hi]]))


class NBodyEnergy(EnergyDist):
    """N-body phase space (ACE law 66): p(E') ~ sqrt(E') (Emax - E')^(3n/2 - 4), i.e. Beta(3/2, 3n/2 - 3)."""

    def __init__(self, n_particles: int, emax: float):
        if n_particles not in (3, 4, 5):
            raise TransferError(f"N-body phase space with {n_particles} particles not supported")
        if emax <= 0:
            raise TransferError("N-body phase space below threshold")
        self.a, self.b = 1.5, 1.5 * n_particles - 3.0
        self.lo, self.hi = 0.0, emax

    def cdf(self, e):
        return betainc(self.a, self.b, np.clip(np.asarray(e, dtype=float) / self.hi, 0.0, 1.0))

    def pdf(self, e):
        from scipy.special import beta

        t = np.clip(np.asarray(e, dtype=float) / self.hi, 0.0, 1.0)
        return t ** (self.a - 1) * (1 - t) ** (self.b - 1) / (beta(self.a, self.b) * self.hi)

    def mean(self):
        return self.hi * self.a / (self.a + self.b)

    def breakpoints(self):
        return self.hi * np.array([0.0, 0.01, 0.04, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0])

    def nodes(self, splits, n=8):
        return super().nodes(splits, n)


# =========================================================================== incident-energy interpolation


def incident_index(energy: np.ndarray, e: float) -> tuple[int, float]:
    """OpenMC's (i, r) for a table of incident energies: clamp outside, linear fraction inside."""
    n = len(energy)
    if n == 1:
        return 0, 0.0
    if e < energy[0]:
        return 0, 0.0
    if e > energy[-1]:
        return n - 2, 1.0
    i = int(np.clip(np.searchsorted(energy, e, side="right") - 1, 0, n - 2))
    de = energy[i + 1] - energy[i]
    if de <= 0:  # duplicated energy (discontinuity) at the end of the table
        return i, 1.0
    return i, float((e - energy[i]) / de)


def check_single_region(breakpoints, interpolation, what: str) -> bool:
    """True for histogram, False for lin-lin incident interpolation; other schemes are errors.

    Several regions are accepted when they all use the same scheme (ENDF splits a table
    at a discontinuity, e.g. JENDL/HE Si28 MT16): the regions then interpolate exactly as
    one region, with the duplicated energy handled by ``incident_index``.
    """
    interp = list(interpolation)
    if not interp or len(set(interp)) != 1 or interp[0] not in (1, 2):
        raise TransferError(f"{what}: incident-energy interpolation {interp} (breakpoints {list(breakpoints)}) not supported")
    return interp[0] == 1
