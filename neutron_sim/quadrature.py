"""Gauss-Legendre S_N quadrature and the angular-differencing coefficients for 1D spheres.

Normalisation: weights sum to 2, so the scalar flux is phi = sum_n w_n psi_n and an isotropic
emission density Q (n/cm^3) enters the transport equation as Q/2.

Angular redistribution (Lewis & Miller): alpha_{1/2} = 0, alpha_{n+1/2} = alpha_{n-1/2} - w_n mu_n
(alpha_{N+1/2} = 0 because sum w mu = 0). Weighted diamond in angle (Morel & Montry 1984):
psi_n = tau_n psi_{n+1/2} + (1 - tau_n) psi_{n-1/2}, tau_n = (mu_n - mu_{n-1/2}) / w_n with angular
cell edges mu_{1/2} = -1, mu_{n+1/2} = mu_{n-1/2} + w_n. This removes the flux dip at the centre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Quadrature:
    mu: np.ndarray  # N, ascending (-1 < mu < 1), symmetric: mu[N-1-n] = -mu[n]
    w: np.ndarray  # N, sum 2
    alpha: np.ndarray  # N+1
    tau: np.ndarray  # N, in (0, 1)

    @property
    def order(self) -> int:
        return len(self.mu)


def gauss_legendre(order: int) -> Quadrature:
    if order < 2 or order % 2:
        raise ValueError(f"S_N order must be even and >= 2, got {order}")
    mu, w = np.polynomial.legendre.leggauss(order)
    # Exact symmetry (the sweep's mirror boundary pairs n with N-1-n)
    mu = 0.5 * (mu - mu[::-1])
    w = 0.5 * (w + w[::-1])
    alpha = np.concatenate([[0.0], -np.cumsum(w * mu)])
    alpha[-1] = 0.0
    alpha = np.maximum(alpha, 0.0)
    mu_edges = np.concatenate([[-1.0], -1.0 + np.cumsum(w)])
    tau = (mu - mu_edges[:-1]) / w
    return Quadrature(mu=mu, w=w, alpha=alpha, tau=tau)
