"""One transport sweep in a 1D sphere (numba): diamond difference in space, weighted diamond in angle.

Equation per direction n and cell i (conservative form, Lewis & Miller), A = 4 pi r^2:

    mu_n (A+ psi+ - A- psi-) + (A+ - A-)/w_n (alpha_{n+1/2} psi_{n+1/2} - alpha_{n-1/2} psi_{n-1/2})
        + Sigma_i V_i psi_i = V_i q_i / 2

closed by psi_i = (psi+ + psi-)/2 and psi_i = tau_n psi_{n+1/2} + (1 - tau_n) psi_{n-1/2}
(see quadrature.py). The starting direction mu = -1 (no angular redistribution) gives the
psi_{1/2} values. Boundaries: vacuum outside; at the inner radius r0 (centre or void cavity)
psi(r0, mu) = psi(r0, -mu), exact for a void sphere because a chord returns mirrored.

Negative outgoing values (spatial or angular) are counted. With `fixup=True` they are set to zero
and the cell balance re-solved without that diamond relation; this makes the sweep nonlinear, so
the Krylov solver never uses it (see solver.solve_within_group).
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _cell(Vq, sigV, m, Ain, Aout, psi_in, dAw, ap, am, t, psia_in, fixup):
    """Returns (psi_cell, psi_out, psia_out, negative): negative = an outgoing value of the plain
    diamond solution was < 0 (then set to zero and re-solved if fixup)."""
    fs = False
    fa = False
    negative = False
    no_angular = ap <= 0.0
    psic = 0.0
    psi_out = 0.0
    psia_out = 0.0
    for _ in range(3):
        coef = sigV
        rhs = Vq + m * Ain * psi_in + dAw * am * psia_in
        if not fs:
            coef += 2.0 * m * Aout
            rhs += m * Aout * psi_in
        if not (fa or no_angular):
            coef += dAw * ap / t
            rhs += dAw * ap * (1.0 - t) / t * psia_in
        psic = rhs / coef
        psi_out = 0.0 if fs else 2.0 * psic - psi_in
        if no_angular:
            psia_out = psic
        else:
            psia_out = 0.0 if fa else (psic - (1.0 - t) * psia_in) / t
        if psi_out < 0.0 or (psia_out < 0.0 and not no_angular):
            negative = True
        if not fixup:
            break
        changed = False
        if psi_out < 0.0 and not fs:
            fs = True
            changed = True
        if psia_out < 0.0 and not fa and not no_angular:
            fa = True
            changed = True
        if not changed:
            break
    return psic, psi_out, psia_out, negative


@njit(cache=True)
def sweep(edges, sig, q, mu, w, alpha, tau, fixup):
    """Scalar flux per cell and partial currents per face for emission density q (n/cm^3).

    Returns (phi[n_cells], j_out[n_faces], j_in[n_faces], phi_face[n_faces], n_negative):
    phi_face is the scalar flux sum_n w_n psi_n at each face; n_negative counts cells and
    directions whose diamond solution had a negative outgoing value (fixed if `fixup`); j_out/j_in are the outward and
    inward partial currents sum_{mu>0 / mu<0} w |mu| psi at each face (multiply by 4 pi r^2 for a rate).
    """
    nc = sig.shape[0]
    N = mu.shape[0]
    half = N // 2
    A = 4.0 * np.pi * edges * edges
    phi = np.zeros(nc)
    jp = np.zeros(nc + 1)
    jm = np.zeros(nc + 1)
    phif = np.zeros(nc + 1)
    psia = np.empty(nc)
    psi_inner = np.empty(half)
    nfix = 0

    # Starting direction mu = -1: -(psi+ - psi-)/dr + Sigma psi = q/2
    psi_in = 0.0
    for i in range(nc - 1, -1, -1):
        dr = edges[i + 1] - edges[i]
        psic = (0.5 * q[i] + 2.0 * psi_in / dr) / (sig[i] + 2.0 / dr)
        psi_out = 2.0 * psic - psi_in
        if psi_out < 0.0:
            nfix += 1
            if fixup:
                psic = (0.5 * q[i] + psi_in / dr) / (sig[i] + 1.0 / dr)
                psi_out = 0.0
        psia[i] = psic
        psi_in = psi_out

    for n in range(N):
        m = abs(mu[n])
        wn = w[n]
        ap = alpha[n + 1]
        am = alpha[n]
        t = tau[n]
        if n < half:  # inward, vacuum at the outer surface
            psi_in = 0.0
            for i in range(nc - 1, -1, -1):
                V = 4.0 * np.pi / 3.0 * (edges[i + 1] ** 3 - edges[i] ** 3)
                dAw = (A[i + 1] - A[i]) / wn
                psic, psi_out, psia_out, fixed = _cell(
                    0.5 * V * q[i], sig[i] * V, m, A[i + 1], A[i], psi_in, dAw, ap, am, t, psia[i], fixup)
                nfix += fixed
                phi[i] += wn * psic
                jm[i] += wn * m * psi_out
                phif[i] += wn * psi_out
                psia[i] = psia_out
                psi_in = psi_out
            psi_inner[n] = psi_in
        else:  # outward, mirrored inflow at the inner radius
            psi_in = psi_inner[N - 1 - n]
            jp[0] += wn * m * psi_in
            phif[0] += wn * psi_in
            for i in range(nc):
                V = 4.0 * np.pi / 3.0 * (edges[i + 1] ** 3 - edges[i] ** 3)
                dAw = (A[i + 1] - A[i]) / wn
                psic, psi_out, psia_out, fixed = _cell(
                    0.5 * V * q[i], sig[i] * V, m, A[i], A[i + 1], psi_in, dAw, ap, am, t, psia[i], fixup)
                nfix += fixed
                phi[i] += wn * psic
                jp[i + 1] += wn * m * psi_out
                phif[i + 1] += wn * psi_out
                psia[i] = psia_out
                psi_in = psi_out
    return phi, jp, jm, phif, nfix


@njit(cache=True)
def carry_forward(a, bad, decay):
    """out[i] = a[i] where not bad[i], else out[i-1] * decay[i] (cell 0 keeps a[0])."""
    out = a.copy()
    for i in range(1, out.shape[0]):
        if bad[i]:
            out[i] = out[i - 1] * decay[i]
    return out
