"""Point source: analytic uncollided flux + first-collision source; collided flux by S_N with GMRES.

Uncollided flux from an isotropic point source of strength S at the centre (void cavity of radius
r0 around it): phi_u(r) = S exp(-tau(r)) / (4 pi r^2), tau(r) = int_{r0}^{r} Sigma dr'. Its exact
cell volume average is S exp(-tau_{i-1/2}) (1 - exp(-Sigma_i dr_i)) / (Sigma_i V_i). The uncollided
neutrons crossing the sphere at r (all outward) are S exp(-tau(r)).

The collided flux solves (I - L^-1 Sigma_s) phi = L^-1 Q_fc, where L^-1 is one sweep with zero
inflow; GMRES on this system converges for c -> 1, where source iteration would need thousands of
sweeps. Further GMRES passes scale the unknowns cell by cell until every cell's own residual is
small, not just the 2-norm dominated by the largest cells (see `solve_within_group`). A final
sweep with the converged scattering source gives the reported flux and face currents (no
negative-flux fixup by default: see `solve_within_group`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .mesh import Mesh
from .quadrature import Quadrature
from .sweep import carry_forward as _carry_forward
from .sweep import sweep

GMRES_RESTART = 50
GMRES_MAXITER = 40  # restart cycles per pass
MAX_PASSES = 6  # GMRES passes (first unscaled, then rescaled)
CELL_RTOL = 1e-6  # per-cell relative residual required (or 100 * tol if larger)
SCALE_FLOOR = 1e-280  # smallest GMRES scale (flux per source unit); deep fluxes underflow to 0


class ConvergenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class Uncollided:
    phi: np.ndarray  # n_cells, cell-volume averages (cm^-2 per source unit)
    crossing: np.ndarray  # n_faces, neutrons crossing each face outward, S exp(-tau)
    tau: np.ndarray  # n_faces, optical depth from r0


def uncollided(mesh: Mesh, sig: np.ndarray, S: float) -> Uncollided:
    """Uncollided flux of a point source S at the centre; `sig` is the total cross section per cell."""
    x = sig * mesh.widths
    tau = np.concatenate([[0.0], np.cumsum(x)])
    # int_cell exp(-tau) dr = exp(-tau_in) * dr * (1 - e^-x)/x
    frac = np.where(x > 0, -np.expm1(-x) / np.where(x > 0, x, 1.0), 1.0)
    phi = S * np.exp(-tau[:-1]) * mesh.widths * frac / mesh.volumes
    return Uncollided(phi=phi, crossing=S * np.exp(-tau), tau=tau)


@dataclass(frozen=True)
class GroupSolution:
    phi: np.ndarray  # n_cells, collided scalar flux
    j_out: np.ndarray  # n_faces, outward partial current (collided)
    j_in: np.ndarray  # n_faces, inward partial current (collided)
    iterations: int  # GMRES inner iterations over all passes (~ sweeps)
    passes: int  # GMRES passes (1 = unscaled pass sufficed)
    negative_psi: int  # cell-directions with a negative outgoing diamond value in the final sweep
    negative_phi_cells: int  # cells with collided phi < 0 (expected with negative TC diagonals)
    fixup: bool  # True: the final sweep applied the set-to-zero fixup
    fixup_change: float  # volume-integrated |phi_final - phi_gmres| / volume-integrated |phi|
    residual: float  # final GMRES relative residual (last pass, scaled unknowns)


def _sweep(mesh, sig, q, quad, fixup):
    return sweep(mesh.edges, sig, q, quad.mu, quad.w, quad.alpha, quad.tau, fixup)


def asymptotic_kappa(c) -> np.ndarray:
    """One-group asymptotic decay constant kappa/Sigma: (c/kappa) artanh(kappa) = 1 (0 < c < 1);
    1 for c <= 0 (no scattering), 0 for c >= 1."""
    c = np.atleast_1d(np.asarray(c, dtype=float))
    out = np.ones_like(c)
    out[c >= 1.0] = 0.0
    inner = (c > 0.0) & (c < 1.0)
    if np.any(inner):
        cc = c[inner]
        lo, hi = np.zeros_like(cc), np.ones_like(cc)
        for _ in range(60):  # bisection; f(k) = c artanh(k)/k - 1 is increasing in k
            k = 0.5 * (lo + hi)
            f = np.where(k > 0, cc * np.arctanh(np.minimum(k, 1 - 1e-16)) / np.maximum(k, 1e-300), cc) - 1.0
            lo, hi = np.where(f < 0, k, lo), np.where(f < 0, hi, k)
        out[inner] = 0.5 * (lo + hi)
    return out


def _rescale(phi: np.ndarray, b: np.ndarray, bad: np.ndarray, mesh: Mesh, sig: np.ndarray,
             sig_s: np.ndarray) -> np.ndarray:
    """Scale for the next GMRES pass: max(|phi|, |b|) in cells that passed the residual test; in
    failed cells r^2 * scale is carried outward from the previous cell at the asymptotic
    within-group decay exp(-kappa(c) Sigma dr) (the slowest decay the scattering can sustain),
    c = sig_s / sig, but never below |b|."""
    r2 = mesh.centers**2
    a = np.maximum(np.abs(phi), np.abs(b)) * r2
    decay = np.exp(-np.minimum(asymptotic_kappa(sig_s / sig) * sig * mesh.widths, 700.0))
    out = np.maximum(_carry_forward(a, bad, decay) / r2, np.abs(b))
    # Floor: values this small are meaningless and their reciprocals would overflow
    return np.maximum(out, SCALE_FLOOR)


def cell_residual(mesh: Mesh, quad: Quadrature, sig, sig_s, q_ext, phi) -> np.ndarray:
    """Per-cell relative residual |phi - L^-1 sig_s phi - L^-1 q_ext| / (|phi| + |L^-1 sig_s phi| + |L^-1 q_ext|)
    (sweeps are accurate cell by cell; the sum of magnitudes stays meaningful where phi changes sign).
    Cells whose magnitudes are all below 1e20 * SCALE_FLOOR count as converged."""
    k = _sweep(mesh, sig, sig_s * phi, quad, False)[0]
    b = _sweep(mesh, sig, q_ext, quad, False)[0]
    d = np.abs(phi) + np.abs(k) + np.abs(b)
    r = np.abs(phi - k - b)
    return np.where(d > 1e20 * SCALE_FLOOR, r / np.maximum(d, 1e-300), 0.0)


def solve_within_group(mesh: Mesh, quad: Quadrature, sig: np.ndarray, sig_s: np.ndarray, q_ext: np.ndarray,
                       tol: float = 1e-8, fixup: bool = False) -> GroupSolution:
    """Solve L phi = sig_s phi + q_ext for one group (all arrays per cell; sig_s may be negative).

    The reported flux and currents come from one final sweep with the converged scattering source.
    Default: the linear diamond-difference solution, which conserves particles exactly; negative
    outgoing angular values are only counted. fixup=True zeroes them in that final sweep, which is
    then not consistent with the converged source (particle balance off by about fixup_change:
    1.5 % for c = 0.3 at tau_max = 1, S16, in the one-group point-source tests).
    """
    sig = np.ascontiguousarray(sig, dtype=float)
    sig_s = np.ascontiguousarray(sig_s, dtype=float)
    q_ext = np.ascontiguousarray(q_ext, dtype=float)
    nc = mesh.n_cells
    b = _sweep(mesh, sig, q_ext, quad, False)[0]
    count = [0]
    passes = 0
    cell_tol = max(CELL_RTOL, 100.0 * tol)
    if not np.any(sig_s) or not np.any(b):
        phi, residual = b, 0.0
    else:
        # The flux spans many decades (1/r^2 at the source, deep attenuation). An unscaled 2-norm
        # residual is dominated by the largest cells and leaves the rest under-converged (1 %
        # particle loss in a c = 0.9 sphere). So: pass 1 unscaled; then passes with the unknowns
        # scaled cell by cell (`_rescale`), until GMRES converges AND every cell's own relative
        # residual (`cell_residual`) is below cell_tol.
        def cb(_):
            count[0] += 1

        def solve(scale, x0):
            def matvec(y):
                return y - _sweep(mesh, sig, sig_s * (scale * y), quad, False)[0] / scale

            rhs = b / scale
            op = LinearOperator((nc, nc), matvec=matvec, dtype=float)
            y, info = gmres(op, rhs, x0=x0, rtol=tol, atol=0.0, restart=GMRES_RESTART, maxiter=GMRES_MAXITER,
                            callback=cb, callback_type="pr_norm")
            res = float(np.linalg.norm(matvec(y) - rhs) / np.linalg.norm(rhs))
            return scale * y, info, res

        scale = np.ones(nc)
        phi = None
        for passes in range(1, MAX_PASSES + 1):
            phi, info, residual = solve(scale, None if phi is None else phi / scale)
            bad = cell_residual(mesh, quad, sig, sig_s, q_ext, phi) > cell_tol
            if info == 0 and not bad.any():
                break
            scale = _rescale(phi, b, bad, mesh, sig, sig_s)
        else:
            worst = cell_residual(mesh, quad, sig, sig_s, q_ext, phi)
            raise ConvergenceError(
                f"within-group solve did not converge in {MAX_PASSES} GMRES passes: GMRES info={info}, "
                f"relative residual {residual:.3g}; {int((worst > cell_tol).sum())} of {nc} cells have a "
                f"relative residual above {cell_tol:g} (max {worst.max():.3g})")
    final, j_out, j_in, nneg = _sweep(mesh, sig, sig_s * phi + q_ext, quad, fixup)
    vol = mesh.volumes
    total = max(float(np.sum(np.abs(final) * vol)), 1e-300)
    return GroupSolution(phi=final, j_out=j_out, j_in=j_in, iterations=count[0], passes=passes, negative_psi=int(nneg),
                         negative_phi_cells=int(np.sum(final < 0)), fixup=fixup,
                         fixup_change=float(np.sum(np.abs(final - phi) * vol) / total), residual=residual)


@dataclass(frozen=True)
class OneGroupResult:
    mesh: Mesh
    unc: Uncollided
    col: GroupSolution
    absorption: float  # total absorption rate (uncollided + collided)
    leakage: float  # neutrons leaving the outer surface

    @property
    def phi(self) -> np.ndarray:
        return self.unc.phi + self.col.phi

    @property
    def negative_total_cells(self) -> int:
        """Cells where uncollided + collided flux < 0 (the physical flux)."""
        return int(np.sum(self.phi < 0))

    @property
    def crossing_out(self) -> np.ndarray:
        """Neutrons crossing each face outward (uncollided + collided)."""
        return self.unc.crossing + self.mesh.areas * self.col.j_out

    @property
    def crossing_in(self) -> np.ndarray:
        return self.mesh.areas * self.col.j_in


def solve_one_group_point_source(mesh: Mesh, quad: Quadrature, sig: np.ndarray, sig_s: np.ndarray, S: float = 1.0,
                                 tol: float = 1e-8) -> OneGroupResult:
    """One group, isotropic point source S at the centre; sig, sig_s per cell (isotropic scattering)."""
    sig = np.asarray(sig, dtype=float)
    sig_s = np.asarray(sig_s, dtype=float)
    unc = uncollided(mesh, sig, S)
    col = solve_within_group(mesh, quad, sig, sig_s, sig_s * unc.phi, tol)
    phi = unc.phi + col.phi
    absorption = float(np.sum((sig - sig_s) * phi * mesh.volumes))
    leakage = float(unc.crossing[-1] + mesh.areas[-1] * (col.j_out[-1] - col.j_in[-1]))
    return OneGroupResult(mesh=mesh, unc=unc, col=col, absorption=absorption, leakage=leakage)
