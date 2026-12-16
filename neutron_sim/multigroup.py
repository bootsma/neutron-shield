"""Multigroup point-source solve: downscatter groups one by one, the thermal upscatter block coupled.

Groups are ascending in energy (index G-1 is the highest). Per group: analytic uncollided flux,
first-collision source from all groups' uncollided flux, then the collided flux.

- Downscatter groups (above the upscatter block) are solved from high to low energy, each with
  `solve_coupled` for one group; their scattering into lower groups is accumulated as it goes.
- The upscatter block is groups 0..t, where t is the highest group that receives scattering from
  a lower group (read from the matrices, not the `thermal_cutoff_eV` attribute). It is solved as
  one coupled GMRES system. Upscatter entries below UPSCATTER_RTOL of their row (round-off in the
  20 MeV xsgen files, up to ~15 MeV) are removed first; the largest removed fraction is reported.

Particle balance (per source unit): source = net removal + leakage, where net removal =
sum over cells and groups of (Sigma_g - sum_g' S(g->g')) phi_g V. With sigma_a in the files, net
removal = absorption - net (n,xn) production. Because the solve is linear diamond difference with
an exact first-collision source, the balance holds to the solver tolerance.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .load import Problem
from .mesh import Mesh, build_problem_mesh
from .quadrature import gauss_legendre
from .solver import CoupledSolution, asymptotic_kappa, solve_coupled, uncollided
from .xsdata import UPSCATTER_RTOL


@dataclass(frozen=True)
class Balance:
    source: float
    net_removal: float  # absorption - net (n,xn) production
    leakage: float  # net outward crossing at the outer surface
    absorption: float | None  # sigma_a * flux, if the files have sigma_a
    production: float | None  # net (n,xn) production = absorption - net_removal
    removal_by_layer: np.ndarray  # (L,)
    absorption_by_layer: np.ndarray | None  # (L,)

    @property
    def relative_error(self) -> float:
        return abs(self.source - self.net_removal - self.leakage) / self.source


@dataclass(frozen=True)
class GroupStats:
    iterations: np.ndarray  # (G,) GMRES iterations (block groups: the block total)
    passes: np.ndarray  # (G,)
    negative_psi: np.ndarray  # (G,) negative outgoing diamond values in the final sweep
    negative_collided_cells: np.ndarray  # (G,) cells with collided phi < 0
    max_cell_residual: np.ndarray  # (G,)
    seconds: float


@dataclass(frozen=True)
class MultigroupResult:
    mesh: Mesh
    group_edges: np.ndarray  # (G+1,) eV
    source: np.ndarray  # (G,) point-source intensity per group
    phi_unc: np.ndarray  # (G, n_cells)
    phi_col: np.ndarray  # (G, n_cells)
    crossing_unc: np.ndarray  # (G, n_faces) uncollided neutrons crossing each face (outward)
    j_out: np.ndarray  # (G, n_faces) collided outward partial current
    j_in: np.ndarray  # (G, n_faces) collided inward partial current
    phi_face_col: np.ndarray  # (G, n_faces) collided scalar flux at faces
    upscatter_top: int  # highest group of the upscatter block (-1: none)
    removed_upscatter_fraction: float  # largest round-off upscatter fraction removed from a row
    negative_tc_diagonal_groups: list[int]
    stats: GroupStats
    balance: Balance
    settings: dict = field(default_factory=dict)

    @property
    def phi(self) -> np.ndarray:
        return self.phi_unc + self.phi_col

    @property
    def crossing_out(self) -> np.ndarray:
        """(G, n_faces) neutrons crossing each sphere outward: N+ = uncollided + 4 pi r^2 J+."""
        return self.crossing_unc + self.mesh.areas * self.j_out

    @property
    def crossing_in(self) -> np.ndarray:
        """(G, n_faces) neutrons crossing each sphere inward: N- = 4 pi r^2 J-."""
        return self.mesh.areas * self.j_in

    @property
    def phi_face(self) -> np.ndarray:
        """(G, n_faces) scalar flux at faces; the uncollided part is S e^-tau / (4 pi r^2) (inf at r = 0)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.crossing_unc / self.mesh.areas + self.phi_face_col

    @property
    def layer_average_flux(self) -> np.ndarray:
        """(L, G) volume-averaged scalar flux in each layer."""
        m = self.mesh
        out = []
        for k in range(len(m.layer_faces) - 1):
            sl = slice(m.layer_faces[k], m.layer_faces[k + 1])
            v = m.volumes[sl]
            out.append((self.phi[:, sl] * v).sum(axis=1) / v.sum())
        return np.array(out)

    @property
    def negative_total_cells(self) -> np.ndarray:
        """(G,) cells with total flux < 0."""
        return np.sum(self.phi < 0, axis=1)


def _clean_upscatter(M: np.ndarray, up_rows: np.ndarray) -> tuple[np.ndarray, float]:
    """Zero the above-diagonal entries of rows that have only round-off upscatter."""
    M = M.copy()
    keep = np.zeros(len(M), dtype=bool)
    keep[up_rows] = True
    upper = np.triu(np.ones_like(M, dtype=bool), k=1) & ~keep[:, None]
    row = np.abs(M).sum(axis=1)
    removed = np.where(row > 0, np.abs(np.where(upper, M, 0.0)).sum(axis=1) / np.where(row > 0, row, 1.0), 0.0)
    M[upper] = 0.0
    return M, float(removed.max(initial=0.0))


def solve_problem(problem: Problem, progress=None) -> MultigroupResult:
    """Run the multigroup solve for a loaded problem. `progress(msg)` is called with short status lines."""
    t0 = time.perf_counter()
    sim = problem.simulation
    st = sim.settings
    tc = st.transport_correction
    mesh = build_problem_mesh(problem)
    quad = gauss_legendre(st.angular_order)
    G, nc = problem.n_groups, mesh.n_cells
    layers = [problem.materials[la.name] for la in sim.geometry]
    L = len(layers)
    slices = [slice(mesh.layer_faces[k], mesh.layer_faces[k + 1]) for k in range(L)]

    sig_l = np.array([m.total(tc) for m in layers])  # (L, G)
    M_l, removed = [], 0.0
    for m in layers:
        M, r = _clean_upscatter(m.scatter(tc), m.upscatter_groups)
        M_l.append(M)
        removed = max(removed, r)
    M_l = np.array(M_l)  # (L, G, G) [from, to]
    up = [np.nonzero(np.triu(M, k=1))[1] for M in M_l]
    t = int(max((u.max() for u in up if len(u)), default=-1))

    sig = np.ascontiguousarray(mesh.cell_values(sig_l).T)  # (G, nc)

    def scatter_into(x: np.ndarray, rows: slice, cols: slice) -> np.ndarray:
        """Emission density into groups `cols` from flux x of groups `rows` (x: (n_rows, nc))."""
        out = np.empty((cols.stop - cols.start, nc))
        for k, sl in enumerate(slices):
            out[:, sl] = M_l[k][rows, cols].T @ x[:, sl]
        return out

    # Uncollided flux and first-collision source (all groups)
    S = problem.source_groups
    phi_unc = np.empty((G, nc))
    cross_unc = np.empty((G, nc + 1))
    for g in range(G):
        u = uncollided(mesh, sig[g], S[g])
        phi_unc[g], cross_unc[g] = u.phi, u.crossing
    q_ext = scatter_into(phi_unc, slice(0, G), slice(0, G))  # first-collision source, (G, nc)

    phi_col = np.zeros((G, nc))
    j_out = np.zeros((G, nc + 1))
    j_in = np.zeros_like(j_out)
    phi_face = np.zeros_like(j_out)
    its = np.zeros(G, dtype=int)
    passes = np.zeros(G, dtype=int)
    nneg = np.zeros(G, dtype=int)
    ncol = np.zeros(G, dtype=int)
    cres = np.zeros(G)

    def store(gs: slice, sol: CoupledSolution):
        phi_col[gs], j_out[gs], j_in[gs], phi_face[gs] = sol.phi, sol.j_out, sol.j_in, sol.phi_face
        its[gs], passes[gs], cres[gs] = sol.iterations, sol.passes, sol.max_cell_residual
        nneg[gs], ncol[gs] = sol.negative_psi, sol.negative_phi_cells

    def kappa_sigma(gs: slice) -> np.ndarray:
        c_l = M_l[:, gs, gs].sum(axis=2) / sig_l[:, gs]  # (L, n_g) scattering kept inside gs
        return np.ascontiguousarray(mesh.cell_values(asymptotic_kappa(c_l.ravel()).reshape(c_l.shape) * sig_l[:, gs]).T)

    # Downscatter groups, high to low energy
    for g in range(G - 1, t, -1):
        gs = slice(g, g + 1)
        if not np.any(q_ext[g]):
            continue
        sol = solve_coupled(mesh, quad, sig[gs], lambda x, gs=gs: scatter_into(x, gs, gs), kappa_sigma(gs),
                            q_ext[gs], st.tolerance, label=f"group {g}")
        store(gs, sol)
        if g > 0:
            q_ext[:g] += scatter_into(sol.phi, gs, slice(0, g))
        if progress and (g % 20 == 0):
            progress(f"group {g}: {sol.iterations} iterations")

    # Upscatter block 0..t
    if t >= 0:
        gs = slice(0, t + 1)
        if progress:
            progress(f"upscatter block: groups 0-{t} ({t + 1} groups, coupled)")
        sol = solve_coupled(mesh, quad, sig[gs], lambda x: scatter_into(x, gs, gs), kappa_sigma(gs), q_ext[gs],
                            st.tolerance, label=f"upscatter block 0-{t}")
        store(gs, sol)

    # Particle balance
    phi = phi_unc + phi_col
    vol = mesh.volumes
    removal_l, absorb_l = np.zeros(L), np.zeros(L)
    have_sa = all(m.sigma_a is not None for m in layers)
    for k, sl in enumerate(slices):
        Phi = (phi[:, sl] * vol[sl]).sum(axis=1)  # (G,) volume-integrated flux
        removal_l[k] = float(((sig_l[k] - M_l[k].sum(axis=1)) * Phi).sum())
        if have_sa:
            absorb_l[k] = float((layers[k].sigma_a * Phi).sum())
    leak = float((cross_unc[:, -1] + mesh.areas[-1] * (j_out[:, -1] - j_in[:, -1])).sum())
    absorption = float(absorb_l.sum()) if have_sa else None
    balance = Balance(
        source=float(S.sum()), net_removal=float(removal_l.sum()), leakage=leak, absorption=absorption,
        production=(absorption - float(removal_l.sum())) if have_sa else None,
        removal_by_layer=removal_l, absorption_by_layer=absorb_l if have_sa else None,
    )
    neg_tc = sorted({int(g) for M in M_l for g in np.nonzero(np.diag(M) < 0)[0]}) if tc else []
    stats = GroupStats(iterations=its, passes=passes, negative_psi=nneg, negative_collided_cells=ncol,
                       max_cell_residual=cres, seconds=time.perf_counter() - t0)
    return MultigroupResult(
        mesh=mesh, group_edges=problem.group_edges, source=S, phi_unc=phi_unc, phi_col=phi_col,
        crossing_unc=cross_unc, j_out=j_out, j_in=j_in, phi_face_col=phi_face, upscatter_top=t,
        removed_upscatter_fraction=removed if removed > 0 else 0.0, negative_tc_diagonal_groups=neg_tc,
        stats=stats, balance=balance,
        settings={"angular_order": st.angular_order, "transport_correction": tc,
                  "max_cell_optical_thickness": st.max_cell_optical_thickness, "tolerance": st.tolerance,
                  "upscatter_rtol": UPSCATTER_RTOL, "n_cells": nc},
    )
