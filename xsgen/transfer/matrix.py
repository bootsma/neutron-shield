"""Group transfer matrices for one nuclide (design §7.2, §7.4).

For every neutron-emitting component c (elastic in its kinematic regimes, each
reaction's neutron products, thermal parts) the engine accumulates, per group g:

    count[g, g'] = int_g w sigma_c        p0_c(E -> g') dE
    prod[g, g']  = int_g w sigma_c nu_c   p0_c(E -> g') dE
    s1[g]        = int_g w sigma_c nu_c   mu1_c(E)      dE

(numerators; the caller divides by int_g w). sigma_c is integrated exactly on
its native lin-lin grid (plus group edges, weighting breakpoints and refinement
points). The kernel is smooth in E, so it is evaluated on a coarser set of
incident nodes (group edges, a few log points per group and the distribution's
own incident energies) and interpolated linearly between nodes, never across a
group edge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import openmc.data as d

from xsgen.groups import Weighting
from xsgen.transfer.inventory import FISSION_MTS
from xsgen.transfer.kernels import AngleTable, Kernel, ProductKernel, two_body
from xsgen.transfer.tables import ISOTROPIC, TransferError
from xsgen.transfer.thermal import (
    FREE_GAS_CUTOFF_KT,
    free_gas_kernel,
    thermal_elastic_kernel,
    thermal_inelastic_kernel,
)
from xsgen.tsl import TSL

log = logging.getLogger(__name__)

#: Initial log-spaced kernel nodes per group (besides edges and distribution energies).
NODES_PER_GROUP = 4
#: Adaptive refinement: an incident interval is bisected while the kernel at its midpoint differs
#: from linear interpolation by more than this (L1 over outgoing groups, plus |mu1| difference).
NODE_TOLERANCE = 5e-3
MAX_REFINEMENTS = 10
#: Tolerance on nu * mean outgoing energy <= E + Q (relative to E).
ENERGY_BALANCE_TOL = 0.02


@dataclass
class TransferSource:
    """Everything the engine needs for one nuclide at one temperature."""

    key: str
    data: d.IncidentNeutron
    label: str                       # temperature label in ``data``
    kT: float                        # eV
    tsl: TSL | None = None
    table: d.ThermalScattering | None = None
    table_label: str | None = None


@dataclass
class Component:
    name: str
    mt: int
    xs: Callable[[np.ndarray], np.ndarray]
    grid: np.ndarray
    lo: float
    hi: float
    kernel: Callable[[float], Kernel]
    energies: np.ndarray
    nu: Callable[[np.ndarray], np.ndarray] | None = None
    q: float | None = None           # None: thermal (no energy-balance check, upscatter allowed)


@dataclass
class MicroTransfer:
    count: np.ndarray
    prod: np.ndarray
    s1: np.ndarray
    thermal_cutoff: float            # highest energy where upscatter is allowed
    mu_bar_fallback: bool = False
    components: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _linlin(f: d.Tabulated1D, what: str) -> tuple[Callable, np.ndarray]:
    if list(f.interpolation) != [2]:
        raise TransferError(f"{what}: cross section interpolation {list(f.interpolation)} not supported")
    x, y = np.asarray(f.x, dtype=float), np.asarray(f.y, dtype=float)
    return (lambda e: np.interp(e, x, y, left=0.0, right=0.0)), x


def _callable_xs(f) -> tuple[Callable, np.ndarray]:
    grid = np.asarray(getattr(f, "x", getattr(f, "bragg_edges", [])), dtype=float)
    return (lambda e: np.asarray(f(np.asarray(e)), dtype=float)), grid


def build_components(src: TransferSource, edges: np.ndarray, lo: float, hi: float) -> tuple[list[Component], bool]:
    """Neutron-emitting components of a nuclide within [lo, hi]; also returns the mu-bar fallback flag."""
    data, t, A = src.data, src.label, src.data.atomic_weight_ratio
    comps: list[Component] = []
    name = src.key

    # ---------------------------------------------------------------- elastic regimes
    elastic = data.reactions[2]
    el_xs, el_grid = _linlin(elastic.xs[t], f"{name} MT2")
    free_gas_hi = FREE_GAS_CUTOFF_KT * src.kT
    tsl_hi = lo
    if src.table is not None:
        table, tl = src.table, src.table_label
        tsl_hi = min(float(table.energy_max), hi)
        f, g = _callable_xs(table.inelastic.xs[tl])
        k = thermal_inelastic_kernel(table.inelastic.distribution[tl], edges)
        comps.append(Component(f"{name} TSL inelastic", 2, f, g, lo, tsl_hi, k, k.energies))
        if table.elastic is not None:
            f, g = _callable_xs(table.elastic.xs[tl])
            k = thermal_elastic_kernel(table.elastic.distribution[tl], edges)
            comps.append(Component(f"{name} TSL elastic", 2, f, g, lo, tsl_hi, k, k.energies))
    fg_lo, fg_hi = max(lo, tsl_hi), min(hi, free_gas_hi)
    if fg_hi > fg_lo:
        comps.append(Component(f"{name} free gas", 2, el_xs, el_grid, fg_lo, fg_hi,
                               lambda E: free_gas_kernel(E, A, src.kT, edges), np.array([])))

    products = [p for p in elastic.products if p.particle == "neutron"]
    dist = products[0].distribution[0] if products and products[0].distribution else None
    fallback = dist is None or getattr(dist, "angle", None) is None or len(dist.angle.energy) == 0
    rest_lo = max(lo, tsl_hi, free_gas_hi)
    if hi > rest_lo:
        if fallback:
            log.warning("%s: no elastic angular data, using isotropic CM (mu_bar = 2/(3A))", name)
            k = lambda E: two_body(E, A, E * A * A / (A + 1) ** 2, ISOTROPIC, edges)  # noqa: E731
            energies = np.array([])
        else:
            angles = AngleTable(dist.angle)
            k = lambda E: two_body(E, A, E * A * A / (A + 1) ** 2, angles.at(E), edges)  # noqa: E731
            energies = angles.energy
        comps.append(Component(f"{name} MT2", 2, el_xs, el_grid, rest_lo, hi, k, energies, q=0.0))

    # ---------------------------------------------------------------- other neutron-emitting reactions
    for mt, rx in sorted(data.reactions.items()):
        if rx.redundant or mt == 2:
            continue
        neutrons = [p for p in rx.products if p.particle == "neutron"]
        if not neutrons:
            continue
        what = f"{name} MT{mt}"
        if mt in FISSION_MTS:
            raise TransferError(f"{what}: fission is not supported in v1")
        xs, grid = _linlin(rx.xs[t], what)
        if grid[0] >= hi or grid[-1] <= lo:
            continue
        for i, product in enumerate(neutrons):
            k = ProductKernel(product, A, rx.center_of_mass, edges, what)
            comps.append(Component(f"{what}" + (f" product {i}" if len(neutrons) > 1 else ""), mt, xs, grid,
                                   max(lo, grid[0]), hi, k, k.energies, nu=product.yield_, q=float(rx.q_value)))
    return comps, fallback


def _kernel_nodes(comp: Component, edges: np.ndarray, e_a: float, e_b: float) -> np.ndarray:
    inside = edges[(edges > e_a) & (edges < e_b)]
    bounds = np.concatenate([[e_a], inside, [e_b]])
    pts = [np.geomspace(a, b, NODES_PER_GROUP + 2) for a, b in zip(bounds[:-1], bounds[1:])]
    extra = comp.energies[(comp.energies > e_a) & (comp.energies < e_b)]
    return np.unique(np.concatenate(pts + [extra]))


def refine_nodes(kernel: Callable[[float], Kernel], nodes: np.ndarray, tol: float = None, max_levels: int = None):
    """Evaluate the kernel at ``nodes`` and bisect intervals where linear interpolation in E is
    not accurate (kinematic band crossing a group edge: elastic and level inelastic on heavy
    targets change abruptly with E). Returns (nodes, p0, mu1, ebar) sorted by energy."""
    tol = NODE_TOLERANCE if tol is None else tol
    max_levels = MAX_REFINEMENTS if max_levels is None else max_levels
    ks = {float(e): kernel(float(e)) for e in nodes}
    todo = list(zip(nodes[:-1], nodes[1:]))
    for _ in range(max_levels):
        nxt = []
        for a, b in todo:
            m = 0.5 * (a + b)
            if m <= a or m >= b:
                continue
            km = kernel(m)
            ka, kb = ks[float(a)], ks[float(b)]
            err = np.abs(km.p0 - 0.5 * (ka.p0 + kb.p0)).sum() + abs(km.mu1 - 0.5 * (ka.mu1 + kb.mu1))
            ks[float(m)] = km
            if err > tol:
                nxt += [(a, m), (m, b)]
        if not nxt:
            break
        todo = nxt
    e = np.array(sorted(ks))
    kk = [ks[x] for x in e]
    return e, np.array([k.p0 for k in kk]), np.array([k.mu1 for k in kk]), np.array([k.ebar for k in kk])


def integrate_component(
    comp: Component, edges: np.ndarray, weighting: Weighting, refinement: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None] | None:
    """(count, prod, s1, energy-balance warning) of one component, or None if its cross section is zero."""
    lo, hi = comp.lo, comp.hi
    pieces = [comp.grid, edges, refinement, weighting.breakpoints(lo, hi), np.array([lo, hi])]
    grid = np.unique(np.concatenate(pieces))
    grid = grid[(grid >= lo) & (grid <= hi)]
    if grid.size < 2:
        return None
    sigma = comp.xs(grid)
    if (sigma < 0).any():
        raise TransferError(f"{comp.name}: negative cross section")
    num, _ = weighting.interval_integrals(grid, sigma)
    active = np.nonzero(num > 0)[0]
    if active.size == 0:
        return None
    grid_lo, num = grid[:-1][active], num[active]
    grid_hi = grid[1:][active]
    mid = 0.5 * (grid_lo + grid_hi)
    nu = np.asarray(comp.nu(mid), dtype=float) if comp.nu is not None else np.ones_like(mid)
    G = len(edges) - 1
    group = np.clip(np.searchsorted(edges, grid_lo, side="right") - 1, 0, G - 1)

    nodes = _kernel_nodes(comp, edges, grid_lo[0], grid_hi[-1])
    nodes, p0, mu1, ebar = refine_nodes(comp.kernel, nodes)
    warning = _check_kernels(comp, nodes, p0, ebar)
    if comp.q is not None:  # not thermal: no outgoing energy above E
        p0, cap = cap_above_incident(p0, nodes, edges)
        if cap:
            cap = f"{comp.name}: {cap}"
            log.warning(cap)
            warning = cap if warning is None else f"{warning}; {cap}"

    j = np.clip(np.searchsorted(nodes, mid, side="right") - 1, 0, max(nodes.size - 2, 0))
    if nodes.size == 1:
        t = np.zeros_like(mid)
        j1 = j
    else:
        j1 = j + 1
        t = np.clip((mid - nodes[j]) / (nodes[j1] - nodes[j]), 0.0, 1.0)
    wc = np.zeros((G, nodes.size))
    np.add.at(wc, (group, j), num * (1 - t))
    np.add.at(wc, (group, j1), num * t)
    wp = np.zeros((G, nodes.size))
    np.add.at(wp, (group, j), num * nu * (1 - t))
    np.add.at(wp, (group, j1), num * nu * t)
    return wc @ p0, wp @ p0, wp @ mu1, warning


def cap_above_incident(p0: np.ndarray, nodes: np.ndarray, edges: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, str | None]:
    """Move outgoing probability in groups above the incident energy into the incident group.

    Outside the thermal range E' > E is unphysical; it comes from library tables (e.g. JENDL/HE
    H1 MT5, converted from LAW 7, at its 279 MeV threshold tabulates E' up to 350 MeV). Counts and
    production are kept; only the outgoing group changes. Returns the message when more than
    `tol` of a kernel moved.
    """
    G = len(edges) - 1
    gE = np.clip(np.searchsorted(edges, nodes, side="left") - 1, 0, G - 1)  # E on an edge: group below
    above = np.arange(G)[None, :] > gE[:, None]
    moved = np.where(above, p0, 0.0).sum(axis=1)
    if not (moved > 0).any():
        return p0, None
    p0 = np.where(above, 0.0, p0)
    p0[np.arange(len(nodes)), gE] += moved
    bad = moved > tol
    if not bad.any():
        return p0, None
    i = int(np.argmax(moved))
    return p0, (f"outgoing energy above E at {int(bad.sum())} of {len(nodes)} incident nodes in "
                f"[{nodes[bad].min():.4g}, {nodes[bad].max():.4g}] eV (max {moved[i]:.3g} of the kernel at "
                f"E={nodes[i]:.4g} eV), moved to the incident group (library data)")


def _check_kernels(comp: Component, nodes: np.ndarray, p0: np.ndarray, ebar: np.ndarray) -> str | None:
    """Normalization and sign are hard errors (engine bugs). Energy balance is checked against
    E + Q and reported as a warning: it can fail because of the evaluation itself (e.g. Fe56
    MT91 just above threshold tabulates outgoing energies far above E + Q)."""
    norm = p0.sum(axis=1)
    bad = np.abs(norm - 1) > 1e-6
    if bad.any():
        raise TransferError(f"{comp.name}: kernel not normalized at E={nodes[bad][0]:g} eV (sum {norm[bad][0]:.8g})")
    if (p0 < -1e-12).any():
        raise TransferError(f"{comp.name}: negative transfer probability")
    if comp.q is None:
        return None
    nu = np.asarray(comp.nu(nodes), dtype=float) if comp.nu is not None else np.ones_like(nodes)
    limit = nodes + comp.q
    ok = limit > 0
    excess = nu[ok] * ebar[ok] - limit[ok]
    bad = excess > ENERGY_BALANCE_TOL * nodes[ok]
    if not bad.any():
        return None
    i = int(np.argmax(excess / nodes[ok]))
    msg = (f"{comp.name}: nu * mean E' exceeds E + Q at {int(bad.sum())} of {int(ok.sum())} incident nodes "
           f"in [{nodes[ok][bad].min():.4g}, {nodes[ok][bad].max():.4g}] eV; worst at E={nodes[ok][i]:.4g} eV: "
           f"{nu[ok][i] * ebar[ok][i]:.4g} > {limit[ok][i]:.4g} eV (library data)")
    log.warning(msg)
    return msg


def nuclide_transfer(
    src: TransferSource, edges: np.ndarray, weighting: Weighting, lo: float, hi: float, refinement: np.ndarray
) -> MicroTransfer:
    """Microscopic transfer numerators (barns x int w dE) for one nuclide on [lo, hi]."""
    G = len(edges) - 1
    count, prod, s1 = np.zeros((G, G)), np.zeros((G, G)), np.zeros(G)
    comps, fallback = build_components(src, edges, lo, hi)
    names, warnings = [], []
    thermal_cutoff = lo
    for comp in comps:
        res = integrate_component(comp, edges, weighting, refinement)
        if res is None:
            continue
        count += res[0]
        prod += res[1]
        s1 += res[2]
        names.append(comp.name)
        if res[3]:
            warnings.append(res[3])
        if comp.q is None:
            thermal_cutoff = max(thermal_cutoff, comp.hi)
    return MicroTransfer(count, prod, s1, thermal_cutoff, fallback, names, warnings)


def upscatter_violations(matrix: np.ndarray, edges: np.ndarray, thermal_cutoff: float, rtol: float = 1e-6) -> list[int]:
    """Incident groups entirely above the thermal cutoff that send neutrons to higher groups."""
    bad = []
    for g in range(matrix.shape[0]):
        if edges[g] < thermal_cutoff * (1 - 1e-12):
            continue
        row = matrix[g]
        if row[g + 1:].sum() > rtol * max(row.sum(), 1e-300):
            bad.append(g)
    return bad
