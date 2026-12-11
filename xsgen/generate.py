"""Material -> multigroup cross sections and transfer matrices (design §7)."""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from xsgen.groups import Weighting, collapse_sums, force_boundaries, refine_grid, validate_edges
from xsgen.materials import Material
from xsgen.providers.base import CrossSectionProvider, ProviderError
from xsgen.providers.composite import CompositeProvider
from xsgen.reactions import Reaction
from xsgen.transfer.matrix import MicroTransfer, nuclide_transfer, upscatter_violations
from xsgen.transfer.tables import TransferError
from xsgen.tsl import TSL

log = logging.getLogger(__name__)

#: Output dataset -> reaction collapsed for it.
GROUP_REACTIONS: dict[str, Reaction] = {
    "sigma_t": Reaction.TOTAL,
    "sigma_elastic": Reaction.ELASTIC,   # includes bound thermal scattering where a TSL applies
    "sigma_nonelastic": Reaction.NONELASTIC,
    "sigma_capture": Reaction.CAPTURE,
}

#: Collapsed only when transfer matrices are generated: sigma_a = sigma_t - sigma_s (A6).
NO_NEUTRON_OUT = "sigma_no_neutron_out"

#: Matrix row sums must match sigma_t - sigma_a to this relative tolerance before renormalization.
ROW_SUM_RTOL = 1e-4

#: Above this energy the transport correction is capped at the in-group production
#: (min(mu_bar * nu_sigma_s, nu_scatter_matrix[g, g])). Several secondary neutrons per collision
#: make mu_bar * nu_sigma_s exceed sigma_t (sigma_tr < 0); the cap keeps only the forward
#: scattering that stays in its group. Below it the full correction is kept (validated, §7.5).
TC_CAP_EMIN_EV = 2e7

#: TSL data are only requested from providers whose range starts below this energy.
TSL_PROVIDER_EMIN_LIMIT = 100.0  # eV


@dataclass
class ProviderPart:
    """What one provider contributed (its own isotope expansion and TSL handling)."""

    provider: str
    energy_range: tuple[float, float]
    nuclide_densities: dict[str, float]
    tsl: dict[str, str]
    tsl_fallbacks: list[str]
    grid_points: int
    composition_notes: list[str] = field(default_factory=list)  # missing_nuclide_data: drop


@dataclass
class GroupResult:
    material: Material
    edges: np.ndarray
    xs: dict[str, np.ndarray]
    parts: list[ProviderPart]
    weighting: dict[str, Any]
    points_per_group: int
    notes: list[str] = field(default_factory=list)
    matrices: dict[str, np.ndarray] = field(default_factory=dict)
    transfer_info: dict[str, Any] = field(default_factory=dict)


def prepare_edges(edges: np.ndarray, composite: CompositeProvider) -> np.ndarray:
    edges = validate_edges(edges)
    composite.check_coverage(edges[0], edges[-1])
    return force_boundaries(edges, composite.boundaries())


def check_nuclide_coverage(materials: dict[str, Material], composite: CompositeProvider, edges: np.ndarray) -> None:
    """Fail before any computation when a provider covering part of [edges[0], edges[-1]]
    lacks a nuclide some material needs (options.missing_nuclide_data = "error"). With "drop",
    fail only when a material would be left with no nuclides in some provider's range."""
    problems = []
    for p in composite.providers_for(edges[0], edges[-1]):
        missing: dict[str, list[str]] = {}
        for name, material in materials.items():
            if composite.missing_nuclide_data == "drop":
                if not material.available_atom_densities(p)[0]:
                    problems.append(f"provider '{p.name}': material '{name}' has no nuclide with data")
                continue
            for key in material.atom_densities(p):
                if not p.has(key):
                    missing.setdefault(key, []).append(name)
        if missing:
            problems.append(f"provider '{p.name}' [{p.emin:.4g}, {p.emax:.4g}) eV has no data for "
                            + "; ".join(f"{k} (in {', '.join(v)})" for k, v in sorted(missing.items())))
    if problems:
        raise ProviderError(
            "missing nuclear data (options.missing_nuclide_data: error):\n  " + "\n  ".join(problems)
            + "\nRemove these nuclides from the materials, lower --emax below the provider's range, "
              "add a provider that has them, or set options.missing_nuclide_data: drop."
        )


def _resolve_tsl(
    material: Material, provider: CrossSectionProvider, densities: dict[str, float], allow_fallback: bool
) -> tuple[dict[str, TSL], list[str]]:
    bindings = material.tsl_bindings(densities)
    if provider.emin >= TSL_PROVIDER_EMIN_LIMIT:
        return {}, []
    fallbacks = []
    for nuc, tsl in list(bindings.items()):
        if not provider.has_tsl(tsl):
            msg = f"provider '{provider.name}' lacks TSL '{tsl.value}' for {nuc}"
            if not allow_fallback:
                raise ProviderError(msg + " (set options.allow_free_gas_fallback to use free gas)")
            log.warning("material '%s': %s; using free gas", material.name, msg)
            fallbacks.append(nuc)
            del bindings[nuc]
    return bindings, fallbacks


def generate_group_xs(
    material: Material,
    composite: CompositeProvider,
    edges: np.ndarray,
    weighting: Weighting,
    allow_free_gas_fallback: bool = False,
    points_per_group: int = 20,
    matrices: bool = True,
    transfer_cache: dict | None = None,
    workers: int | None = None,
) -> GroupResult:
    """Collapse the material's macroscopic cross sections (1/cm) to groups, and with
    ``matrices`` build the P0 transfer matrices and transport correction (§7.2, §7.4).

    ``edges`` should come from ``prepare_edges`` so library boundaries are group edges.
    ``transfer_cache`` (any dict) reuses per-nuclide matrices across materials.
    ``workers`` processes compute nuclide transfer matrices in parallel (default: all CPUs).
    """
    edges = validate_edges(edges)
    n_groups = len(edges) - 1
    reactions = dict(GROUP_REACTIONS)
    if matrices:
        reactions[NO_NEUTRON_OUT] = Reaction.NO_NEUTRON_OUT
    num = {name: np.zeros(n_groups) for name in reactions}
    acc = {"count": np.zeros((n_groups, n_groups)), "prod": np.zeros((n_groups, n_groups)), "s1": np.zeros(n_groups)}
    info: dict[str, Any] = {"thermal_cutoff_eV": 0.0, "mu_bar_fallback_nuclides": [], "warnings": []}
    cache = transfer_cache if transfer_cache is not None else {}
    den = np.zeros(n_groups)
    parts: list[ProviderPart] = []
    refinement = refine_grid(edges, points_per_group)
    temperature = material.temperature

    for p in composite.providers_for(edges[0], edges[-1]):
        lo, hi = max(edges[0], p.emin), min(edges[-1], p.emax)
        notes: list[str] = []
        if composite.missing_nuclide_data == "drop":
            densities, notes = material.available_atom_densities(p)
            for note in notes:
                log.warning("material '%s', provider '%s': %s", material.name, p.name, note)
            if not densities:
                raise ProviderError(f"provider '{p.name}' has no data for any nuclide of material '{material.name}'")
        else:
            densities = material.atom_densities(p)
        missing = [k for k in densities if not p.has(k)]
        if missing:
            raise ProviderError(f"provider '{p.name}' has no data for {missing} (material '{material.name}')")
        tsl, fallbacks = _resolve_tsl(material, p, densities, allow_free_gas_fallback)

        pieces = [refinement, edges, weighting.breakpoints(lo, hi), np.array([lo, hi])]
        for key in densities:
            pieces.append(p.energy_grid(key, temperature, tsl.get(key)))
        grid = np.unique(np.concatenate(pieces))
        grid = grid[(grid >= lo) & (grid <= hi)]

        if matrices:
            _precompute_transfers(p, [(k, tsl.get(k)) for k in densities], temperature, edges, weighting,
                                  lo, hi, refinement, points_per_group, cache, workers)
        macro = np.zeros((len(reactions), grid.size))
        for key, n in densities.items():
            if matrices:  # first, so a provider without distributions fails with a clear message
                micro = _micro_transfer(p, key, temperature, tsl.get(key), edges, weighting, lo, hi,
                                        refinement, points_per_group, cache)
                acc["count"] += n * micro.count
                acc["prod"] += n * micro.prod
                acc["s1"] += n * micro.s1
                info["thermal_cutoff_eV"] = max(info["thermal_cutoff_eV"], micro.thermal_cutoff)
                if micro.mu_bar_fallback:
                    info["mu_bar_fallback_nuclides"].append(f"{p.name}:{key}")
                info["warnings"] += micro.warnings
            for i, reaction in enumerate(reactions.values()):
                macro[i] += n * p.micro(key, reaction, grid, temperature, tsl.get(key))

        part_num, part_den = collapse_sums(grid, macro, edges, weighting)
        for i, name in enumerate(reactions):
            num[name] += part_num[i]
        den += part_den
        parts.append(ProviderPart(p.name, (lo, hi), densities, {k: v.value for k, v in tsl.items()},
                                  fallbacks, int(grid.size), notes))
        log.info("material '%s': provider '%s' [%.4g, %.4g] eV, %d nuclides, %d grid points",
                 material.name, p.name, lo, hi, len(densities), grid.size)

    if not (den > 0).all():
        raise ProviderError(f"material '{material.name}': some groups received no weight")
    xs = {name: num[name] / den for name in reactions}
    for name, values in xs.items():
        if (values < 0).any():
            raise ProviderError(f"material '{material.name}': negative {name} in groups {np.where(values < 0)[0]}")
    result = GroupResult(material, edges, xs, parts, weighting.metadata(), points_per_group)
    if matrices:
        _finish_matrices(result, acc, den, info)
    return result


def _cache_key(p, key, temperature, tsl, edges, weighting, lo, hi, points_per_group):
    return (p.name, key, temperature, tsl, lo, hi, edges.tobytes(), weighting.cache_key(), points_per_group)


def _compute_transfer(p, key, temperature, tsl, edges, weighting, lo, hi, refinement) -> MicroTransfer:
    src = p.transfer_source(key, temperature, tsl)
    t0 = time.perf_counter()
    try:
        micro = nuclide_transfer(src, edges, weighting, lo, hi, refinement)
        log.info("provider '%s': %s transfer matrices in %.1f s", p.name, key, time.perf_counter() - t0)
        return micro
    except TransferError as e:
        raise ProviderError(f"provider '{p.name}', {key}: {e}") from None


_TASKS: list = []  # inherited by forked workers (no pickling of providers or library data)


def _run_task(i: int) -> MicroTransfer:
    return _compute_transfer(*_TASKS[i])


def _precompute_transfers(p, keys, temperature, edges, weighting, lo, hi, refinement, points_per_group, cache, workers):
    """Fill the cache for every (nuclide, tsl) of one provider, in parallel when it pays off."""
    global _TASKS
    todo = [(k, t) for k, t in keys
            if _cache_key(p, k, temperature, t, edges, weighting, lo, hi, points_per_group) not in cache]
    if not todo:
        return
    p.transfer_source(todo[0][0], temperature, todo[0][1])  # clear error if the provider has no distributions
    workers = min(workers or os.cpu_count() or 1, len(todo))
    tasks = [(p, k, temperature, t, edges, weighting, lo, hi, refinement) for k, t in todo]
    if workers > 1 and "fork" in multiprocessing.get_all_start_methods():
        _TASKS = tasks
        try:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
                results = list(ex.map(_run_task, range(len(tasks))))
        finally:
            _TASKS = []
    else:
        results = [_compute_transfer(*t) for t in tasks]
    for (k, t), r in zip(todo, results):
        cache[_cache_key(p, k, temperature, t, edges, weighting, lo, hi, points_per_group)] = r


def _micro_transfer(p, key, temperature, tsl, edges, weighting, lo, hi, refinement, points_per_group, cache):
    ck = _cache_key(p, key, temperature, tsl, edges, weighting, lo, hi, points_per_group)
    if ck not in cache:
        cache[ck] = _compute_transfer(p, key, temperature, tsl, edges, weighting, lo, hi, refinement)
    micro: MicroTransfer = cache[ck]
    return micro


def _finish_matrices(result: GroupResult, acc: dict, den: np.ndarray, info: dict) -> None:
    """Macroscopic matrices, self-checks and derived quantities (§7, §7.2, §7.4)."""
    name, edges, xs = result.material.name, result.edges, result.xs
    count, prod, s1 = acc["count"] / den[:, None], acc["prod"] / den[:, None], acc["s1"] / den

    if (count < -1e-12 * count.max()).any() or (prod < -1e-12 * prod.max()).any():
        raise ProviderError(f"material '{name}': negative transfer matrix elements")
    up = upscatter_violations(count, edges, info["thermal_cutoff_eV"])
    if up:
        raise ProviderError(f"material '{name}': upscatter above the thermal cutoff "
                            f"({info['thermal_cutoff_eV']:.4g} eV) in groups {up}")

    sigma_a = xs.pop(NO_NEUTRON_OUT)
    sigma_s = xs["sigma_t"] - sigma_a
    rows = count.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = np.where(sigma_s > 0, rows / sigma_s - 1, 0.0)
    worst = int(np.argmax(np.abs(dev)))
    if abs(dev[worst]) > ROW_SUM_RTOL:
        raise ProviderError(
            f"material '{name}': scatter matrix row sum differs from sigma_t - sigma_a by "
            f"{dev[worst]:.3g} (relative) in group {worst} [{edges[worst]:.4g}, {edges[worst + 1]:.4g}] eV"
        )
    # Remove the residual (non-lin-lin thermal cross sections integrated on different grids).
    scale = np.where(rows > 0, sigma_s / np.where(rows > 0, rows, 1.0), 1.0)
    count, prod, s1 = count * scale[:, None], prod * scale[:, None], s1 * scale

    nu_sigma_s = prod.sum(axis=1)
    mu_bar = np.where(nu_sigma_s > 0, s1 / np.where(nu_sigma_s > 0, nu_sigma_s, 1.0), 0.0)
    high = edges[:-1] >= TC_CAP_EMIN_EV * (1 - 1e-12)
    correction = np.where(high, np.minimum(s1, np.diag(prod)), s1)
    capped = np.where(high & (np.diag(prod) < s1))[0]
    tc = prod.copy()
    tc[np.diag_indices_from(tc)] -= correction
    xs["sigma_s"] = sigma_s
    xs["sigma_a"] = sigma_a
    xs["sigma_tr"] = xs["sigma_t"] - correction
    xs["mu_bar"] = mu_bar
    result.matrices = {"scatter_matrix": count, "nu_scatter_matrix": prod, "nu_scatter_matrix_tc": tc}
    info["transport_correction_cap_eV"] = TC_CAP_EMIN_EV
    info["tc_capped_groups"] = [int(g) for g in capped]
    info["negative_tc_diagonal_groups"] = [int(g) for g in np.where(np.diag(tc) < 0)[0]]
    info["row_sum_max_relative_deviation"] = float(abs(dev[worst]))
    result.transfer_info = info
