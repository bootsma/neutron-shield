"""Material -> multigroup cross sections (design §7, step 4: no transfer matrices yet)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from xsgen.groups import Weighting, collapse_sums, force_boundaries, refine_grid, validate_edges
from xsgen.materials import Material
from xsgen.providers.base import CrossSectionProvider, ProviderError
from xsgen.providers.composite import CompositeProvider
from xsgen.reactions import Reaction
from xsgen.tsl import TSL

log = logging.getLogger(__name__)

#: Output dataset -> reaction collapsed for it.
GROUP_REACTIONS: dict[str, Reaction] = {
    "sigma_t": Reaction.TOTAL,
    "sigma_elastic": Reaction.ELASTIC,   # includes bound thermal scattering where a TSL applies
    "sigma_nonelastic": Reaction.NONELASTIC,
    "sigma_capture": Reaction.CAPTURE,
}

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


@dataclass
class GroupResult:
    material: Material
    edges: np.ndarray
    xs: dict[str, np.ndarray]
    parts: list[ProviderPart]
    weighting: dict[str, Any]
    points_per_group: int
    notes: list[str] = field(default_factory=list)


def prepare_edges(edges: np.ndarray, composite: CompositeProvider) -> np.ndarray:
    edges = validate_edges(edges)
    composite.check_coverage(edges[0], edges[-1])
    return force_boundaries(edges, composite.boundaries())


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
) -> GroupResult:
    """Collapse the material's macroscopic cross sections (1/cm) to groups.

    ``edges`` should come from ``prepare_edges`` so library boundaries are group edges.
    """
    edges = validate_edges(edges)
    n_groups = len(edges) - 1
    num = {name: np.zeros(n_groups) for name in GROUP_REACTIONS}
    den = np.zeros(n_groups)
    parts: list[ProviderPart] = []
    refinement = refine_grid(edges, points_per_group)
    temperature = material.temperature

    for p in composite.providers_for(edges[0], edges[-1]):
        lo, hi = max(edges[0], p.emin), min(edges[-1], p.emax)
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

        macro = np.zeros((len(GROUP_REACTIONS), grid.size))
        for key, n in densities.items():
            for i, reaction in enumerate(GROUP_REACTIONS.values()):
                macro[i] += n * p.micro(key, reaction, grid, temperature, tsl.get(key))

        part_num, part_den = collapse_sums(grid, macro, edges, weighting)
        for i, name in enumerate(GROUP_REACTIONS):
            num[name] += part_num[i]
        den += part_den
        parts.append(ProviderPart(p.name, (lo, hi), densities, {k: v.value for k, v in tsl.items()},
                                  fallbacks, int(grid.size)))
        log.info("material '%s': provider '%s' [%.4g, %.4g] eV, %d nuclides, %d grid points",
                 material.name, p.name, lo, hi, len(densities), grid.size)

    if not (den > 0).all():
        raise ProviderError(f"material '{material.name}': some groups received no weight")
    xs = {name: num[name] / den for name in GROUP_REACTIONS}
    for name, values in xs.items():
        if (values < 0).any():
            raise ProviderError(f"material '{material.name}': negative {name} in groups {np.where(values < 0)[0]}")
    return GroupResult(material, edges, xs, parts, weighting.metadata(), points_per_group)
