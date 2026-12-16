"""Composite provider: routes each energy to the provider covering it (design §5, A8)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from xsgen.providers.base import CrossSectionProvider, ProviderError
from xsgen.reactions import Reaction
from xsgen.tsl import TSL

log = logging.getLogger(__name__)


class CompositeProvider:
    """Providers with contiguous, non-overlapping half-open ranges [emin, emax).

    An energy exactly on a boundary goes to the upper provider; the overall
    top energy goes to the last provider. Each boundary is a hard switch.
    """

    def __init__(self, providers: list[CrossSectionProvider], missing_nuclide_data: str = "error"):
        self.missing_nuclide_data = missing_nuclide_data
        if not providers:
            raise ProviderError("CompositeProvider needs at least one provider")
        self.providers = sorted(providers, key=lambda p: p.emin)
        for lo, hi in zip(self.providers, self.providers[1:]):
            if hi.emin < lo.emax:
                raise ProviderError(
                    f"providers '{lo.name}' [{lo.emin:.4g}, {lo.emax:.4g}) and '{hi.name}' "
                    f"[{hi.emin:.4g}, {hi.emax:.4g}) overlap"
                )
            if hi.emin > lo.emax:
                raise ProviderError(
                    f"gap between providers '{lo.name}' (ends {lo.emax:.4g} eV) and '{hi.name}' "
                    f"(starts {hi.emin:.4g} eV)"
                )

    @property
    def emin(self) -> float:
        return self.providers[0].emin

    @property
    def emax(self) -> float:
        return self.providers[-1].emax

    def boundaries(self) -> list[float]:
        """Internal library boundaries (eV); these must be group edges (§7.3)."""
        return [p.emin for p in self.providers[1:]]

    def check_coverage(self, emin: float, emax: float) -> None:
        if emin < self.emin or emax > self.emax:
            raise ProviderError(
                f"requested range [{emin:.4g}, {emax:.4g}] eV not covered by providers "
                f"[{self.emin:.4g}, {self.emax:.4g}] eV"
            )
        for b in self.boundaries():
            if emin < b < emax:
                log.info("hard library switch at %.4g eV", b)

    def providers_for(self, emin: float, emax: float) -> list[CrossSectionProvider]:
        """Providers whose range intersects [emin, emax]."""
        self.check_coverage(emin, emax)
        return [p for p in self.providers if p.emin < emax and p.emax > emin]

    def route(self, energy: np.ndarray) -> list[tuple[CrossSectionProvider, np.ndarray]]:
        """Split energies into (provider, boolean mask) pairs; each energy goes to exactly one provider."""
        energy = np.asarray(energy, dtype=float)
        if energy.size and (energy.min() < self.emin or energy.max() > self.emax):
            raise ProviderError(
                f"energies [{energy.min():.4g}, {energy.max():.4g}] eV outside provider coverage "
                f"[{self.emin:.4g}, {self.emax:.4g}] eV"
            )
        result = []
        for i, p in enumerate(self.providers):
            last = i == len(self.providers) - 1
            mask = (energy >= p.emin) & ((energy <= p.emax) if last else (energy < p.emax))
            if mask.any():
                result.append((p, mask))
        return result

    def micro(
        self,
        key: str,
        reaction: Reaction,
        energy: np.ndarray,
        temperature: float = 293.6,
        tsl: TSL | None = None,
    ) -> np.ndarray:
        energy = np.asarray(energy, dtype=float)
        out = np.empty_like(energy)
        for p, mask in self.route(energy):
            if not p.has(key):
                raise ProviderError(f"provider '{p.name}' [{p.emin:.4g}, {p.emax:.4g}) eV has no data for '{key}'")
            if reaction not in p.supported_reactions():
                raise ProviderError(f"provider '{p.name}' does not support reaction '{reaction.value}'")
            out[mask] = p.micro(key, reaction, energy[mask], temperature, tsl)
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "providers": [p.metadata() for p in self.providers],
            "boundaries_eV": self.boundaries(),
            "boundary_blend": "none",
            "missing_nuclide_data": self.missing_nuclide_data,
        }
