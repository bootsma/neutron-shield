"""Cross-section provider interface and registry (design §6)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

from xsgen.reactions import Reaction
from xsgen.tsl import TSL


class ProviderError(RuntimeError):
    """A provider cannot supply the requested data."""


_REGISTRY: dict[str, type[CrossSectionProvider]] = {}


def register(type_name: str) -> Callable[[type[CrossSectionProvider]], type[CrossSectionProvider]]:
    """Class decorator: make a provider constructible by its short ``type`` name."""

    def decorator(cls: type[CrossSectionProvider]) -> type[CrossSectionProvider]:
        if type_name in _REGISTRY and _REGISTRY[type_name] is not cls:
            raise ValueError(f"provider type '{type_name}' already registered")
        _REGISTRY[type_name] = cls
        cls.type_name = type_name
        return cls

    return decorator


def registered_types() -> list[str]:
    _import_builtin_providers()
    return sorted(_REGISTRY)


def build_provider(name: str, type: str, energy_range: tuple[float, float], params: dict[str, Any]) -> CrossSectionProvider:
    """Construct a registered provider. Only registered classes can be built (no import paths)."""
    _import_builtin_providers()
    if type not in _REGISTRY:
        raise ProviderError(f"unknown provider type '{type}' for provider '{name}'; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[type](name, energy_range, **params)


def _import_builtin_providers() -> None:
    # Importing the modules runs their @register decorators.
    from xsgen.providers import openmc_hdf5  # noqa: F401


class CrossSectionProvider(ABC):
    """One nuclear data source covering the half-open energy range [emin, emax) in eV.

    ``micro`` accepts energies in the closed range [emin, emax]; the composite
    provider is responsible for routing each energy to exactly one provider.
    """

    type_name: str = ""

    def __init__(self, name: str, energy_range: tuple[float, float], **params: Any):
        emin, emax = (float(e) for e in energy_range)
        if not 0 < emin < emax:
            raise ProviderError(f"provider '{name}': energy_range must satisfy 0 < emin < emax, got {energy_range}")
        self.name = name
        self.emin = emin
        self.emax = emax

    @property
    def energy_range(self) -> tuple[float, float]:
        return (self.emin, self.emax)

    def _check_energies(self, energy: np.ndarray) -> np.ndarray:
        energy = np.asarray(energy, dtype=float)
        if energy.size and (energy.min() < self.emin or energy.max() > self.emax):
            raise ProviderError(
                f"provider '{self.name}': energies [{energy.min():.4g}, {energy.max():.4g}] eV "
                f"outside its range [{self.emin:.4g}, {self.emax:.4g}] eV"
            )
        return energy

    # ---------------------------------------------------------------- required

    @abstractmethod
    def has(self, key: str) -> bool:
        """True if the provider holds data for this nuclide or element key."""

    @abstractmethod
    def supported_reactions(self) -> set[Reaction]: ...

    @abstractmethod
    def micro(
        self,
        key: str,
        reaction: Reaction,
        energy: np.ndarray,
        temperature: float = 293.6,
        tsl: TSL | None = None,
    ) -> np.ndarray:
        """Microscopic cross section in barns at the given energies (eV).

        With ``tsl``, thermal scattering replaces free-atom elastic below the
        table's upper energy, and TOTAL is rebuilt consistently.
        """

    @abstractmethod
    def has_tsl(self, tsl: TSL) -> bool: ...

    def metadata(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type_name, "energy_range_eV": list(self.energy_range)}

    def energy_grid(self, key: str, temperature: float = 293.6, tsl: TSL | None = None) -> np.ndarray:
        """Native pointwise energy grid (eV) within the provider range, for exact group collapse (§7.1)."""
        raise NotImplementedError

    # ---------------------------------------------------------------- transfer data (§7.4, later steps)

    def mu_bar(self, key: str, energy: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def neutron_reactions(self, key: str) -> list[int]:
        raise NotImplementedError

    def neutron_emission(self, key: str, mt: int) -> Any:
        raise NotImplementedError

    def thermal_data(self, key: str, tsl: TSL, temperature: float) -> Any:
        raise NotImplementedError
