"""Provider for OpenMC HDF5 libraries (e.g. ENDF/B-VIII.0 from openmc.org/data)."""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import openmc
import openmc.data

from xsgen.paths import PathConfigError, expand_path
from xsgen.providers.base import CrossSectionProvider, ProviderError, register
from xsgen.reactions import REACTION_MT, Reaction
from xsgen.tsl import TSL, TSL_REGISTRY

log = logging.getLogger(__name__)

#: Canonical TSL name -> OpenMC library name.
OPENMC_TSL: dict[TSL, str] = {
    TSL.H_IN_H2O: "c_H_in_H2O",
    # TSL.O_IN_H2O: ENDF/B-VIII.0 has no liquid-water oxygen table (only c_O_in_D2O, c_O_in_H2O_solid)
    TSL.H_IN_CH2: "c_H_in_CH2",
    TSL.D_IN_D2O: "c_D_in_D2O",
    TSL.GRAPHITE: "c_Graphite",
    TSL.BE_METAL: "c_Be",
    TSL.H_IN_ZRH: "c_H_in_ZrH",
    TSL.ZR_IN_ZRH: "c_Zr_in_ZrH",
}


def _nearest_temperature(kTs: list[float], labels: list[str], temperature: float) -> tuple[str, float]:
    """Pick the tabulated temperature nearest to the request (A10). Returns (label, kelvin)."""
    kelvin = np.array(kTs) / openmc.data.K_BOLTZMANN
    i = int(np.argmin(np.abs(kelvin - temperature)))
    return labels[i], float(kelvin[i])


def _lin_lin(x: np.ndarray, y: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """Lin-lin interpolation, zero outside the tabulated range (below threshold)."""
    return np.interp(energy, x, y, left=0.0, right=0.0)


@register("openmc_hdf5")
class OpenMCHDF5Provider(CrossSectionProvider):
    """Reads an OpenMC ``cross_sections.xml`` library.

    params:
        cross_sections_xml: path ('~' and $VARS expanded); defaults to $OPENMC_CROSS_SECTIONS
        temperature_interp: 'nearest' (only option in v1)
    """

    def __init__(self, name, energy_range, cross_sections_xml: str | None = None, temperature_interp: str = "nearest"):
        super().__init__(name, energy_range)
        if temperature_interp != "nearest":
            raise ProviderError(f"provider '{name}': temperature_interp '{temperature_interp}' not supported in v1")
        raw = cross_sections_xml or os.environ.get("OPENMC_CROSS_SECTIONS")
        if not raw:
            raise ProviderError(f"provider '{name}': set params.cross_sections_xml or $OPENMC_CROSS_SECTIONS")
        try:
            self.xml = expand_path(raw)
        except PathConfigError as e:
            raise ProviderError(f"provider '{name}': {e}") from None
        if not self.xml.is_file():
            raise ProviderError(f"provider '{name}': cross_sections.xml not found at {self.xml}")

        library = openmc.data.DataLibrary.from_xml(self.xml)
        self._neutron: dict[str, Path] = {}
        self._thermal: dict[str, Path] = {}
        for lib in library.libraries:
            target = {"neutron": self._neutron, "thermal": self._thermal}.get(lib["type"])
            if target is not None:
                for material in lib["materials"]:
                    target[material] = Path(lib["path"])
        self._used_temperatures: dict[str, float] = {}
        self._files_used: dict[str, str] = {}  # data name -> HDF5 file (for provenance)

    # ---------------------------------------------------------------- loading (lazy, cached)

    @lru_cache(maxsize=None)
    def _nuclide(self, key: str) -> openmc.data.IncidentNeutron:
        if key not in self._neutron:
            raise ProviderError(f"provider '{self.name}': no neutron data for '{key}'")
        self._files_used[key] = str(self._neutron[key])
        return openmc.data.IncidentNeutron.from_hdf5(self._neutron[key])

    @lru_cache(maxsize=None)
    def _thermal_table(self, tsl: TSL) -> openmc.data.ThermalScattering:
        lib_name = OPENMC_TSL.get(tsl)
        if lib_name is None or lib_name not in self._thermal:
            raise ProviderError(f"provider '{self.name}': no thermal scattering table '{lib_name}' ({tsl.value})")
        self._files_used[lib_name] = str(self._thermal[lib_name])
        table = openmc.data.ThermalScattering.from_hdf5(self._thermal[lib_name])
        expected = set(TSL_REGISTRY[tsl].binds)
        isotopic = {n for n in table.nuclides if not re.fullmatch(r"[A-Z][a-z]?0", n)}  # skip legacy C0, Be0, Zr0
        if isotopic != expected:
            raise ProviderError(
                f"provider '{self.name}': table '{lib_name}' binds {sorted(table.nuclides)}, "
                f"registry expects {sorted(expected)}; update TSL_REGISTRY"
            )
        return table

    def nuclide_data(self, key: str) -> openmc.data.IncidentNeutron:
        """Raw OpenMC data for a nuclide (used by the transfer engine and law inventory)."""
        return self._nuclide(key)

    def thermal_table(self, tsl: TSL) -> openmc.data.ThermalScattering:
        return self._thermal_table(tsl)

    def _temperature(self, data, temperature: float) -> str:
        label, kelvin = _nearest_temperature(data.kTs, data.temperatures, temperature)
        tag = f"{data.name}@{temperature}"
        if tag not in self._used_temperatures:
            log.info("provider '%s': %s at %.1f K uses tabulated %.1f K", self.name, data.name, temperature, kelvin)
        self._used_temperatures[tag] = kelvin
        return label

    # ---------------------------------------------------------------- interface

    def has(self, key: str) -> bool:
        return key in self._neutron

    def has_tsl(self, tsl: TSL) -> bool:
        return OPENMC_TSL.get(tsl) in self._thermal

    def supported_reactions(self) -> set[Reaction]:
        return set(Reaction)

    @staticmethod
    def _no_neutron_mts(data: openmc.data.IncidentNeutron) -> list[int]:
        """Non-redundant reactions without an outgoing neutron (their sum is ~MT101 below 20 MeV)."""
        return [mt for mt, rx in sorted(data.reactions.items())
                if mt != 2 and not rx.redundant and not any(p.particle == "neutron" for p in rx.products)]

    def _free_xs(self, key: str, mt: int | None, energy: np.ndarray, temperature: float) -> np.ndarray:
        data = self._nuclide(key)
        t = self._temperature(data, temperature)
        grid = data.energy[t]
        if mt is None:
            mts = self._no_neutron_mts(data)
        else:
            mts = [mt] if mt in data.reactions else data.get_reaction_components(mt)
        result = np.zeros_like(energy)
        for m in mts:
            xs = data.reactions[m].xs[t]
            if list(xs.interpolation) != [2]:
                raise ProviderError(f"{key} MT{m}: non lin-lin interpolation {list(xs.interpolation)} not supported")
            result += _lin_lin(xs.x, xs.y, energy)
        if energy.size and energy.max() > grid[-1] * (1 + 1e-12):
            raise ProviderError(f"provider '{self.name}': {key} data end at {grid[-1]:.4g} eV")
        return result

    def _tsl_scatter(self, key: str, tsl: TSL, energy: np.ndarray, temperature: float) -> tuple[np.ndarray, float]:
        """Bound thermal scattering xs (elastic + inelastic) and the table's upper energy."""
        table = self._thermal_table(tsl)
        if key not in table.nuclides:
            raise ProviderError(f"TSL '{tsl.value}' does not apply to '{key}' (binds {table.nuclides})")
        t = self._temperature(table, temperature)
        xs = np.asarray(table.inelastic.xs[t](energy), dtype=float)
        if table.elastic is not None:
            xs = xs + np.asarray(table.elastic.xs[t](energy), dtype=float)
        return xs, float(table.energy_max)

    def micro(self, key, reaction, energy, temperature=293.6, tsl=None):
        energy = self._check_energies(energy)
        mt = REACTION_MT.get(reaction)  # None: NO_NEUTRON_OUT
        if reaction is Reaction.NONELASTIC:
            # total - elastic rather than the stored MT3: some processed JENDL/HE files carry an
            # MT3 that disagrees with MT1 - MT2 just above 20 MeV (Si28: 0 at 20 MeV, ramp to 22 MeV)
            return np.maximum(self._free_xs(key, 1, energy, temperature)
                              - self._free_xs(key, 2, energy, temperature), 0.0)
        xs = self._free_xs(key, mt, energy, temperature)
        if tsl is None or reaction not in (Reaction.ELASTIC, Reaction.TOTAL):
            return xs
        bound, e_max = self._tsl_scatter(key, tsl, energy, temperature)
        below = energy < e_max
        if reaction is Reaction.ELASTIC:
            xs[below] = bound[below]
        else:  # TOTAL: bound scattering + (free total - free elastic)
            elastic = self._free_xs(key, 2, energy, temperature)
            xs[below] = bound[below] + xs[below] - elastic[below]
        return xs

    def energy_grid(self, key, temperature=293.6, tsl=None):
        data = self._nuclide(key)
        grid = data.energy[self._temperature(data, temperature)]
        if tsl is not None:
            table = self._thermal_table(tsl)
            t = self._temperature(table, temperature)
            extra = [getattr(table.inelastic.xs[t], "x", np.array([]))]
            if table.elastic is not None:
                el = table.elastic.xs[t]
                extra.append(getattr(el, "bragg_edges", getattr(el, "x", np.array([]))))
            grid = np.union1d(grid, np.concatenate(extra))
        return grid[(grid >= self.emin) & (grid <= self.emax)]

    def transfer_source(self, key, temperature=293.6, tsl=None):
        from xsgen.transfer.matrix import TransferSource

        data = self._nuclide(key)
        label = self._temperature(data, temperature)
        kT = float(data.kTs[data.temperatures.index(label)])
        src = TransferSource(key=key, data=data, label=label, kT=kT)
        if tsl is not None:
            table = self._thermal_table(tsl)
            if key not in table.nuclides:
                raise ProviderError(f"TSL '{tsl.value}' does not apply to '{key}' (binds {table.nuclides})")
            src.tsl, src.table, src.table_label = tsl, table, self._temperature(table, temperature)
        return src

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "cross_sections_xml": str(self.xml),
            "openmc_version": openmc.__version__,
            "temperatures_used_K": dict(self._used_temperatures),
            "data_files": dict(sorted(self._files_used.items())),
        }
