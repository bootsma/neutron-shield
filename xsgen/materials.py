"""Material definitions: loading, validation and conversion to atom densities (design §3).

Inputs are stored as given; every normalization/conversion happens in
``Material.weight_fractions()`` and ``Material.atom_densities()``.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError, ValidationInfo, field_validator, model_validator
from ruamel.yaml import YAML

from xsgen.nuclides import N_A_BARN, element_of, is_element, molar_mass, natural_isotopes, split_nuclide, validate_symbol
from xsgen.tsl import TSL, TSL_REGISTRY

log = logging.getLogger(__name__)

DEFAULT_TEMPERATURE = 293.6  # K
DEFAULT_WEIGHT_TOLERANCE = 1e-3
DENSITY_UNITS = {"g/cm3": 1.0, "kg/m3": 1e-3}  # factor to g/cm3
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class MaterialError(ValueError):
    """Invalid material input."""


class ElementalDataSource(Protocol):
    """Anything that can say whether it holds data for a key (e.g. a CrossSectionProvider)."""

    def has(self, key: str) -> bool: ...


# --------------------------------------------------------------------------- formula


def parse_formula(formula: str) -> dict[str, float]:
    """Chemical formula -> element atom counts, e.g. 'Ca(OH)2' -> {Ca: 1, O: 2, H: 2}.

    Only element symbols are allowed (a digit after a symbol is always a count).
    """
    pos = 0

    def number() -> float:
        nonlocal pos
        m = re.compile(r"\d+(\.\d+)?").match(formula, pos)
        if not m:
            return 1.0
        pos = m.end()
        return float(m.group())

    def group() -> dict[str, float]:
        nonlocal pos
        counts: dict[str, float] = defaultdict(float)
        while pos < len(formula) and formula[pos] != ")":
            if formula[pos] == "(":
                pos += 1
                inner = group()
                if pos >= len(formula) or formula[pos] != ")":
                    raise MaterialError(f"Unbalanced parenthesis in formula '{formula}'")
                pos += 1
                mult = number()
                for k, v in inner.items():
                    counts[k] += v * mult
                continue
            m = re.compile(r"[A-Z][a-z]?").match(formula, pos)
            if not m:
                raise MaterialError(f"Cannot parse formula '{formula}' at position {pos}")
            symbol = m.group()
            if not is_element(symbol):
                raise MaterialError(f"Unknown element '{symbol}' in formula '{formula}'")
            pos = m.end()
            counts[symbol] += number()
        return counts

    result = group()
    if pos != len(formula) or not result:
        raise MaterialError(f"Cannot parse formula '{formula}'")
    return dict(result)


# --------------------------------------------------------------------------- models


class Density(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    units: str

    @field_validator("value")
    @classmethod
    def _positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"density must be > 0, got {v}")
        return v

    @field_validator("units")
    @classmethod
    def _known_units(cls, v: str) -> str:
        if v not in DENSITY_UNITS:
            raise ValueError(f"unknown density units '{v}'; allowed: {sorted(DENSITY_UNITS)}")
        return v

    @property
    def g_per_cm3(self) -> float:
        return self.value * DENSITY_UNITS[self.units]


class TSLAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tsl: TSL
    applies_to: str
    note: str | None = None


class Material(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    density: Density
    fraction_type: Literal["weight", "atom"] | None = None
    temperature: float = DEFAULT_TEMPERATURE
    composition: dict[str, float] | None = None
    formula: str | None = None
    impurities: dict[str, float] = {}
    thermal_scattering: list[TSLAssignment] = []
    source: str | None = None
    enrichment: Any = None  # reserved; rejected in v1 (use nuclide keys in `composition`)

    # ---------------------------------------------------------------- validation

    @field_validator("temperature")
    @classmethod
    def _positive_temperature(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"temperature must be > 0 K, got {v}")
        return v

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> Material:
        ctx = info.context or {}
        tol = ctx.get("weight_tolerance", DEFAULT_WEIGHT_TOLERANCE)

        if not _NAME_RE.match(self.name):
            raise ValueError(f"material name '{self.name}' may only contain letters, digits, '_', '-', '.'")
        if self.enrichment is not None:
            raise ValueError("'enrichment' is not supported in v1; list nuclides (e.g. B10, B11) in 'composition'")

        if (self.composition is None) == (self.formula is None):
            raise ValueError("give exactly one of 'composition' or 'formula'")
        if self.formula is not None:
            if self.fraction_type not in (None, "atom"):
                raise ValueError("'formula' is an atom-basis input; fraction_type must be 'atom' or omitted")
        elif self.fraction_type is None:
            raise ValueError("'fraction_type' (weight | atom) is required with 'composition'")

        main = self.main_composition()
        for label, fractions in (("composition", main), ("impurities", self.impurities)):
            for key, value in fractions.items():
                validate_symbol(key)
                if not value > 0:
                    raise ValueError(f"{label} value for '{key}' must be > 0, got {value}")
        if sum(self.impurities.values()) >= 1e6:
            raise ValueError("impurities sum to >= 1e6 ppm")

        _check_element_nuclide_clash(list(main) + list(self.impurities))

        if self.fraction_type == "weight":
            total = sum(main.values())
            if abs(total - 1.0) > tol:
                log.warning("material '%s': weight fractions sum to %.6g (tolerance %g); normalizing",
                            self.name, total, tol)

        self._validate_tsl()
        return self

    def _validate_tsl(self) -> None:
        keys = set(self.main_composition()) | set(self.impurities)
        elements_present = {element_of(k) for k in keys}
        covered: dict[str, TSL] = {}
        for a in self.thermal_scattering:
            info = TSL_REGISTRY[a.tsl]
            validate_symbol(a.applies_to)
            if element_of(a.applies_to) != info.element:
                raise ValueError(f"TSL '{a.tsl.value}' binds {info.binds}; cannot apply it to '{a.applies_to}'")
            if is_element(a.applies_to):
                if a.applies_to not in elements_present:
                    raise ValueError(f"TSL '{a.tsl.value}' applies_to '{a.applies_to}', which is not in the material")
                targets = info.binds
            else:
                if a.applies_to not in info.binds:
                    raise ValueError(f"TSL '{a.tsl.value}' binds {info.binds}, not '{a.applies_to}'")
                if a.applies_to not in keys and element_of(a.applies_to) not in keys:
                    raise ValueError(f"TSL '{a.tsl.value}' applies_to '{a.applies_to}', which is not in the material")
                targets = (a.applies_to,)
            for nuc in targets:
                if nuc in covered:
                    raise ValueError(f"nuclide '{nuc}' has two TSL assignments ({covered[nuc].value}, {a.tsl.value})")
                covered[nuc] = a.tsl

    # ---------------------------------------------------------------- conversions

    def main_composition(self) -> dict[str, float]:
        """Main composition as given (formula parsed to atom counts); not normalized."""
        if self.formula is not None:
            return parse_formula(self.formula)
        return dict(self.composition or {})

    @property
    def basis(self) -> Literal["weight", "atom"]:
        return "atom" if self.formula is not None else self.fraction_type  # type: ignore[return-value]

    def weight_fractions(self) -> dict[str, float]:
        """Final weight fractions per input key, including impurities; sums to 1 (assumption A5).

        1. Main composition -> weight fractions (from atom basis if needed), normalized to 1.
        2. Impurities: w_k = ppm_k * 1e-6.
        3. Main fractions scaled by (1 - sum w_k), impurities added (merged into existing keys).
        """
        main = self.main_composition()
        if self.basis == "atom":
            main = {k: a * molar_mass(k) for k, a in main.items()}
        total = sum(main.values())
        w_imp = {k: ppm * 1e-6 for k, ppm in self.impurities.items()}
        scale = 1.0 - sum(w_imp.values())
        result = {k: w / total * scale for k, w in main.items()}
        for k, w in w_imp.items():
            if k in result:
                log.info("material '%s': impurity '%s' added to existing composition entry", self.name, k)
            result[k] = result.get(k, 0.0) + w
        return result

    def atom_densities(self, provider: ElementalDataSource | None = None) -> dict[str, float]:
        """Atom densities in atoms/(barn cm).

        Element keys are expanded to natural isotopes unless ``provider.has(element)``
        (the provider holds elemental data). Call once per provider when providers differ.
        """
        rho = self.density.g_per_cm3
        result: dict[str, float] = {}
        for key, w in self.weight_fractions().items():
            n = rho * w * N_A_BARN / molar_mass(key)
            if is_element(key) and not (provider is not None and provider.has(key)):
                for nuc, abundance in natural_isotopes(key):
                    result[nuc] = result.get(nuc, 0.0) + n * abundance
            else:
                result[key] = result.get(key, 0.0) + n
        return result

    def available_atom_densities(self, provider: ElementalDataSource) -> tuple[dict[str, float], list[str]]:
        """Atom densities restricted to what ``provider`` has (options.missing_nuclide_data: drop).

        A natural element whose isotopes the provider only partly has keeps its atom density,
        shared among the isotopes present in proportion to their natural abundances
        (renormalized). An explicit nuclide, or an element with none of its isotopes in the
        provider, is dropped. Returns (densities, one note per adjustment).
        """
        rho = self.density.g_per_cm3
        result: dict[str, float] = {}
        notes: list[str] = []
        for key, w in self.weight_fractions().items():
            n = rho * w * N_A_BARN / molar_mass(key)
            if provider.has(key):
                result[key] = result.get(key, 0.0) + n
                continue
            if not is_element(key):
                notes.append(f"dropped {key} (weight fraction {w:.4g}): no data")
                continue
            isotopes = natural_isotopes(key)
            present = [(nuc, a) for nuc, a in isotopes if provider.has(nuc)]
            if not present:
                notes.append(f"dropped {key} (weight fraction {w:.4g}): no data for any of its isotopes")
                continue
            kept = sum(a for _, a in present)
            if kept < 1.0 - 1e-9:
                missing = [nuc for nuc, _ in isotopes if not provider.has(nuc)]
                notes.append(f"{key}: no data for {', '.join(missing)} (natural atom fraction {1 - kept:.3g}); "
                             f"{key} atoms shared among {', '.join(nuc for nuc, _ in present)}")
            for nuc, a in present:
                result[nuc] = result.get(nuc, 0.0) + n * a / kept
        return result, notes

    def atom_fractions(self, provider: ElementalDataSource | None = None) -> dict[str, float]:
        n = self.atom_densities(provider)
        total = sum(n.values())
        return {k: v / total for k, v in n.items()}

    def tsl_bindings(self, keys: list[str] | set[str] | dict[str, Any]) -> dict[str, TSL]:
        """Map each nuclide key (as returned by atom_densities) to its TSL; others are free gas."""
        result: dict[str, TSL] = {}
        for a in self.thermal_scattering:
            binds = TSL_REGISTRY[a.tsl].binds if is_element(a.applies_to) else (a.applies_to,)
            for key in keys:
                if key in binds:
                    result[key] = a.tsl
                elif is_element(key) and key == element_of(a.applies_to):
                    raise MaterialError(
                        f"material '{self.name}': TSL '{a.tsl.value}' needs isotopic data but '{key}' is elemental"
                    )
        return result


def _check_element_nuclide_clash(keys: list[str]) -> None:
    elements = {k for k in keys if is_element(k)}
    for k in keys:
        if not is_element(k) and split_nuclide(k)[0] in elements:
            raise ValueError(f"'{split_nuclide(k)[0]}' is given both as an element and as nuclide '{k}'")


# --------------------------------------------------------------------------- loading


def _read_mapping(path: Path) -> Any:
    text = path.read_text()
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return YAML(typ="safe", pure=True).load(text)  # YAML 1.2: 'No' stays a string


def load_materials(path: str | Path, weight_tolerance: float = DEFAULT_WEIGHT_TOLERANCE) -> dict[str, Material]:
    """Load and validate a materials YAML/JSON file. Raises MaterialError on any problem."""
    path = Path(path)
    data = _read_mapping(path)
    if not isinstance(data, dict) or set(data) != {"materials"} or not isinstance(data["materials"], dict):
        raise MaterialError(f"{path}: top level must be a mapping with the single key 'materials'")
    materials = {}
    for name, spec in data["materials"].items():
        if not isinstance(spec, dict):
            raise MaterialError(f"{path}: material '{name}' must be a mapping")
        if "name" in spec:
            raise MaterialError(f"{path}: material '{name}': the name is the mapping key, do not set 'name'")
        try:
            materials[str(name)] = Material.model_validate(
                {**spec, "name": str(name)}, context={"weight_tolerance": weight_tolerance}
            )
        except ValidationError as e:
            raise MaterialError(f"{path}: material '{name}': {e}") from None
    return materials
