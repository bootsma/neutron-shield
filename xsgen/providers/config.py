"""Loading of data_sources.yaml (design §5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError, field_validator
from ruamel.yaml import YAML

from xsgen.paths import PathConfigError, expand_path, is_path_param
from xsgen.providers.base import ProviderError


class ProviderSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    type: str
    energy_range: tuple[float, float]
    params: dict[str, Any] = {}

    @field_validator("energy_range")
    @classmethod
    def _ordered(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not 0 < v[0] < v[1]:
            raise ValueError(f"energy_range must satisfy 0 < emin < emax, got {list(v)}")
        return v


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    allow_free_gas_fallback: bool = False
    boundary_blend: Literal["none"] = "none"  # v1: hard switch only (A8)
    # What to do when a provider covering part of the requested range lacks a nuclide a
    # material needs (e.g. JENDL/HE-2007 above 20 MeV has no H2, O17, O18, B, Eu):
    #   error: stop before any computation, listing every missing nuclide (default).
    #   drop:  in that provider's range only, share a natural element among the isotopes the
    #          provider has (renormalized abundances) and drop explicit nuclides / elements it
    #          has no isotope of. Every adjustment is recorded in the HDF5 and REPORT.md.
    missing_nuclide_data: Literal["error", "drop"] = "error"


class DataSources(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    providers: list[ProviderSpec]
    options: Options = Options()
    _base_dir: Path | None = PrivateAttr(default=None)  # directory of the file it was loaded from

    @field_validator("providers")
    @classmethod
    def _unique_names(cls, v: list[ProviderSpec]) -> list[ProviderSpec]:
        if not v:
            raise ValueError("at least one provider is required")
        names = [p.name for p in v]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate provider names: {sorted(dupes)}")
        return v

    def build(self):
        """Construct every provider and wrap them in a CompositeProvider."""
        from xsgen.providers.base import build_provider
        from xsgen.providers.composite import CompositeProvider

        providers = [build_provider(p.name, p.type, p.energy_range, self.resolved_params(p)) for p in self.providers]
        return CompositeProvider(providers, missing_nuclide_data=self.options.missing_nuclide_data)

    def resolved_params(self, spec: ProviderSpec) -> dict[str, Any]:
        """Params with path-like values expanded (${VAR:-default}, ~) and made absolute
        relative to the data_sources file, so data can live anywhere (e.g. a network share)."""
        out = dict(spec.params)
        for key, value in spec.params.items():
            if isinstance(value, str) and is_path_param(key):
                try:
                    out[key] = str(expand_path(value, self._base_dir))
                except PathConfigError as e:
                    raise ProviderError(f"provider '{spec.name}', params.{key}: {e}") from None
        return out


def load_data_sources(path: str | Path) -> DataSources:
    path = Path(path)
    text = path.read_text()
    data = json.loads(text) if path.suffix.lower() == ".json" else YAML(typ="safe", pure=True).load(text)
    try:
        ds = DataSources.model_validate(data)
    except ValidationError as e:
        raise ProviderError(f"{path}: {e}") from None
    ds._base_dir = path.resolve().parent
    return ds
