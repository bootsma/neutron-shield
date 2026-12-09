"""Loading of data_sources.yaml (design §5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from ruamel.yaml import YAML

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


class DataSources(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    providers: list[ProviderSpec]
    options: Options = Options()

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

        providers = [build_provider(p.name, p.type, p.energy_range, p.params) for p in self.providers]
        return CompositeProvider(providers)


def load_data_sources(path: str | Path) -> DataSources:
    path = Path(path)
    text = path.read_text()
    data = json.loads(text) if path.suffix.lower() == ".json" else YAML(typ="safe", pure=True).load(text)
    try:
        return DataSources.model_validate(data)
    except ValidationError as e:
        raise ProviderError(f"{path}: {e}") from None
