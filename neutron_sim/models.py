"""Input models for simulation.yaml (pydantic: PascalCase models, snake_case fields, extra="forbid").

Only self-contained checks live here (types, lengths, ordering, signs, units). Checks that need
the cross-section files (group range, material existence) are in `load.py`.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .units import to_cm, to_eV


class Source(BaseModel):
    """Isotropic point source at the centre of an optional void cavity of radius `radius`.

    Exactly one of `energy_edges` (N+1 bin edges) or `energies` (N discrete lines).
    `spectrum` (N) is the intensity per bin or line (not per eV), in the source's own units
    (per source neutron if it sums to 1, n/s if given in n/s).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    energy_units: str
    energy_edges: list[float] | None = None
    energies: list[float] | None = None
    spectrum: list[float] = Field(min_length=1)
    radius: float = Field(default=0.0, ge=0.0)
    radius_units: str = "cm"
    within_bin: Literal["lethargy", "energy"] = "lethargy"

    @model_validator(mode="after")
    def _check(self) -> Source:
        errors: list[str] = []
        if (self.energy_edges is None) == (self.energies is None):
            errors.append("give exactly one of 'energy_edges' (bins) or 'energies' (lines)")
        spec = np.asarray(self.spectrum, dtype=float)
        if not np.all(np.isfinite(spec)):
            errors.append("spectrum: all values must be finite")
        elif np.any(spec < 0):
            errors.append("spectrum: values must be >= 0")
        elif spec.sum() <= 0:
            errors.append("spectrum: sum must be > 0")
        try:
            to_eV(1.0, self.energy_units)
        except ValueError as e:
            errors.append(f"energy_units: {e}")
        try:
            to_cm(1.0, self.radius_units)
        except ValueError as e:
            errors.append(f"radius_units: {e}")
        for key, expected in (("energy_edges", len(spec) + 1), ("energies", len(spec))):
            vals = getattr(self, key)
            if vals is None:
                continue
            arr = np.asarray(vals, dtype=float)
            if len(arr) != expected:
                errors.append(f"{key}: expected {expected} values for {len(spec)} spectrum entries, got {len(arr)}")
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
                errors.append(f"{key}: energies must be finite and > 0")
            elif np.any(np.diff(arr) <= 0):
                errors.append(f"{key}: must be strictly increasing")
        if errors:
            raise ValueError("; ".join(errors))
        return self

    @property
    def edges_eV(self) -> np.ndarray | None:
        return None if self.energy_edges is None else to_eV(self.energy_edges, self.energy_units)

    @property
    def energies_eV(self) -> np.ndarray | None:
        return None if self.energies is None else to_eV(self.energies, self.energy_units)

    @property
    def radius_cm(self) -> float:
        return to_cm(self.radius, self.radius_units)

    @property
    def intensity(self) -> np.ndarray:
        return np.asarray(self.spectrum, dtype=float)


class Layer(BaseModel):
    """One spherical shell; `name` is the material file `<data_dir>/<name>.h5`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    thickness: float = Field(gt=0.0)
    units: str
    cells: int | None = Field(default=None, ge=1)

    @field_validator("name")
    @classmethod
    def _plain_name(cls, v: str) -> str:
        if any(c in v for c in "/\\") or v in (".", ".."):
            raise ValueError(f"material name {v!r} must be a plain file stem (no path separators)")
        return v

    @model_validator(mode="after")
    def _check_units(self) -> Layer:
        try:
            to_cm(1.0, self.units)
        except ValueError as e:
            raise ValueError(f"units: {e}") from None
        return self

    @property
    def thickness_cm(self) -> float:
        return to_cm(self.thickness, self.units)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    angular_order: int = Field(default=16, ge=2, le=128)
    transport_correction: bool = True
    max_cell_optical_thickness: float = Field(default=1.0, gt=0.0)
    tolerance: float = Field(default=1.0e-8, gt=0.0, lt=1.0)

    @field_validator("angular_order")
    @classmethod
    def _even(cls, v: int) -> int:
        if v % 2:
            raise ValueError(f"angular_order must be even (Gauss-Legendre S_N), got {v}")
        return v


class Simulation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Source
    geometry: list[Layer] = Field(min_length=1)
    settings: Settings = Settings()

    @property
    def outer_radii_cm(self) -> np.ndarray:
        """Outer radius of each layer (cm), starting from the source cavity radius."""
        return self.source.radius_cm + np.cumsum([layer.thickness_cm for layer in self.geometry])


class RestartFile(BaseModel):
    """A file referenced as `source: <file>`: a `source` block plus optional free-form metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Source
    metadata: dict | None = None
