"""Unit conversion with one shared pint registry (lengths to cm, energies to eV)."""

from __future__ import annotations

import numpy as np
import pint

ureg = pint.UnitRegistry()

_TARGETS = {"length": "cm", "energy": "eV"}


def _convert(values, units: str, kind: str):
    target = _TARGETS[kind]
    try:
        unit = ureg.Unit(units)
    except (pint.errors.UndefinedUnitError, ValueError, TypeError, AttributeError) as e:
        raise ValueError(f"unknown unit {units!r}") from e
    if not unit.is_compatible_with(ureg.Unit(target)):
        raise ValueError(f"unit {units!r} is not a {kind} unit (dimension {unit.dimensionality})")
    factor = float(ureg.Quantity(1.0, unit).to(target).magnitude)
    return np.asarray(values, dtype=float) * factor


def to_cm(value: float, units: str) -> float:
    """Length `value` in `units` (e.g. "m", "mm", "inch") converted to cm."""
    return float(_convert(value, units, "length"))


def to_eV(values, units: str) -> np.ndarray:
    """Energies in `units` (e.g. "MeV", "keV", "J") converted to eV."""
    return _convert(values, units, "energy")
