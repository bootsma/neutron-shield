"""Inventory of the secondary-neutron distribution laws a set of nuclides uses (design §7.4, step 5).

The transfer engine only implements laws that actually occur; this module
finds them. Laws are labelled with ACE law numbers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import openmc.data as d

#: openmc.data class -> (ACE law, short description). Order matters: subclasses first.
ENERGY_LAWS: list[tuple[type, int, str]] = [
    (d.DiscretePhoton, 2, "discrete photon"),
    (d.LevelInelastic, 3, "level inelastic (two-body)"),
    (d.ContinuousTabular, 4, "continuous tabular"),
    (d.GeneralEvaporation, 5, "general evaporation"),
    (d.MaxwellEnergy, 7, "Maxwell"),
    (d.Evaporation, 9, "evaporation"),
    (d.WattEnergy, 11, "Watt"),
    (d.MadlandNix, 12, "Madland-Nix"),
]
ANGLE_ENERGY_LAWS: list[tuple[type, int, str]] = [
    (d.KalbachMann, 44, "Kalbach-Mann"),
    (d.CorrelatedAngleEnergy, 61, "correlated angle-energy"),
    (d.NBodyPhaseSpace, 66, "N-body phase space"),
    (d.LaboratoryAngleEnergy, 67, "laboratory angle-energy"),
]
#: Pseudo-law for elastic scattering (angle only; energy from two-body kinematics).
ELASTIC_LAW = 0
FISSION_MTS = {18, 19, 20, 21, 38}


@dataclass(frozen=True)
class LawEntry:
    nuclide: str
    mt: int
    law: int
    description: str
    frame: str           # "cm" or "lab"
    angle: str           # angular representation for uncorrelated laws
    yield_: str          # neutron multiplicity summary
    applicability: str   # "1" if the law is the only one, otherwise "tabulated"
    fission: bool


def _angle_repr(angle) -> str:
    if angle is None:
        return "none"
    kinds = {type(mu).__name__ for mu in getattr(angle, "mu", [])}
    return "+".join(sorted(kinds)) if kinds else "isotropic"


def _yield_repr(y) -> str:
    if isinstance(y, d.Polynomial) and len(y.coef) == 1:
        return f"{y.coef[0]:g}"
    return type(y).__name__


def classify(dist) -> tuple[int, str, str]:
    """(law, description, angle repr) for one product distribution."""
    if isinstance(dist, d.UncorrelatedAngleEnergy):
        angle = _angle_repr(dist.angle)
        if dist.energy is None:
            return ELASTIC_LAW, "two-body elastic (angle only)", angle
        for cls, law, desc in ENERGY_LAWS:
            if isinstance(dist.energy, cls):
                return law, desc, angle
        return -1, f"unknown energy law {type(dist.energy).__name__}", angle
    for cls, law, desc in ANGLE_ENERGY_LAWS:
        if isinstance(dist, cls):
            return law, desc, "correlated"
    return -1, f"unknown distribution {type(dist).__name__}", ""


def nuclide_inventory(data: d.IncidentNeutron) -> list[LawEntry]:
    """One entry per (reaction, neutron-product distribution) of a nuclide."""
    entries = []
    for mt, rx in sorted(data.reactions.items()):
        if rx.redundant:
            continue
        for product in rx.products:
            if product.particle != "neutron":
                continue
            n = len(product.distribution)
            for dist in product.distribution:
                law, desc, angle = classify(dist)
                entries.append(LawEntry(
                    nuclide=data.name, mt=mt, law=law, description=desc,
                    frame="cm" if rx.center_of_mass else "lab", angle=angle,
                    yield_=_yield_repr(product.yield_),
                    applicability="1" if n == 1 else "tabulated",
                    fission=mt in FISSION_MTS,
                ))
    return entries


def thermal_inventory(table: d.ThermalScattering) -> list[dict]:
    """Distribution types of a thermal scattering table at its first temperature."""
    rows = []
    for kind in ("elastic", "inelastic"):
        part = getattr(table, kind)
        if part is None:
            continue
        t = next(iter(part.distribution)) if isinstance(part.distribution, dict) else None
        dist = part.distribution[t] if t else part.distribution
        rows.append({"table": table.name, "part": kind, "distribution": type(dist).__name__,
                     "xs": type(part.xs[t] if t else part.xs).__name__, "nuclides": list(table.nuclides)})
    return rows


def summarize(entries: list[LawEntry]) -> list[dict]:
    """Group entries by (law, frame): counts and example (nuclide, MT) pairs."""
    groups: dict[tuple, list[LawEntry]] = {}
    for e in entries:
        groups.setdefault((e.law, e.description, e.frame), []).append(e)
    rows = []
    for (law, desc, frame), items in sorted(groups.items()):
        rows.append({
            "law": law, "description": desc, "frame": frame, "count": len(items),
            "mts": sorted({e.mt for e in items}),
            "nuclides": sorted({e.nuclide for e in items}),
        })
    return rows


def to_rows(entries: list[LawEntry]) -> list[dict]:
    return [asdict(e) for e in entries]
