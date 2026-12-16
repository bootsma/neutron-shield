"""Element/nuclide symbol handling. Z, A and masses are derived here, never stored in inputs."""

import re
from functools import lru_cache

import openmc.data

_NUCLIDE_RE = re.compile(r"^([A-Z][a-z]?)(\d{1,3})(?:_m(\d))?$")

#: Avogadro's number times 1e-24 (converts g/cm3 / (g/mol) to atoms/(barn cm)).
N_A_BARN = openmc.data.AVOGADRO * 1e-24


def is_element(key: str) -> bool:
    return key in openmc.data.ATOMIC_NUMBER and key != "n"


def split_nuclide(name: str) -> tuple[str, int, int]:
    """'Am242_m1' -> ('Am', 242, 1). Raises ValueError if not a GNDS nuclide name."""
    m = _NUCLIDE_RE.match(name)
    if not m or not is_element(m.group(1)):
        raise ValueError(f"'{name}' is not a valid GNDS nuclide name (e.g. 'H1', 'B10', 'Am242_m1')")
    return m.group(1), int(m.group(2)), int(m.group(3) or 0)


def element_of(key: str) -> str:
    """Element symbol for an element or nuclide key."""
    return key if is_element(key) else split_nuclide(key)[0]


def validate_symbol(key: str) -> None:
    """Raise ValueError unless key is a known element (with natural abundance) or nuclide."""
    if is_element(key):
        if not natural_isotopes(key):
            raise ValueError(
                f"Element '{key}' has no naturally occurring isotopes; give explicit nuclides instead"
            )
        return
    symbol, a, _ = split_nuclide(key)
    if a < openmc.data.ATOMIC_NUMBER[symbol]:
        raise ValueError(f"Nuclide '{key}': mass number {a} is smaller than Z")
    try:
        openmc.data.atomic_mass(key)
    except KeyError:
        raise ValueError(f"Unknown nuclide '{key}' (not in the atomic mass evaluation)") from None


@lru_cache(maxsize=None)
def natural_isotopes(element: str) -> tuple[tuple[str, float], ...]:
    """Natural isotopic abundances (atom fractions); empty if the element has none."""
    try:
        return tuple(openmc.data.isotopes(element))
    except ValueError:
        return ()


def molar_mass(key: str) -> float:
    """g/mol: natural atomic weight for an element, nuclide mass for a nuclide."""
    if is_element(key):
        return openmc.data.atomic_weight(key)
    return openmc.data.atomic_mass(key)
