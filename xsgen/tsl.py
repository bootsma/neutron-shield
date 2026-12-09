"""Canonical thermal-scattering-law (S(alpha,beta)) names (design §4).

Names follow ENDF/B-VIII.0. Each provider keeps its own translation map from
these canonical names to its library identifiers.
"""

from dataclasses import dataclass
from enum import Enum


class TSL(str, Enum):
    H_IN_H2O = "H_in_H2O"
    O_IN_H2O = "O_in_H2O"
    H_IN_CH2 = "H_in_CH2"
    D_IN_D2O = "D_in_D2O"
    GRAPHITE = "Graphite"
    BE_METAL = "Be"
    H_IN_ZRH = "H_in_ZrH"
    ZR_IN_ZRH = "Zr_in_ZrH"


@dataclass(frozen=True)
class TSLInfo:
    binds: tuple[str, ...]  # nuclides the table applies to (GNDS names)
    description: str

    @property
    def element(self) -> str:
        """Element symbol shared by all bound nuclides."""
        from xsgen.nuclides import split_nuclide

        symbols = {split_nuclide(n)[0] for n in self.binds}
        if len(symbols) != 1:
            raise ValueError(f"TSL binds nuclides of several elements: {self.binds}")
        return symbols.pop()


# Bound nuclides are cross-checked against each provider's table metadata when
# the provider is implemented (design §11 step 3).
TSL_REGISTRY: dict[TSL, TSLInfo] = {
    TSL.H_IN_H2O: TSLInfo(("H1",), "H in light water"),
    TSL.O_IN_H2O: TSLInfo(("O16", "O17", "O18"), "O in light water"),
    TSL.H_IN_CH2: TSLInfo(("H1",), "H in polyethylene"),
    TSL.D_IN_D2O: TSLInfo(("H2",), "D in heavy water"),
    TSL.GRAPHITE: TSLInfo(("C12", "C13"), "Crystalline graphite"),
    TSL.BE_METAL: TSLInfo(("Be9",), "Beryllium metal"),
    TSL.H_IN_ZRH: TSLInfo(("H1",), "H in zirconium hydride"),
    TSL.ZR_IN_ZRH: TSLInfo(("Zr90", "Zr91", "Zr92", "Zr94", "Zr96"), "Zr in zirconium hydride"),
}
