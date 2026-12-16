"""Canonical reaction names (design §6). Providers translate these to their own identifiers."""

from enum import Enum


class Reaction(str, Enum):
    TOTAL = "total"            # MT1
    ELASTIC = "elastic"        # MT2
    NONELASTIC = "nonelastic"  # MT3
    INELASTIC = "inelastic"    # MT4
    CAPTURE = "capture"        # MT102 (n,gamma)
    ABSORPTION = "absorption"  # MT101 (disappearance) -- NOT the same as capture
    NO_NEUTRON_OUT = "no_neutron_out"  # sum of all reactions without an outgoing neutron (no single MT)


#: ENDF MT number for each canonical reaction that has one.
REACTION_MT: dict[Reaction, int] = {
    Reaction.TOTAL: 1,
    Reaction.ELASTIC: 2,
    Reaction.NONELASTIC: 3,
    Reaction.INELASTIC: 4,
    Reaction.CAPTURE: 102,
    Reaction.ABSORPTION: 101,
}
