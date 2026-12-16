import pytest

from xsgen.nuclides import validate_symbol
from xsgen.reactions import REACTION_MT, Reaction
from xsgen.tsl import TSL, TSL_REGISTRY


def test_registry_covers_every_tsl():
    assert set(TSL_REGISTRY) == set(TSL)


@pytest.mark.parametrize("tsl", list(TSL))
def test_bound_nuclides_are_valid_and_single_element(tsl):
    info = TSL_REGISTRY[tsl]
    for nuc in info.binds:
        validate_symbol(nuc)
    assert info.element  # raises if binds span several elements


def test_tsl_from_canonical_string():
    assert TSL("H_in_H2O") is TSL.H_IN_H2O
    with pytest.raises(ValueError):
        TSL("h_in_h2o")


def test_reaction_mt_map_complete():
    assert set(REACTION_MT) == set(Reaction) - {Reaction.NO_NEUTRON_OUT}  # no single MT
    assert REACTION_MT[Reaction.CAPTURE] == 102
    assert REACTION_MT[Reaction.ABSORPTION] == 101
