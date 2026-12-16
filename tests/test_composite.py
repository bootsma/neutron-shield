import logging

import numpy as np
import pytest

from xsgen.providers import CompositeProvider, CrossSectionProvider, ProviderError, build_provider, load_data_sources
from xsgen.providers.base import _REGISTRY, register
from xsgen.reactions import Reaction


class ConstantProvider(CrossSectionProvider):
    """Returns a constant cross section; used to test routing."""

    def __init__(self, name, energy_range, value=1.0, keys=("H1",)):
        super().__init__(name, energy_range)
        self.value = value
        self.keys = set(keys)

    def has(self, key):
        return key in self.keys

    def has_tsl(self, tsl):
        return False

    def supported_reactions(self):
        return {Reaction.TOTAL, Reaction.ELASTIC}

    def micro(self, key, reaction, energy, temperature=293.6, tsl=None):
        energy = self._check_energies(energy)
        return np.full_like(energy, self.value)


def composite(*ranges, **kw):
    return CompositeProvider([ConstantProvider(f"p{i}", r, value=float(i), **kw) for i, r in enumerate(ranges)])


def test_routing_boundary_goes_to_upper_provider():
    c = composite((1e-5, 2e7), (2e7, 1e9))
    e = np.array([1e-5, 1.0, 2e7 * (1 - 1e-12), 2e7, 5e8, 1e9])
    assert c.micro("H1", Reaction.TOTAL, e).tolist() == [0, 0, 0, 1, 1, 1]


def test_order_of_construction_does_not_matter():
    c = CompositeProvider([ConstantProvider("hi", (2e7, 1e9), 1.0), ConstantProvider("lo", (1e-5, 2e7), 0.0)])
    assert [p.name for p in c.providers] == ["lo", "hi"]
    assert c.boundaries() == [2e7]


def test_gap_is_error():
    with pytest.raises(ProviderError, match="gap"):
        composite((1e-5, 2e7), (2.1e7, 1e9))


def test_overlap_is_error():
    with pytest.raises(ProviderError, match="overlap"):
        composite((1e-5, 2e7), (1.5e7, 1e9))


def test_coverage_check():
    c = composite((1e-5, 2e7))
    c.check_coverage(1e-5, 2e7)
    with pytest.raises(ProviderError, match="not covered"):
        c.check_coverage(1e-5, 1e9)
    with pytest.raises(ProviderError, match="outside provider coverage"):
        c.micro("H1", Reaction.TOTAL, np.array([1e-6]))


def test_coverage_logs_library_switch(caplog):
    c = composite((1e-5, 2e7), (2e7, 1e9))
    with caplog.at_level(logging.INFO, logger="xsgen.providers.composite"):
        c.check_coverage(1e-5, 1e9)
    assert "hard library switch" in caplog.text


def test_providers_for_range():
    c = composite((1e-5, 2e7), (2e7, 1e9))
    assert [p.name for p in c.providers_for(1e-5, 1e7)] == ["p0"]
    assert [p.name for p in c.providers_for(1e-5, 1e9)] == ["p0", "p1"]


def test_missing_nuclide_in_one_provider_names_it():
    c = CompositeProvider([ConstantProvider("lo", (1e-5, 2e7), keys=("H1", "Eu151")),
                           ConstantProvider("hi", (2e7, 1e9), keys=("H1",))])
    c.micro("Eu151", Reaction.TOTAL, np.array([1.0]))  # only low range: fine
    with pytest.raises(ProviderError, match="'hi'.*'Eu151'"):
        c.micro("Eu151", Reaction.TOTAL, np.array([1.0, 1e8]))


def test_unsupported_reaction():
    c = composite((1e-5, 2e7))
    with pytest.raises(ProviderError, match="capture"):
        c.micro("H1", Reaction.CAPTURE, np.array([1.0]))


def test_bad_energy_range():
    with pytest.raises(ProviderError, match="0 < emin < emax"):
        ConstantProvider("x", (2e7, 1e-5))


# --------------------------------------------------------------------------- registry and config


@pytest.fixture
def registered_constant():
    register("constant_test")(ConstantProvider)
    yield
    del _REGISTRY["constant_test"]


def test_build_unknown_type():
    with pytest.raises(ProviderError, match="unknown provider type 'nope'"):
        build_provider("x", "nope", (1e-5, 2e7), {})


def test_import_path_is_not_a_type():
    with pytest.raises(ProviderError, match="unknown provider type"):
        build_provider("x", "xsgen.providers.openmc_hdf5.OpenMCHDF5Provider", (1e-5, 2e7), {})


def test_double_registration_is_error(registered_constant):
    class Other(ConstantProvider):
        pass

    with pytest.raises(ValueError, match="already registered"):
        register("constant_test")(Other)


def test_load_data_sources_and_build(tmp_path, registered_constant):
    p = tmp_path / "ds.yaml"
    p.write_text(
        "providers:\n"
        "  - {name: lo, type: constant_test, energy_range: [1.0e-5, 2.0e7], params: {value: 3.0}}\n"
        "  - {name: hi, type: constant_test, energy_range: [2.0e7, 1.0e9]}\n"
        "options: {allow_free_gas_fallback: true}\n"
    )
    ds = load_data_sources(p)
    assert ds.options.allow_free_gas_fallback is True
    c = ds.build()
    assert c.micro("H1", Reaction.TOTAL, np.array([1.0, 1e8])).tolist() == [3.0, 1.0]


@pytest.mark.parametrize(
    "text, message",
    [
        ("providers: []\n", "at least one provider"),
        ("providers:\n  - {name: a, type: t, energy_range: [2.0e7, 1.0]}\n", "0 < emin < emax"),
        ("providers:\n  - {name: a, type: t, energy_range: [1, 2]}\n  - {name: a, type: t, energy_range: [2, 3]}\n",
         "duplicate provider names"),
        ("providers:\n  - {name: a, type: t, energy_range: [1, 2]}\noptions: {boundary_blend: linear}\n",
         "boundary_blend"),
        ("providers:\n  - {name: a, type: t, energy_range: [1, 2], colour: red}\n", "Extra inputs"),
    ],
)
def test_data_sources_validation(tmp_path, text, message):
    p = tmp_path / "ds.yaml"
    p.write_text(text)
    with pytest.raises(ProviderError, match=message):
        load_data_sources(p)
