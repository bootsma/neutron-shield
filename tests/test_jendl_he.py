"""JENDL/HE-2007 above 20 MeV (design §11 step 8). Skipped unless the JENDL/HE HDF5 built by
scripts/process_jendl_he.py (and, for the material test, ENDF/B-VIII.0) is installed."""

import numpy as np
import pytest

from xsgen.generate import generate_group_xs, prepare_edges
from xsgen.groups import InverseEWeighting, log_uniform_edges
from xsgen.materials import Material
from xsgen.providers import CompositeProvider
from xsgen.reactions import Reaction
from xsgen.transfer.inventory import nuclide_inventory
from xsgen.transfer.matrix import build_components

EDGES = log_uniform_edges(1e5, 1e9, 16)
HIGH = np.geomspace(2.1e7, 1e9, 9)
SUPPORTED_LAWS = {0, 3, 4, 9, 44, 61, 66}  # what xsgen/transfer/kernels.py implements


def _components(p, key):
    comps, _ = build_components(p.transfer_source(key, 293.6, None), EDGES, 2e7, 1e9)
    return comps


def _component(p, key, name):
    return next(c for c in _components(p, key) if c.name == f"{key} {name}")


def test_library_reaches_1_gev(jendl_he):
    for key in ("H1", "O16", "Fe56", "Co59", "Ca40"):
        e = jendl_he.energy_grid(key, 293.6)
        assert 2e7 <= e[0] < 2.5e7 and 0.9e9 < e[-1] <= 1e9


@pytest.mark.parametrize("key", ["H1", "C12", "O16", "Si28", "Fe56", "Co59"])
def test_total_is_elastic_plus_nonelastic(jendl_he, key):
    t = jendl_he.micro(key, Reaction.TOTAL, HIGH)
    np.testing.assert_allclose(t, jendl_he.micro(key, Reaction.ELASTIC, HIGH)
                               + jendl_he.micro(key, Reaction.NONELASTIC, HIGH), rtol=1e-6)
    assert (t > 0).all()


def test_h1_pion_production_rebuilt_as_mt5(jendl_he):
    """H1's MT201 (LAW 7) neutrons are attached to MT5 as lab law 61 by process_jendl_he.py."""
    rx = jendl_he.nuclide_data("H1").reactions[5]
    (n,) = [p for p in rx.products if p.particle == "neutron"]
    assert not rx.center_of_mass and type(n.distribution[0]).__name__ == "CorrelatedAngleEnergy"
    e = np.array([1e8])  # below the pion threshold (~270 MeV) hydrogen is (almost) pure elastic
    assert jendl_he.micro("H1", Reaction.NONELASTIC, e)[0] < 1e-3 * jendl_he.micro("H1", Reaction.ELASTIC, e)[0]
    assert 0.5 < n.yield_(1e9) < 2.5
    comp = _component(jendl_he, "H1", "MT5")
    for e in (4e8, 1e9):
        k = comp.kernel(e)
        assert k.p0.sum() == pytest.approx(1.0, abs=1e-9) and 0 < k.mu1 <= 1  # forward-peaked in the lab


def test_every_distribution_has_a_supported_law(jendl_he):
    for key in sorted(jendl_he._neutron):
        laws = {e.law for e in nuclide_inventory(jendl_he.nuclide_data(key))}
        assert laws <= SUPPORTED_LAWS, f"{key}: {laws - SUPPORTED_LAWS}"


@pytest.mark.parametrize("key", ["H1", "O16", "Ca40", "Fe56", "Co59"])
def test_kernels_normalized_above_20_mev(jendl_he, key):
    for c in _components(jendl_he, key):
        for e in np.geomspace(max(c.lo, 2e7) * 1.001, min(c.hi, 1e9), 4):
            k = c.kernel(float(e))
            assert k.p0.sum() == pytest.approx(1.0, abs=1e-9), c.name
            assert (k.p0 >= -1e-14).all() and -1 <= k.mu1 <= 1, c.name


def test_mu_bar_o16_forward_peaked_at_100_mev(jendl_he):
    """Acceptance (§12): O-16 elastic at 100 MeV clearly above the isotropic-CM value 2/(3A)."""
    a = jendl_he.nuclide_data("O16").atomic_weight_ratio
    assert _component(jendl_he, "O16", "MT2").kernel(1e8).mu1 > 5 * 2 / (3 * a)


@pytest.fixture(scope="module")
def water_1gev(endf8_xml, jendl_he_xml):
    from xsgen.providers.openmc_hdf5 import OpenMCHDF5Provider

    c = CompositeProvider([OpenMCHDF5Provider("endf8", (1e-5, 2e7), cross_sections_xml=str(endf8_xml)),
                           OpenMCHDF5Provider("jendl_he", (2e7, 1e9), cross_sections_xml=str(jendl_he_xml))],
                          missing_nuclide_data="drop")
    water = Material.model_validate({"name": "water", "density": {"value": 1.0, "units": "g/cm3"},
                                     "fraction_type": "atom", "composition": {"H": 2, "O": 1}})
    return generate_group_xs(water, c, prepare_edges(EDGES, c), InverseEWeighting())


def test_transfer_across_20_mev(water_1gev):
    r = water_1gev
    xs, s, p = r.xs, r.matrices["scatter_matrix"], r.matrices["nu_scatter_matrix"]
    assert 2e7 in r.edges
    np.testing.assert_allclose(s.sum(axis=1), xs["sigma_s"], rtol=1e-12)
    full = xs["mu_bar"] * p.sum(axis=1)
    corr = np.diag(p) - np.diag(r.matrices["nu_scatter_matrix_tc"])
    np.testing.assert_allclose(xs["sigma_tr"], xs["sigma_t"] - corr, rtol=1e-12)
    keep = np.ones(len(full), dtype=bool)
    keep[r.transfer_info["tc_capped_groups"]] = False
    np.testing.assert_allclose(corr[keep], full[keep], rtol=1e-12)
    capped = r.edges[:-1][r.transfer_info["tc_capped_groups"]]
    assert (capped >= 2e7 * (1 - 1e-12)).all()  # cap only above 20 MeV
    assert (xs["sigma_tr"] > 0).all()
    assert (s >= -1e-15).all() and (p >= -1e-15).all() and (xs["sigma_a"] >= 0).all()
    assert r.transfer_info["row_sum_max_relative_deviation"] < 1e-4
    b = int(np.searchsorted(r.edges, 2e7))  # first group above 20 MeV
    assert (s[b:, :b].sum(axis=1) > 0).all()  # neutrons from above 20 MeV reach groups below it
    hi_part = next(part for part in r.parts if part.provider == "jendl_he")
    assert set(hi_part.nuclide_densities) == {"H1", "O16"} and len(hi_part.composition_notes) == 2
