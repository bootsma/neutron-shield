"""Transfer engine on ENDF/B-VIII.0 (skipped without nuclear data). Route-B (OpenMC MGXS)
comparisons are in step 7; these check limits and internal consistency."""

import numpy as np
import pytest

from xsgen.generate import generate_group_xs, prepare_edges
from xsgen.groups import InverseEWeighting, log_uniform_edges
from xsgen.materials import load_materials
from xsgen.providers import CompositeProvider
from xsgen.reactions import Reaction
from xsgen.transfer.matrix import build_components
from xsgen.tsl import TSL

EDGES = log_uniform_edges(1e-5, 2e7, 40)


def _component(endf8, key, name, tsl=None):
    comps, _ = build_components(endf8.transfer_source(key, 293.6, tsl), EDGES, 1e-5, 2e7)
    return next(c for c in comps if c.name == f"{key} {name}")


def test_mu_bar_limits(endf8):
    """Acceptance (§12): H1 ~2/3 at low energy, heavy nuclide ~0 at thermal, O16 forward-peaked at 14 MeV."""
    assert _component(endf8, "H1", "MT2").kernel(1e3).mu1 == pytest.approx(2 / 3, abs=2e-3)
    assert abs(_component(endf8, "Fe56", "free gas").kernel(0.0253).mu1) < 0.02
    a = endf8.nuclide_data("O16").atomic_weight_ratio
    assert _component(endf8, "O16", "MT2").kernel(1e3).mu1 == pytest.approx(2 / (3 * a), rel=0.02)
    assert _component(endf8, "O16", "MT2").kernel(1.4e7).mu1 > 0.5


def test_n2n_multiplicity_and_threshold(endf8):
    c = _component(endf8, "Fe56", "MT16")
    assert c.nu(np.array([1.5e7]))[0] == 2
    assert c.lo == pytest.approx(endf8.nuclide_data("Fe56").reactions[16].xs["294K"].x[0])


def test_every_kernel_normalized_for_concrete_nuclides(endf8):
    for key in ("H1", "O16", "Si28", "Ca40", "Fe56", "Na23", "Eu151", "Eu153", "Co59"):
        comps, _ = build_components(endf8.transfer_source(key), EDGES, 1e-5, 2e7)
        for c in comps:
            for e in np.geomspace(max(c.lo, 1e-5) * 1.001, c.hi, 7):
                k = c.kernel(float(e))
                assert k.p0.sum() == pytest.approx(1.0, abs=1e-9), c.name
                assert (k.p0 >= -1e-14).all() and -1 <= k.mu1 <= 1, c.name


def test_bound_h_kernels(endf8):
    inel = _component(endf8, "H1", "TSL inelastic", TSL.H_IN_H2O)
    assert inel.hi == pytest.approx(10.0)
    k = inel.kernel(1e-3)  # cold neutron in water gains energy on average
    assert k.ebar > 10 * 1e-3 and k.p0.sum() == pytest.approx(1.0)
    el = _component(endf8, "H1", "TSL elastic", TSL.H_IN_CH2)
    k = el.kernel(1.0)
    assert k.p0.max() == 1.0 and 0 < k.mu1 < 1  # incoherent elastic: no energy change


def test_no_neutron_out_equals_mt101(endf8):
    e = np.geomspace(1e-5, 2e7, 3000)
    for key in ("H1", "B10", "O16", "Fe56", "Co59"):
        np.testing.assert_allclose(endf8.micro(key, Reaction.NO_NEUTRON_OUT, e),
                                   endf8.micro(key, Reaction.ABSORPTION, e), rtol=1e-6, atol=1e-12)


@pytest.fixture(scope="module")
def results(endf8_xml):
    from pathlib import Path

    from xsgen.providers.openmc_hdf5 import OpenMCHDF5Provider

    c = CompositeProvider([OpenMCHDF5Provider("endf8", (1e-5, 2e7), cross_sections_xml=str(endf8_xml))])
    mats = load_materials(Path(__file__).resolve().parents[1] / "examples" / "materials.yaml")
    edges = prepare_edges(log_uniform_edges(1e-5, 2e7, 40), c)
    cache: dict = {}
    return {n: generate_group_xs(mats[n], c, edges, InverseEWeighting(), transfer_cache=cache)
            for n in ("water", "concrete_ordinary")}


@pytest.mark.parametrize("name", ["water", "concrete_ordinary"])
def test_material_consistency(results, name):
    """Acceptance (§12) relations between the written quantities."""
    r = results[name]
    xs, m = r.xs, r.matrices
    s, p, tc = m["scatter_matrix"], m["nu_scatter_matrix"], m["nu_scatter_matrix_tc"]
    np.testing.assert_allclose(s.sum(axis=1), xs["sigma_s"], rtol=1e-12)
    np.testing.assert_allclose(xs["sigma_a"], xs["sigma_t"] - xs["sigma_s"], rtol=1e-12, atol=1e-15)
    assert (xs["sigma_a"] >= 0).all()
    full = xs["mu_bar"] * p.sum(axis=1)
    corr = np.diag(p) - np.diag(r.matrices["nu_scatter_matrix_tc"])
    np.testing.assert_allclose(xs["sigma_tr"], xs["sigma_t"] - corr, rtol=1e-12)
    keep = np.ones(len(full), dtype=bool)
    keep[r.transfer_info["tc_capped_groups"]] = False
    np.testing.assert_allclose(corr[keep], full[keep], rtol=1e-12)
    capped = r.edges[:-1][r.transfer_info["tc_capped_groups"]]
    assert (capped >= 2e7 * (1 - 1e-12)).all()  # cap only above 20 MeV
    assert (xs["sigma_tr"] > 0).all()
    assert (s >= -1e-15).all() and (p >= -1e-15).all()
    off = ~np.eye(len(tc), dtype=bool)
    np.testing.assert_array_equal(tc[off], p[off])
    # production can be below the reaction count: MT5 neutron yields are < 1 for some nuclides (e.g. Ca40)
    assert (p.sum(axis=1) > 0.95 * s.sum(axis=1)).all()
    assert r.transfer_info["row_sum_max_relative_deviation"] < 1e-4
    above = r.edges[:-1] >= r.transfer_info["thermal_cutoff_eV"]
    assert np.allclose(np.triu(s, 1)[above], 0)


def test_water_values(results):
    r = results["water"]
    g = int(np.searchsorted(r.edges, 0.0253) - 1)
    lo, hi = r.edges[g], r.edges[g + 1]
    # 1/v absorption averaged over the group with 1/E weighting
    sa_ref = 0.0222 * np.sqrt(0.0253) * 2 * (lo**-0.5 - hi**-0.5) / np.log(hi / lo)
    assert r.xs["sigma_a"][g] == pytest.approx(sa_ref, rel=0.03)
    fast = r.edges[:-1] > 1e3
    assert (r.xs["mu_bar"][fast] > 0.45).all()  # hydrogen dominates
    assert len(r.transfer_info["negative_tc_diagonal_groups"]) > 0


def test_concrete_library_warnings_are_recorded(results):
    w = results["concrete_ordinary"].transfer_info["warnings"]
    assert any("Fe56 MT91" in x for x in w)
