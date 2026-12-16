"""OpenMCHDF5Provider against ENDF/B-VIII.0 (skipped if the library is not installed).

Reference values are well-known thermal (0.0253 eV) cross sections; tolerances
are loose because they only guard against unit/MT/temperature mistakes.
"""

import numpy as np
import pytest

from xsgen.providers import ProviderError
from xsgen.providers.openmc_hdf5 import OPENMC_TSL
from xsgen.reactions import Reaction
from xsgen.tsl import TSL

THERMAL = np.array([0.0253])


@pytest.mark.parametrize(
    "key, reaction, expected, rel",
    [
        ("H1", Reaction.CAPTURE, 0.332, 0.01),
        ("B10", Reaction.ABSORPTION, 3840.0, 0.01),   # mostly (n,alpha)
        ("O16", Reaction.ELASTIC, 3.85, 0.03),
        ("Co59", Reaction.CAPTURE, 37.2, 0.02),
        ("Fe56", Reaction.CAPTURE, 2.59, 0.03),
    ],
)
def test_thermal_reference_values(endf8, key, reaction, expected, rel):
    assert endf8.micro(key, reaction, THERMAL)[0] == pytest.approx(expected, rel=rel)


def test_total_is_sum_of_components(endf8):
    e = np.geomspace(1e-5, 2e7, 2000)
    for key in ("H1", "O16", "Fe56"):
        total = endf8.micro(key, Reaction.TOTAL, e)
        parts = endf8.micro(key, Reaction.ELASTIC, e) + endf8.micro(key, Reaction.NONELASTIC, e)
        np.testing.assert_allclose(total, parts, rtol=1e-6)


def test_absorption_vs_capture_differ_for_b10(endf8):
    a = endf8.micro("B10", Reaction.ABSORPTION, THERMAL)[0]
    c = endf8.micro("B10", Reaction.CAPTURE, THERMAL)[0]
    assert c < 0.01 * a


def test_threshold_reaction_is_zero_below_threshold(endf8):
    # Fe56 first excited level ~0.847 MeV
    xs = endf8.micro("Fe56", Reaction.INELASTIC, np.array([1e5, 5e6]))
    assert xs[0] == 0.0 and xs[1] > 0.0


def test_non_negative_and_top_endpoint(endf8):
    e = np.geomspace(1e-5, 2e7, 5000)
    for reaction in Reaction:
        assert (endf8.micro("O16", reaction, e) >= 0).all()
    assert endf8.micro("O16", Reaction.TOTAL, np.array([2e7]))[0] > 0


def test_h_in_h2o_replaces_free_elastic_below_cutoff(endf8):
    free = endf8.micro("H1", Reaction.ELASTIC, THERMAL)[0]
    bound = endf8.micro("H1", Reaction.ELASTIC, THERMAL, tsl=TSL.H_IN_H2O)[0]
    # Free gas at 293.6 K: sigma0 * [(1 + 1/(2x^2)) erf(x) + exp(-x^2)/(x sqrt(pi))], x^2 = A E / kT
    from math import erf, exp, pi, sqrt

    sigma0 = endf8.micro("H1", Reaction.ELASTIC, np.array([10.0]))[0]  # ~flat epithermal value
    x = sqrt(0.99917 * 0.0253 / (8.617333e-5 * 293.6))
    assert free == pytest.approx(sigma0 * ((1 + 1 / (2 * x * x)) * erf(x) + exp(-x * x) / (x * sqrt(pi))), rel=5e-3)
    assert 45 < bound < 58  # water: ~103 b per molecule at thermal
    total = endf8.micro("H1", Reaction.TOTAL, THERMAL, tsl=TSL.H_IN_H2O)[0]
    capture = endf8.micro("H1", Reaction.CAPTURE, THERMAL)[0]
    assert total == pytest.approx(bound + capture, rel=1e-6)
    # Far above the table's upper energy the TSL has no effect
    e = np.array([100.0])
    assert endf8.micro("H1", Reaction.TOTAL, e, tsl=TSL.H_IN_H2O) == pytest.approx(endf8.micro("H1", Reaction.TOTAL, e))


@pytest.mark.parametrize("tsl", list(OPENMC_TSL))
def test_tsl_tables_exist_and_registry_matches(endf8, tsl):
    assert endf8.has_tsl(tsl)
    endf8._thermal_table(tsl)  # raises if bound nuclides disagree with TSL_REGISTRY


def test_tsl_on_wrong_nuclide(endf8):
    with pytest.raises(ProviderError, match="does not apply"):
        endf8.micro("O16", Reaction.ELASTIC, THERMAL, tsl=TSL.H_IN_H2O)


def test_nearest_temperature_recorded(endf8):
    endf8.micro("Fe56", Reaction.TOTAL, THERMAL, temperature=320.0)
    assert endf8.metadata()["temperatures_used_K"]["Fe56@320.0"] == pytest.approx(293.6, abs=0.5)


def test_unknown_nuclide_and_out_of_range(endf8):
    assert not endf8.has("Xx1")
    with pytest.raises(ProviderError, match="no neutron data"):
        endf8.micro("Fe99", Reaction.TOTAL, THERMAL)
    with pytest.raises(ProviderError, match="outside its range"):
        endf8.micro("H1", Reaction.TOTAL, np.array([1e8]))


def test_energy_grid_within_range_and_includes_tsl_points(endf8):
    g = endf8.energy_grid("H1")
    assert g.min() >= 1e-5 and g.max() <= 2e7 and np.all(np.diff(g) > 0)
    gt = endf8.energy_grid("H1", tsl=TSL.H_IN_H2O)
    assert len(gt) > len(g)


def test_example_data_sources_build(endf8_xml):
    from pathlib import Path

    from xsgen.providers import load_data_sources

    ds = load_data_sources(Path(__file__).resolve().parents[1] / "examples" / "data_sources.yaml")
    c = ds.build()
    assert c.emin == 1e-5 and c.emax == 2e7
    assert c.micro("H1", Reaction.CAPTURE, THERMAL)[0] == pytest.approx(0.332, rel=0.01)


def test_missing_tsl_table_reports_clearly(endf8):
    assert not endf8.has_tsl(TSL.O_IN_H2O)  # not in ENDF/B-VIII.0
    with pytest.raises(ProviderError, match="no thermal scattering table"):
        endf8.micro("O16", Reaction.ELASTIC, THERMAL, tsl=TSL.O_IN_H2O)
