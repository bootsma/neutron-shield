import numpy as np
import pytest

from neutron_sim.models import Source
from neutron_sim.rebin import rebin

EDGES = np.array([1.0, 10.0, 100.0, 1000.0])  # eV


def test_bins_aligned_with_groups():
    s = Source(energy_units="eV", energy_edges=[1, 10, 1000], spectrum=[1, 2])
    np.testing.assert_allclose(rebin(s, EDGES), [1, 1, 1])  # 2 split evenly in lethargy


def test_bin_split_lethargy_vs_energy():
    s = Source(energy_units="eV", energy_edges=[10, 1000], spectrum=[1])
    np.testing.assert_allclose(rebin(s, EDGES), [0, 0.5, 0.5])
    s = Source(energy_units="eV", energy_edges=[10, 1000], spectrum=[1], within_bin="energy")
    np.testing.assert_allclose(rebin(s, EDGES), [0, 90 / 990, 900 / 990])


def test_bin_inside_one_group_and_total_preserved():
    s = Source(energy_units="eV", energy_edges=[2, 3, 50, 999], spectrum=[0.1, 0.2, 0.7])
    out = rebin(s, EDGES)
    assert out.sum() == pytest.approx(1.0, rel=1e-14)
    f = np.log(10 / 3) / np.log(50 / 3)
    np.testing.assert_allclose(out, [0.1 + 0.2 * f, 0.2 * (1 - f) + 0.7 * np.log(100 / 50) / np.log(999 / 50),
                                     0.7 * np.log(999 / 100) / np.log(999 / 50)])


def test_lines():
    s = Source(energy_units="keV", energies=[0.001, 0.01, 0.5, 1.0], spectrum=[1, 2, 3, 4])
    # 1 eV -> group 0 (bottom edge); 10 eV interior edge -> upper group 1; 1000 eV top edge -> top group
    np.testing.assert_allclose(rebin(s, EDGES), [1, 2, 7])


@pytest.mark.parametrize("kw, msg", [
    (dict(energy_edges=[0.5, 10], spectrum=[1]), "source bin 0"),
    (dict(energy_edges=[10, 2000], spectrum=[1]), "outside the group"),
    (dict(energies=[1500.0], spectrum=[1]), "source line 0"),
])
def test_outside_range_is_error(kw, msg):
    with pytest.raises(ValueError, match=msg):
        rebin(Source(energy_units="eV", **kw), EDGES)


def test_zero_intensity_outside_range_allowed():
    s = Source(energy_units="eV", energy_edges=[0.1, 1, 10, 5000], spectrum=[0, 1, 0])
    np.testing.assert_allclose(rebin(s, EDGES), [1, 0, 0])
