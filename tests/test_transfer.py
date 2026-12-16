"""Transfer engine against analytic results (no nuclear data needed)."""

import numpy as np
import pytest
from scipy.integrate import quad

from xsgen.groups import FlatWeighting, InverseEWeighting, log_uniform_edges
from xsgen.transfer.kernels import Kernel, _tabular_mix, cm_bin, two_body
from xsgen.transfer.matrix import Component, integrate_component, upscatter_violations
from xsgen.transfer.tables import (
    ISOTROPIC,
    EvaporationEnergy,
    KalbachMu,
    NBodyEnergy,
    TabularEnergy,
    TabularMu,
)
from xsgen.transfer.thermal import free_gas_density, free_gas_kernel

FINE = np.geomspace(1e3, 2e7, 301)


def uniform_masses(lo, hi, edges):
    """Group masses of a uniform distribution on [lo, hi], lumped like the engine."""
    c = np.clip((edges - lo) / (hi - lo), 0, 1)
    c[0], c[-1] = 0.0, 1.0
    return np.diff(c)


# --------------------------------------------------------------------------- two-body kinematics


@pytest.mark.parametrize("A", [0.99917, 2.0, 12.0, 55.4])
def test_elastic_isotropic_cm(A):
    E = 1e6
    k = two_body(E, A, E * A * A / (A + 1) ** 2, ISOTROPIC, FINE)
    alpha = ((A - 1) / (A + 1)) ** 2
    np.testing.assert_allclose(k.p0, uniform_masses(alpha * E, E, FINE), atol=1e-12)
    assert k.mu1 == pytest.approx(2 / (3 * A), rel=2e-4)
    assert k.ebar == pytest.approx(E * (1 + alpha) / 2, rel=1e-12)


def test_level_inelastic_isotropic_cm():
    A, E, ecm = 27.0, 5e6, 2e6
    k = two_body(E, A, ecm, ISOTROPIC, FINE)
    spread = 2 * (A + 1) * np.sqrt(E * ecm) / (A + 1) ** 2
    centre = ecm + E / (A + 1) ** 2
    np.testing.assert_allclose(k.p0, uniform_masses(centre - spread, centre + spread, FINE), atol=1e-12)
    assert k.ebar == pytest.approx(centre)
    mu_lab = lambda mu: (mu * np.sqrt(ecm) * (A + 1) + np.sqrt(E)) / ((A + 1) * np.sqrt(  # noqa: E731
        ecm + (E + 2 * mu * (A + 1) * np.sqrt(E * ecm)) / (A + 1) ** 2))
    assert k.mu1 == pytest.approx(0.5 * quad(mu_lab, -1, 1)[0], rel=1e-5)


def test_threshold_emits_at_cm_velocity():
    A, E = 10.0, 3e6
    k = two_body(E, A, 0.0, ISOTROPIC, FINE)
    assert k.p0.sum() == pytest.approx(1.0) and k.mu1 == pytest.approx(1.0)
    assert k.ebar == pytest.approx(E / (A + 1) ** 2)


def test_forward_peaked_cm_goes_to_top():
    ang = TabularMu([-1, 0.98, 1.0], [0.0, 0.0, 1.0], histogram=False)
    k = two_body(1e6, 1.0, 0.25e6, ang, FINE)
    assert k.mu1 > 0.99 and k.ebar > 0.99e6


def test_below_lowest_edge_is_lumped():
    edges = np.array([1e5, 1e6, 2e6])
    k = two_body(1.5e6, 1.0, 1.5e6 / 4, ISOTROPIC, edges)  # E' uniform on [0, 1.5e6]
    np.testing.assert_allclose(k.p0, [1e6 / 1.5e6, 0.5e6 / 1.5e6])


# --------------------------------------------------------------------------- distributions


@pytest.mark.parametrize("histogram", [True, False])
def test_tabular_mu_cdf_pdf_mean(histogram):
    t = TabularMu([-1, -0.2, 0.5, 1], [0.1, 0.4, 1.2, 2.0], histogram)
    mu = np.linspace(-1, 1, 41)
    numeric = np.array([quad(lambda x: float(t.pdf(x)), -1, m, points=[-0.2, 0.5])[0] for m in mu])
    np.testing.assert_allclose(t.cdf(mu), numeric, atol=1e-10)
    assert t.cdf(1.0) == pytest.approx(1.0)
    assert t.mean() == pytest.approx(quad(lambda x: x * float(t.pdf(x)), -1, 1, points=[-0.2, 0.5])[0], abs=1e-12)


@pytest.mark.parametrize("r, a", [(0.0, 1.0), (0.7, 3.0), (1.0, 8.0), (0.3, 1e-9)])
def test_kalbach(r, a):
    k = KalbachMu(np.array([r]), np.array([a]))
    mu = np.linspace(-1, 1, 21)
    np.testing.assert_allclose(k.cdf(mu[None, :])[0, [0, -1]], [0, 1], atol=1e-12)
    numeric = [quad(lambda x: float(k.pdf(np.array([[x]]))[0, 0]), -1, m)[0] for m in mu]
    np.testing.assert_allclose(k.cdf(mu[None, :])[0], numeric, atol=1e-8)
    assert k.mean()[0] == pytest.approx(quad(lambda x: x * float(k.pdf(np.array([[x]]))[0, 0]), -1, 1)[0], abs=1e-8)


def test_evaporation():
    d = EvaporationEnergy(theta=1e6, emax=5e6)
    e = np.linspace(0, 5e6, 11)
    np.testing.assert_allclose(d.cdf(e), [quad(lambda x: float(d.pdf(x)), 0, v)[0] for v in e], atol=1e-10)
    assert d.mean() == pytest.approx(quad(lambda x: x * float(d.pdf(x)), 0, 5e6)[0], rel=1e-10)
    nodes, w = d.nodes(FINE)
    assert w.sum() == pytest.approx(1) and nodes @ w == pytest.approx(d.mean(), rel=1e-6)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_nbody(n):
    d = NBodyEnergy(n, 2e6)
    assert d.cdf(np.array([0.0, 2e6])) == pytest.approx([0, 1])
    nodes, w = d.nodes(FINE)
    assert nodes @ w == pytest.approx(d.mean(), rel=1e-4)
    assert d.mean() == pytest.approx(quad(lambda x: x * float(d.pdf(x)), 0, 2e6)[0], rel=1e-6)


@pytest.mark.parametrize("histogram", [True, False])
def test_tabular_energy_scaling_and_nodes(histogram):
    t = TabularEnergy([0.0, 1e6, 3e6], [1.0, 2.0, 0.5], histogram, scale_to=(0.0, 6e6))
    assert (t.lo, t.hi) == (0.0, 6e6)
    assert t.cdf(np.array([2e6]))[0] == pytest.approx(
        TabularEnergy([0.0, 1e6, 3e6], [1.0, 2.0, 0.5], histogram).cdf(np.array([1e6]))[0])
    nodes, w = t.nodes(FINE)
    assert w.sum() == pytest.approx(1) and nodes @ w == pytest.approx(t.mean(), rel=1e-10)
    assert t.group_masses(FINE).sum() == pytest.approx(1)


def test_scaled_interpolation_between_incident_energies():
    from openmc.stats import Tabular

    tables = [Tabular([0.0, hi], [1.0, 1.0], "histogram") for hi in (1e6, 3e6)]
    mix = _tabular_mix(np.array([1e6, 3e6]), tables, False, 2e6)
    assert [w for w, _, _ in mix] == pytest.approx([0.5, 0.5])
    for _, _, t in mix:
        assert (t.lo, t.hi) == pytest.approx((0.0, 2e6))  # unit-base: both tables mapped to [0, 2 MeV]


# --------------------------------------------------------------------------- free gas


@pytest.mark.parametrize("A", [0.99917, 15.86, 55.4])
def test_free_gas_detailed_balance(A):
    kT = 0.0253
    for E, Ep in [(0.01, 0.05), (0.0253, 0.1), (0.2, 0.03)]:
        fwd = free_gas_density(E, np.array([Ep]), A, kT)[0][0]
        back = free_gas_density(Ep, np.array([E]), A, kT)[0][0]
        assert np.exp(-E / kT) * fwd == pytest.approx(np.exp(-Ep / kT) * back, rel=1e-6)


@pytest.mark.parametrize("A", [0.99917, 15.86, 55.4])
@pytest.mark.parametrize("E", [1e-4, 400 * 0.0253])
def test_free_gas_mean_energy_change_limits(A, E):
    """Constant-cross-section gas, E << kT and E >> kT: <E' - E> -> 2A/(A+1)^2 (2kT - E)."""
    kT = 0.0253
    k = free_gas_kernel(E, A, kT, np.geomspace(1e-5, 20.0, 200))
    assert k.p0.sum() == pytest.approx(1.0)
    assert k.ebar - E == pytest.approx(2 * A / (A + 1) ** 2 * (2 * kT - E), rel=3e-3)


@pytest.mark.parametrize("E", [0.0253, 0.5])
def test_free_gas_converged_in_outgoing_points(E):
    edges = np.geomspace(1e-5, 20.0, 200)
    a, b = (free_gas_kernel(E, 0.99917, 0.0253, edges, n_points=n) for n in (400, 2000))
    np.testing.assert_allclose(a.p0, b.p0, atol=2e-4)
    assert a.ebar == pytest.approx(b.ebar, rel=1e-3) and a.mu1 == pytest.approx(b.mu1, abs=1e-3)


@pytest.mark.parametrize("A", [0.99917, 15.86, 55.4])
def test_free_gas_high_energy_limit_is_target_at_rest(A):
    kT, E = 0.0253, 400 * 0.0253
    k = free_gas_kernel(E, A, kT, np.geomspace(1e-5, 20.0, 200))
    assert k.mu1 == pytest.approx(2 / (3 * A), abs=0.005)


# --------------------------------------------------------------------------- incident-energy integration


def _component(xs_value, kernel, lo=1.0, hi=1e4, nu=None):
    grid = np.array([lo, hi])
    return Component("test", 2, lambda e: np.full_like(e, xs_value, dtype=float), grid, lo, hi, kernel,
                     np.array([]), nu=nu, q=None)


def test_integration_constant_xs_flat_weighting():
    edges = log_uniform_edges(1.0, 1e4, 8)
    G = len(edges) - 1
    p0 = np.zeros(G)
    p0[0] = 1.0
    kernel = lambda E: Kernel(p0, E, E / 2)  # noqa: E731  mu1 linear in E (interpolated exactly)
    count, prod, s1, _ = integrate_component(_component(3.0, kernel, nu=lambda e: np.full_like(e, 2.0)),
                                             edges, FlatWeighting(), np.array([]))
    de = np.diff(edges)
    np.testing.assert_allclose(count[:, 0], 3.0 * de, rtol=1e-12)
    np.testing.assert_allclose(count[:, 1:], 0)
    np.testing.assert_allclose(prod, 2 * count, rtol=1e-12)
    np.testing.assert_allclose(s1, 2 * 3.0 * 0.5 * (edges[1:] ** 2 - edges[:-1] ** 2), rtol=1e-12)


def test_integration_row_sums_match_collapse():
    edges = log_uniform_edges(1.0, 1e4, 6)
    sigma_x = np.geomspace(1.0, 1e4, 50)
    sigma_y = 5 + np.sin(np.log(sigma_x))
    comp = Component("t", 2, lambda e: np.interp(e, sigma_x, sigma_y), sigma_x, 1.0, 1e4,
                     lambda E: two_body(E, 12.0, E * 144 / 169, ISOTROPIC, edges), np.array([]), q=0.0)
    count, _, _, _ = integrate_component(comp, edges, InverseEWeighting(), np.array([]))
    from xsgen.groups import collapse

    grid = np.unique(np.concatenate([sigma_x, edges]))
    expected = collapse(grid, np.interp(grid, sigma_x, sigma_y), edges, InverseEWeighting()) * np.log(edges[1:] / edges[:-1])
    np.testing.assert_allclose(count.sum(axis=1), expected, rtol=1e-12)
    assert np.allclose(np.triu(count, 1), 0)  # elastic never upscatters


def test_upscatter_violations():
    edges = np.array([1.0, 10.0, 100.0, 1000.0])
    m = np.array([[1, 1, 0], [0, 1, 1e-3], [0, 0, 1.0]])
    assert upscatter_violations(m, edges, thermal_cutoff=10.0) == [1]
    assert upscatter_violations(m, edges, thermal_cutoff=100.0) == []


def test_stacked_tabular_matches_individual():
    from xsgen.transfer.tables import StackedTabularMu

    dists = [TabularMu([-1, 0.2, 1], [0.2, 0.9, 0.4], False), TabularMu([-1, 1], [0.5, 0.5], True),
             TabularMu([-1, -0.5, 0, 0.5, 1], [0.1, 0.3, 0.6, 0.9, 1.5], True)]
    idx = np.array([2, 0, 1, 2, 0])
    st = StackedTabularMu(dists, idx)
    mu = np.linspace(-1, 1, 33)[None, :]
    for row, j in enumerate(idx):
        np.testing.assert_allclose(st.cdf(mu)[row], dists[j].cdf(mu[0]), atol=1e-14)
        np.testing.assert_allclose(st.pdf(mu)[row], dists[j].pdf(mu[0]), atol=1e-14)
    E, A = 5e6, 55.0
    ecm = np.array([1e6, 2e6, 0.5e6, 3e6, 1.5e6])
    w = np.full(5, 0.2)
    stacked = cm_bin(E, A, ecm, w, st, FINE)
    ref = sum((cm_bin(E, A, ecm[i:i + 1], w[i:i + 1], dists[j], FINE) for i, j in enumerate(idx)),
              start=Kernel(np.zeros(len(FINE) - 1), 0.0, 0.0))
    np.testing.assert_allclose(stacked.p0, ref.p0, atol=1e-12)
    assert stacked.ebar == pytest.approx(ref.ebar) and stacked.mu1 == pytest.approx(ref.mu1, rel=1e-3)


def test_incident_interpolation_multiple_regions_same_scheme():
    from xsgen.transfer.tables import TransferError, check_single_region, incident_index

    # JENDL/HE Si28 MT16: two lin-lin regions split at a duplicated energy
    assert check_single_region([4, 6], [2, 2], "x") is False
    assert check_single_region([3, 5], [1, 1], "x") is True
    with pytest.raises(TransferError):
        check_single_region([3, 5], [1, 2], "x")
    energy = np.array([1.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    assert incident_index(energy, 2.5) == (1, 0.5)
    assert incident_index(energy, 3.0) == (3, 0.0)  # upper side of the discontinuity
    assert incident_index(energy, 3.5) == (3, 0.5)
    assert incident_index(energy, 4.0) == (4, 1.0)  # duplicated last energy: no division by zero


def test_cap_above_incident_moves_probability_to_incident_group():
    from xsgen.transfer.matrix import cap_above_incident

    edges = np.array([1.0, 10.0, 100.0, 1000.0])
    nodes = np.array([10.0, 50.0, 500.0])
    p0 = np.array([[0.5, 0.5, 0.0],    # E on the 10 eV edge: E' in group 1 is above E
                   [0.2, 0.7, 0.1],    # 0.1 above E = 50 eV
                   [0.1, 0.2, 0.7]])   # nothing above
    out, msg = cap_above_incident(p0, nodes, edges)
    np.testing.assert_allclose(out, [[1.0, 0.0, 0.0], [0.2, 0.8, 0.0], [0.1, 0.2, 0.7]])
    assert "2 of 3" in msg
    assert cap_above_incident(out, nodes, edges)[1] is None
