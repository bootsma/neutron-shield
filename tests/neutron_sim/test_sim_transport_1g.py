"""Step 2: quadrature, mesh, sweep, first-collision source and one-group GMRES (features/neutron-sim.md)."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad as iquad

from neutron_sim.mesh import Mesh, build_mesh
from neutron_sim.quadrature import gauss_legendre
from neutron_sim.solver import asymptotic_kappa, solve_one_group_point_source, solve_within_group, uncollided


@pytest.mark.parametrize("N", [2, 8, 16, 32])
def test_quadrature(N):
    q = gauss_legendre(N)
    assert q.w.sum() == pytest.approx(2.0, abs=1e-14)
    np.testing.assert_array_equal(q.mu, -q.mu[::-1])
    assert np.all(np.diff(q.mu) > 0) and q.alpha[0] == 0 and q.alpha[-1] == 0
    assert np.all(q.alpha >= 0) and np.all((q.tau > 0) & (q.tau < 1))
    assert (q.w * q.mu**2).sum() == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        gauss_legendre(N + 1)


def test_mesh_layers_and_grading():
    m = build_mesh(0.0, [30.0, 100.0], [2.0, 0.1], tau_max=1.0)
    assert m.edges[0] == 0 and m.edges[-1] == pytest.approx(130.0)
    assert np.all(np.diff(m.edges) > 0)
    assert m.edges[m.layer_faces[1]] == pytest.approx(30.0)
    w = m.widths
    assert w[m.layer_of_cell == 0].max() <= 0.5 + 1e-12  # tau <= 1 with Sigma 2
    assert np.sum(m.layer_of_cell == 1) == 10  # MIN_CELLS
    w0 = w[m.layer_of_cell == 0]
    assert w0[0] < 0.1 and np.all(w0[1:] / w0[:-1] <= 1.1 + 1e-9)  # graded at the source, ratio <= 1.1
    assert m.volumes.sum() == pytest.approx(4 / 3 * np.pi * 130.0**3)
    u = build_mesh(5.0, [30.0, 100.0], [2.0, 0.1], cells=[7, None])  # explicit count: uniform
    np.testing.assert_allclose(u.widths[:7], 30 / 7)
    big = build_mesh(1000.0, [30.0], [2.0])  # cavity much larger than the cells: no grading
    np.testing.assert_allclose(big.widths, 0.5)


def test_asymptotic_kappa():
    np.testing.assert_allclose(asymptotic_kappa([0.0, 0.5, 0.9, 0.99, 1.0]),
                               [1.0, 0.957504, 0.525430, 0.172511, 0.0], atol=2e-6)


@pytest.mark.parametrize("r0", [0.0, 3.0])
def test_pure_absorber(r0):
    """Sigma_s = 0: uncollided only, exact; no collided flux at all."""
    m = build_mesh(r0, [2.0, 5.0], [0.7, 0.3])
    sig = m.cell_values([0.7, 0.3])
    res = solve_one_group_point_source(m, gauss_legendre(16), sig, np.zeros_like(sig))
    assert np.all(res.col.phi == 0) and np.all(res.col.j_out == 0)
    tau_faces = np.interp(m.edges, [r0, r0 + 2, r0 + 7], [0, 1.4, 1.4 + 1.5])
    np.testing.assert_allclose(res.crossing_out, np.exp(-tau_faces), rtol=1e-12)
    # cell averages against direct integration of exp(-tau) / (4 pi r^2) over the cell volume
    for i in (0, 5, m.n_cells // 2, m.n_cells - 1):
        a, b = m.edges[i], m.edges[i + 1]
        v, _ = iquad(lambda r: np.exp(-np.interp(r, [r0, r0 + 2, r0 + 7], [0, 1.4, 2.9])), a, b, epsabs=0, epsrel=1e-13)
        assert res.phi[i] == pytest.approx(v / m.volumes[i], rel=1e-10)
    assert res.absorption + res.leakage == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("r0", [0.0, 5.0])
def test_flat_flux_no_dip(r0):
    """Uniform source in a large sphere: phi = Q / Sigma_a deep inside, also at the centre or the
    void cavity surface (Morel-Montry weighted diamond; mirror condition at r0)."""
    m = build_mesh(r0, [60.0], [1.0], tau_max=0.5)
    sig = np.ones(m.n_cells)
    s = solve_within_group(m, gauss_legendre(16), sig, 0.9 * sig, np.ones(m.n_cells))
    inner = m.centers < r0 + 20
    np.testing.assert_allclose(s.phi[inner], 10.0, rtol=1e-6)
    assert s.negative_psi == 0 and s.residual <= 1e-8 and s.iterations > 0


@pytest.mark.parametrize("c", [0.5, 0.9, 0.99])
def test_balance_one_group(c):
    m = build_mesh(0.0, [40.0], [1.0], tau_max=0.5)
    sig = np.ones(m.n_cells)
    res = solve_one_group_point_source(m, gauss_legendre(16), sig, c * sig)
    assert res.absorption + res.leakage == pytest.approx(1.0, abs=1e-6)  # plan: 1e-6
    assert res.col.residual <= 1e-8 and res.col.fixup_change < 1e-6 and res.col.negative_phi_cells == 0


def test_fixup_option_is_counted_and_not_conservative():
    m = build_mesh(0.0, [40.0], [1.0], tau_max=1.0)
    sig = np.ones(m.n_cells)
    q = gauss_legendre(16)
    plain = solve_one_group_point_source(m, q, sig, 0.3 * sig)
    s = solve_within_group(m, q, sig, 0.3 * sig, 0.3 * sig * plain.unc.phi, fixup=True)
    assert plain.col.negative_psi > 0 and not plain.col.fixup and plain.col.fixup_change < 1e-8
    assert s.fixup and s.negative_psi > 0 and s.fixup_change > 1e-3


@pytest.mark.parametrize("c, R, fit", [(0.9, 40.0, (10, 25)), (0.99, 120.0, (20, 60))])
def test_deep_decay_constant(c, R, fit):
    """Far from the source the point-source flux is ~ exp(-kappa r) / r: d ln(r phi)/dr = -kappa.
    (r^2 phi decays at kappa - 1/r, a few % slower at these depths.)"""
    m = build_mesh(0.0, [R], [1.0], tau_max=0.25)
    sig = np.ones(m.n_cells)
    res = solve_one_group_point_source(m, gauss_legendre(16), sig, c * sig)
    sel = (m.centers > fit[0]) & (m.centers < fit[1])
    slope = np.polyfit(m.centers[sel], np.log(m.centers[sel] * res.phi[sel]), 1)[0]
    assert -slope == pytest.approx(asymptotic_kappa(c)[0], rel=5e-3)


def exact_collided(r, c):
    """Infinite medium, Sigma = 1, unit point source: collided scalar flux by inverting
    phi_hat(k) = L/(1 - c L) - L, L = arctan(k)/k (radial Fourier transform)."""
    def f(k):
        if k < 1e-12:
            return 0.0
        L = np.arctan(k) / k
        return k * (L / (1 - c * L) - L)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v, _ = iquad(f, 0, np.inf, weight="sin", wvar=r, limlst=400)
    return v / (2 * np.pi**2 * r)


RS = np.array([0.5, 1.0, 2.0, 5.0, 10.0])


@pytest.mark.parametrize("c, R, N, tol", [
    (0.9, 40.0, 16, 0.025), (0.99, 120.0, 16, 0.01),   # S16, tau_max 0.25 (ray effect at 10 mfp)
    (0.9, 40.0, 64, 0.005), (0.99, 120.0, 64, 0.005),  # plan target < 0.5 % with S64
    (0.3, 40.0, 64, 0.01),                             # low c: ray effects from the first-collision source
])
def test_exact_green_function(c, R, N, tol):
    tau_max = 0.25 if N == 16 else 0.05
    m = build_mesh(0.0, [R], [1.0], tau_max=tau_max)
    sig = np.ones(m.n_cells)
    res = solve_one_group_point_source(m, gauss_legendre(N), sig, c * sig)
    num = np.exp(np.interp(np.log(RS), np.log(m.centers), np.log(res.col.phi)))
    ex = np.array([exact_collided(r, c) for r in RS])
    np.testing.assert_allclose(num, ex, rtol=tol)


def test_gmres_scaled_passes_deep_buildup():
    """c = 0.99 over 120 mfp with thick cells: the collided flux exceeds one sweep of the
    first-collision source by many decades deep inside (regression for the GMRES scaling)."""
    m = build_mesh(0.0, [120.0], [1.0], tau_max=1.0)
    sig = np.ones(m.n_cells)
    res = solve_one_group_point_source(m, gauss_legendre(16), sig, 0.99 * sig)
    assert res.col.residual <= 1e-8
    assert res.absorption + res.leakage == pytest.approx(1.0, abs=1e-6)
    assert np.all(res.phi > 0)


def test_mesh_cell_values():
    m = Mesh(edges=np.array([0.0, 1.0, 2.0, 3.0]), layer_of_cell=np.array([0, 0, 1]), layer_faces=np.array([0, 2, 3]))
    np.testing.assert_array_equal(m.cell_values([5.0, 7.0]), [5, 5, 7])
    u = uncollided(m, m.cell_values([0.0, 1.0]), 2.0)
    np.testing.assert_allclose(u.crossing, [2, 2, 2, 2 * np.exp(-1)])
