"""Step 3: multigroup solve, upscatter block and particle balance (features/neutron-sim.md)."""

from pathlib import Path

import numpy as np
import pytest
from sim_helpers import EDGES, write_xs

from neutron_sim.load import load_problem
from neutron_sim.mesh import build_mesh, build_problem_mesh
from neutron_sim.multigroup import solve_problem
from neutron_sim.quadrature import gauss_legendre
from neutron_sim.solver import asymptotic_kappa, solve_coupled, solve_one_group_point_source

REPO = Path(__file__).resolve().parents[2]

SIG_T = np.array([2.0, 1.5, 1.0, 0.5])  # ascending groups: thermal first
D_TC = np.array([0.1, 0.2, 0.3, 0.4])
# [from, to]: upscatter 0 -> 1, downscatter, multiplicity > 1 in group 3 (row sum 0.75 > 0.5)
S_FULL = np.array([
    [1.2, 0.3, 0.0, 0.0],
    [0.4, 1.0, 0.0, 0.0],
    [0.2, 0.5, 0.2, 0.0],
    [0.1, 0.2, 0.3, 0.15],
])


def sim_yaml(tmp_path, layers, settings=""):
    geo = "\n".join(f"  - {{name: {n}, thickness: {t}, units: cm}}" for n, t in layers)
    text = ("source:\n  energy_units: MeV\n  energy_edges: [1, 2, 14.1]\n  spectrum: [0.4, 0.6]\n"
            f"geometry:\n{geo}\n" + (f"settings: {{{settings}}}\n" if settings else ""))
    p = tmp_path / "sim.yaml"
    p.write_text(text)
    return p


@pytest.fixture
def mg_dir(tmp_path):
    d = tmp_path / "xs"
    d.mkdir()
    write_xs(d / "full.h5", sigma_t=SIG_T, sigma_tr=SIG_T - D_TC, S=S_FULL, S_tc=S_FULL - np.diag(D_TC))
    write_xs(d / "light.h5", sigma_t=SIG_T / 2, sigma_tr=(SIG_T - D_TC) / 2, S=S_FULL / 2,
             S_tc=(S_FULL - np.diag(D_TC)) / 2)
    return d


def test_balance_upscatter_multiplicity_negative_tc(mg_dir, tmp_path):
    p = load_problem(sim_yaml(tmp_path, [("full", 5), ("light", 10)]), mg_dir)
    r = solve_problem(p)
    assert r.upscatter_top == 1  # group 0 scatters up into group 1
    assert r.negative_tc_diagonal_groups == [2, 3]
    b = r.balance
    assert b.relative_error < 1e-6
    assert b.source == pytest.approx(1.0)
    assert r.crossing_out[:, 0].sum() == pytest.approx(1.0)  # all source neutrons leave r = 0
    assert np.all(r.layer_average_flux > 0) and r.negative_total_cells.sum() == 0
    # N+ - N- at each layer interface = source - net removal inside it
    net = (r.crossing_out - r.crossing_in)[:, r.mesh.layer_faces].sum(axis=0)
    assert net[1] == pytest.approx(1.0 - b.removal_by_layer[0], rel=1e-6)
    assert net[2] == pytest.approx(b.leakage, rel=1e-12)


def test_no_transport_correction_uses_sigma_t(mg_dir, tmp_path):
    p = load_problem(sim_yaml(tmp_path, [("full", 5)], "transport_correction: false"), mg_dir)
    r = solve_problem(p)
    assert r.negative_tc_diagonal_groups == [] and r.balance.relative_error < 1e-6
    p_tc = load_problem(sim_yaml(tmp_path, [("full", 5)]), mg_dir)
    assert solve_problem(p_tc).balance.leakage > r.balance.leakage  # TC: less removal, more leakage


def test_diagonal_matrix_equals_one_group_solves(tmp_path):
    d = tmp_path / "xs"
    d.mkdir()
    write_xs(d / "diag.h5", sigma_t=SIG_T, sigma_tr=SIG_T, S=np.diag([1.0, 0.9, 0.5, 0.2]),
             S_tc=np.diag([1.0, 0.9, 0.5, 0.2]))
    p = load_problem(sim_yaml(tmp_path, [("diag", 8)]), d)
    r = solve_problem(p)
    assert r.upscatter_top == -1
    m, q = build_problem_mesh(p), gauss_legendre(16)
    for g, (st, ss) in enumerate(zip(SIG_T, [1.0, 0.9, 0.5, 0.2])):
        if p.source_groups[g] == 0:
            assert np.all(r.phi[g] == 0)
            continue
        one = solve_one_group_point_source(m, q, np.full(m.n_cells, st), np.full(m.n_cells, ss), S=p.source_groups[g])
        np.testing.assert_allclose(r.phi[g], one.phi, rtol=1e-9, atol=1e-14 * one.phi.max())


def test_pure_absorber_interfaces(tmp_path):
    d = tmp_path / "xs"
    d.mkdir()
    z = np.zeros((4, 4))
    write_xs(d / "abs.h5", sigma_t=SIG_T, sigma_tr=SIG_T, S=z, S_tc=z)
    write_xs(d / "abs2.h5", sigma_t=SIG_T * 3, sigma_tr=SIG_T * 3, S=z, S_tc=z)
    p = load_problem(sim_yaml(tmp_path, [("abs", 2), ("abs2", 1)]), d)
    r = solve_problem(p)
    f = r.mesh.layer_faces
    expected = p.source_groups[:, None] * np.exp(-np.outer(SIG_T, [0, 2, 2 + 3]))
    np.testing.assert_allclose(r.crossing_out[:, f], expected, rtol=1e-12)
    assert np.all(r.phi_col == 0) and np.all(r.crossing_in == 0)


def test_roundoff_upscatter_is_not_a_block(tmp_path):
    d = tmp_path / "xs"
    d.mkdir()
    S = np.tril(S_FULL)
    S[2, 3] = 1e-17 * S[2].sum()  # round-off "upscatter" at high energy
    write_xs(d / "ro.h5", sigma_t=SIG_T, sigma_tr=SIG_T, S=S, S_tc=S)
    r = solve_problem(load_problem(sim_yaml(tmp_path, [("ro", 5)]), d))
    assert r.upscatter_top == -1
    assert 0 < r.removed_upscatter_fraction < 1e-15
    assert r.balance.relative_error < 1e-6


def test_infinite_medium_spectrum_with_upscatter():
    """Uniform source in a large sphere: deep inside, phi = (diag(Sigma) - M^T)^-1 Q, including
    upscatter, multiplicity > 1 and a negative transport-corrected diagonal (coupled block)."""
    sig = SIG_T - D_TC
    M = S_FULL - np.diag(D_TC)
    Q = np.array([0.5, 1.0, 2.0, 1.0])
    m = build_mesh(0.0, [150.0], [sig.max()], tau_max=0.5)  # thermal coupled mode decays slowly
    nc = m.n_cells
    sig_c = np.repeat(sig[:, None], nc, axis=1)
    c = M.sum(axis=1) / sig
    ks = np.repeat((asymptotic_kappa(np.minimum(c, 0.999)) * sig)[:, None], nc, axis=1)
    sol = solve_coupled(m, gauss_legendre(16), sig_c, lambda x: M.T @ x, ks, np.repeat(Q[:, None], nc, axis=1))
    exact = np.linalg.solve(np.diag(sig) - M.T, Q)
    inner = m.centers < 20
    np.testing.assert_allclose(sol.phi[:, inner], np.repeat(exact[:, None], inner.sum(), axis=1), rtol=1e-6)
    assert sol.max_cell_residual < 1e-6


def test_example_real_data():
    d = REPO / "xs_1gev"
    if not (d / "water.h5").is_file():
        pytest.skip(f"{d} not generated")
    p = load_problem(REPO / "examples" / "simulation.yaml", d)
    r = solve_problem(p)
    assert r.balance.relative_error < 1e-6
    assert r.balance.absorption is not None and r.balance.production > 0  # (n,xn) above ~10 MeV
    assert 0 < r.upscatter_top < p.n_groups // 2 and r.group_edges[r.upscatter_top + 1] < 100
    assert np.all(r.layer_average_flux >= 0)
    n_plus = r.crossing_out[:, r.mesh.layer_faces].sum(axis=0)
    assert n_plus[0] == pytest.approx(1.0) and 1 > n_plus[1] > n_plus[2] > 0
