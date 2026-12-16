import logging

import numpy as np
import pytest

from xsgen.groups import (
    FlatWeighting,
    GroupError,
    InverseEWeighting,
    TabulatedWeighting,
    collapse,
    collapse_sums,
    force_boundaries,
    log_uniform_edges,
    make_weighting,
    read_group_edges,
    refine_grid,
)

EDGES = log_uniform_edges(1e-5, 1e9, 100)


def weightings():
    e = np.geomspace(1e-6, 2e9, 50)
    return [InverseEWeighting(), FlatWeighting(), TabulatedWeighting(e, 1 / np.sqrt(e) + 1e-3)]


def grid_for(edges, extra=()):
    return np.unique(np.concatenate([refine_grid(edges, 5), edges, np.asarray(extra, float)]))


@pytest.mark.parametrize("w", weightings(), ids=lambda w: w.name)
def test_constant_sigma_gives_constant_groups(w):
    grid = grid_for(EDGES, w.breakpoints(EDGES[0], EDGES[-1]))
    np.testing.assert_allclose(collapse(grid, np.full(grid.size, 7.3), EDGES, w), 7.3, rtol=1e-12)


def test_inverse_e_exact_for_linear_sigma():
    # sigma = a + b E on one group [E1, E2], w = 1/E:
    # int = a ln(E2/E1) + b (E2 - E1); denominator ln(E2/E1)
    e1, e2, a, b = 2.0, 50.0, 3.0, 0.4
    edges = np.array([e1, e2])
    grid = np.array([e1, e2])  # sigma exactly linear: two points suffice
    expected = (a * np.log(e2 / e1) + b * (e2 - e1)) / np.log(e2 / e1)
    assert collapse(grid, a + b * grid, edges, InverseEWeighting())[0] == pytest.approx(expected, rel=1e-13)


def test_inverse_e_small_intervals_stable():
    edges = np.array([1.0, 1.0 + 1e-9])
    grid = np.linspace(edges[0], edges[1], 7)
    assert collapse(grid, 2.0 + grid, edges, InverseEWeighting())[0] == pytest.approx(3.0, rel=1e-8)


def test_one_over_v_against_fine_quadrature():
    edges = log_uniform_edges(1e-5, 10.0, 6)
    grid = grid_for(edges)
    sigma_fn = lambda e: 100 / np.sqrt(e)  # noqa: E731
    fine = np.union1d(np.geomspace(edges[0], edges[-1], 400001), grid)  # keep the lin-lin kinks
    lin = np.interp(fine, grid, sigma_fn(grid))  # same lin-lin representation
    for w, wfn in ((InverseEWeighting(), lambda e: 1 / e), (FlatWeighting(), lambda e: np.ones_like(e))):
        got = collapse(grid, sigma_fn(grid), edges, w)
        for g in range(len(edges) - 1):
            m = (fine >= edges[g]) & (fine <= edges[g + 1])
            ref = np.trapezoid(lin[m] * wfn(fine[m]), fine[m]) / np.trapezoid(wfn(fine[m]), fine[m])
            assert got[g] == pytest.approx(ref, rel=1e-6)


def test_tabulated_weighting_exact_for_linear_product():
    w = TabulatedWeighting(np.array([1.0, 3.0]), np.array([2.0, 4.0]))  # w = 1 + E
    edges = np.array([1.0, 3.0])
    grid = np.array([1.0, 3.0])
    # int (E)(1+E) dE from 1 to 3 = [E^2/2 + E^3/3] = 4 + 26/3 ; int (1+E) = 2 + 4
    assert collapse(grid, grid, edges, w)[0] == pytest.approx((4 + 26 / 3) / 6)


def test_flat_equals_tabulated_constant():
    grid = grid_for(EDGES)
    sigma = 1 + np.sin(np.log(grid))
    t = TabulatedWeighting(np.array([1e-6, 2e9]), np.array([1.0, 1.0]))
    np.testing.assert_allclose(collapse(grid, sigma, EDGES, FlatWeighting()), collapse(grid, sigma, EDGES, t), rtol=1e-12)


def test_multiple_reactions_at_once_and_linearity():
    grid = grid_for(EDGES)
    s1, s2 = 1 + grid**0.1, 5 / (1 + grid)
    both = collapse(grid, np.stack([s1, s2, s1 + s2]), EDGES, InverseEWeighting())
    np.testing.assert_allclose(both[2], both[0] + both[1], rtol=1e-12)


def test_sums_from_disjoint_ranges_add_up():
    edges = log_uniform_edges(1e-5, 1e9, 20)
    edges = force_boundaries(edges, [2e7])
    grid = grid_for(edges)
    sigma = 2 + np.cos(np.log(grid))
    w = InverseEWeighting()
    full = collapse(grid, sigma, edges, w)
    lo, hi = grid <= 2e7, grid >= 2e7
    n1, d1 = collapse_sums(grid[lo], sigma[lo], edges, w)
    n2, d2 = collapse_sums(grid[hi], sigma[hi], edges, w)
    np.testing.assert_allclose((n1 + n2) / (d1 + d2), full, rtol=1e-12)


def test_grid_missing_edge_is_error():
    edges = np.array([1.0, 2.0, 4.0])
    with pytest.raises(GroupError, match="every group edge"):
        collapse(np.array([1.0, 3.0, 4.0]), np.ones(3), edges, FlatWeighting())


def test_grid_not_spanning_is_error():
    with pytest.raises(GroupError, match="does not span"):
        collapse(np.array([1.0, 2.0]), np.ones(2), np.array([1.0, 2.0, 4.0]), FlatWeighting())


# --------------------------------------------------------------------------- edges


def test_log_uniform_edges():
    e = log_uniform_edges(1e-5, 1e9, 100)
    assert e.size == 101 and e[0] == 1e-5 and e[-1] == 1e9
    np.testing.assert_allclose(np.diff(np.log(e)), np.log(1e14) / 100)


def test_force_boundary_moves_nearest_edge(caplog):
    e = log_uniform_edges(1e-5, 1e9, 100)
    with caplog.at_level(logging.INFO, logger="xsgen.groups"):
        f = force_boundaries(e, [2e7])
    assert 2e7 in f and f.size == e.size
    assert np.all(np.diff(f) > 0)
    assert "moved" in caplog.text


def test_force_boundary_already_edge_or_outside_untouched():
    e = np.array([1.0, 10.0, 100.0])
    np.testing.assert_array_equal(force_boundaries(e, [10.0, 1e3, 0.1]), e)


def test_force_boundary_inserts_when_nearest_is_endpoint():
    f = force_boundaries(np.array([1.0, 1000.0]), [2.0])
    np.testing.assert_array_equal(f, [1.0, 2.0, 1000.0])


def test_read_group_edges(tmp_path):
    p = tmp_path / "edges.txt"
    p.write_text("# edges in eV\n1e-5 1e-3\n1.0\n2e7\n")
    np.testing.assert_array_equal(read_group_edges(p), [1e-5, 1e-3, 1.0, 2e7])
    p.write_text("1.0\n0.5\n")
    with pytest.raises(GroupError, match="ascending"):
        read_group_edges(p)


def test_weighting_factory_and_file(tmp_path):
    assert make_weighting("1/E").name == "1/E"
    with pytest.raises(GroupError, match="unknown weighting"):
        make_weighting("maxwell")
    with pytest.raises(GroupError, match="needs a weighting file"):
        make_weighting("file")
    p = tmp_path / "phi.txt"
    p.write_text("# E phi\n1e-5 1.0\n1e9 2.0\n")
    w = make_weighting("file", p)
    assert w.metadata()["weighting_source"] == str(p)
    with pytest.raises(GroupError, match="covers"):
        w.breakpoints(1e-6, 1e9)


def test_tabulated_weighting_cache_key_depends_on_data():
    from xsgen.groups import TabulatedWeighting

    e = np.array([1.0, 10.0])
    a, b = TabulatedWeighting(e, np.array([1.0, 2.0]), "x"), TabulatedWeighting(e, np.array([1.0, 3.0]), "x")
    assert a.metadata() == b.metadata() and a.cache_key() != b.cache_key()
    assert a.cache_key() == TabulatedWeighting(e, np.array([1.0, 2.0]), "y").cache_key()
