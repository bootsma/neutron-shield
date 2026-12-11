"""Unit tests for tools/quick_check.py (design §14) with synthetic data; no nuclear data."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import quick_check as qc  # noqa: E402


def one_group_kappa(c: float, sigma: float = 1.0) -> float:
    kappa, _, how = qc.asymptotic_kappa(np.array([sigma]), np.array([[c * sigma]]))
    assert how == "mode"
    return kappa


def test_one_group_dispersion_relation():
    # Classic one-group result: c/(2 nu) ln((nu+1)/(nu-1)) = 1, kappa = 1/nu; c = 0.5 -> nu0 = 1.0444
    k = one_group_kappa(0.5)
    assert k == pytest.approx(1 / 1.04440, rel=1e-4)
    assert 0.5 * np.arctanh(k) / k == pytest.approx(1.0, rel=1e-9)
    # Diffusion limit for c -> 1: kappa ~ sqrt(3 (1 - c)) Sigma
    assert one_group_kappa(0.999, 2.0) == pytest.approx(np.sqrt(3 * 0.001) * 2.0, rel=1e-3)


def test_no_scattering_is_uncollided_limited():
    kappa, spec, how = qc.asymptotic_kappa(np.array([0.3]), np.zeros((1, 1)))
    assert how == "uncollided" and kappa == pytest.approx(0.3)
    assert spec.tolist() == [1.0]


def test_downscatter_slowest_group_wins_and_groups_above_source_excluded():
    # ascending: group 0 low energy, group 2 high energy. S[from, to].
    sigma = np.array([1.0, 0.5, 0.2])
    S = np.array([[0.6, 0.0, 0.0],
                  [0.2, 0.25, 0.0],
                  [0.0, 0.05, -0.01]])  # negative transport-corrected diagonal in the top group
    # Source in group 1: group 1 (c=0.5, Sigma=0.5) decays slower than group 0 (c=0.6, Sigma=1)
    k1, spec1, how1 = qc.asymptotic_kappa(sigma, S, top_group=1)
    assert how1 == "mode"
    assert k1 == pytest.approx(0.5 / 1.04440, rel=1e-4)
    assert spec1[2] == 0 and spec1[1] > 0 and spec1[0] > 0
    # Source in group 2: no in-group scattering there, uncollided at Sigma = 0.2 is slowest
    k2, spec2, how2 = qc.asymptotic_kappa(sigma, S, top_group=2)
    assert how2 == "uncollided" and k2 == pytest.approx(0.2)


def test_straight_ahead_and_negative_sigma_tr():
    # one group: straight-ahead kappa = Sigma_t - S_gg
    k, _ = qc.straight_ahead_kappa(np.array([1.0]), np.array([[0.4]]))
    assert k == pytest.approx(0.6)
    # groups below bottom_group are ignored (a slow low-energy mode does not win)
    k, spec = qc.straight_ahead_kappa(np.array([0.01, 1.0]), np.array([[0.0, 0.0], [0.5, 0.4]]), 1, bottom_group=1)
    assert k == pytest.approx(0.6) and spec[0] == 0
    with pytest.raises(ValueError, match="non-positive Sigma"):
        qc.asymptotic_kappa(np.array([0.5, -0.01]), np.zeros((2, 2)))
    # source below the bad group is fine
    assert qc.asymptotic_kappa(np.array([0.5, -0.01]), np.zeros((2, 2)), top_group=0)[0] == pytest.approx(0.5)


def test_supercritical_raises():
    with pytest.raises(ValueError, match="subcritical"):
        qc.asymptotic_kappa(np.array([1.0]), np.array([[1.2]]))


def test_error_factor_and_source_group():
    edges = np.array([1e-5, 1.0, 2e7, 1e9])
    assert qc.source_group(edges, 2e6) == (1, None)
    g, note = qc.source_group(edges, 1e9)
    assert g == 2 and "top group" in note
    r = qc.Result("check1", "c", 2e8, 2, kappa_per_cm=2.3 / 120.0, density_g_cm3=2.3, limited_by="mode",
                  spectrum=np.ones(3), edges=edges, reference_g_cm2=117.0)
    assert r.lambda_g_cm2 == pytest.approx(120.0)
    assert r.ratio == pytest.approx(120 / 117)
    assert r.error_factor(200.0) == pytest.approx(np.exp(2.3 * 200 * (1 / 120 - 1 / 117)))


def _write(path: Path, name: str, density: float, sigma, S, edges):
    with h5py.File(path / f"{name}.h5", "w") as f:
        f["group_edges"] = edges
        f["sigma_tr"] = sigma
        f["nu_scatter_matrix_tc"] = S
        f["sigma_t"] = sigma
        f["nu_scatter_matrix"] = S
        f.attrs["material"] = name
        f.attrs["density_g_cm3"] = density
        f.attrs["group_order"] = "ascending"
        f.attrs["input_sha256"] = json.dumps({"materials": "abc"})


def test_cli_on_synthetic_files(tmp_path, capsys):
    edges = np.array([1e-5, 1e6, 2e7, 1e9])
    sigma = np.array([0.5, 0.1, 0.02])
    S = np.array([[0.4, 0.0, 0.0], [0.05, 0.03, 0.0], [0.0, 0.01, 0.01]])
    _write(tmp_path, "concrete_ordinary", 2.3, sigma, S, edges)
    _write(tmp_path, "water", 1.0, sigma * 2, S * 2, edges)
    md, csvp = tmp_path / "q.md", tmp_path / "q.csv"
    assert qc.main([str(tmp_path), "--md", str(md), "--csv", str(csvp)]) == 0
    text = md.read_text()
    assert "check1" in text and "check2" in text and "polyethylene" in text  # skipped, not found
    rows = csvp.read_text().splitlines()
    assert len(rows) == 1 + 3 * 3  # (2 energies for check 1 + water) x 3 methods
    assert rows[1].split(",")[1] == "tc"
    lam = float(rows[1].split(",")[5])
    k, _, _ = qc.asymptotic_kappa(sigma, S, 2)
    assert lam == pytest.approx(2.3 / k)
