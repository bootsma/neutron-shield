"""Step 5 deterministic verification (features/neutron-sim.md, "Verification").

Fast: void cavity; the Fourier kernel of the exact Green's function (test_sim_transport_1g) against
Ganapol's Benchmark 3.1 table. Slow (pytest -m slow, real xsgen data in xs_1gev/): mesh and S_N convergence,
deep attenuation vs the quick check (tools/quick_check.py asymptotic_kappa).
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from sim_helpers import write_xs
from test_sim_multigroup import D_TC, S_FULL, SIG_T

from neutron_sim.load import load_problem
from neutron_sim.multigroup import solve_problem

REPO = Path(__file__).resolve().parents[2]
XS = REPO / "xs_1gev"


def _sim(tmp_path, body, name="s.yaml"):
    p = tmp_path / name
    p.write_text(body)
    return p


SRC = "source:\n  energy_units: MeV\n  energies: [14.1]\n  spectrum: [1]\n"


def test_cavity_absorber_only_shifts_by_inverse_square(tmp_path):
    """Pure absorber: with a void cavity of radius r0 the crossings at r0 + x equal those at x
    without a cavity, and the flux at r0 + x equals the no-cavity flux at x times (x / (r0 + x))^2."""
    d = tmp_path / "xs"
    d.mkdir()
    z = np.zeros((4, 4))
    write_xs(d / "abs.h5", sigma_t=SIG_T, sigma_tr=SIG_T, S=z, S_tc=z)
    geo = "geometry:\n  - {name: abs, thickness: 6, units: cm}\n"
    r0 = 10.0
    a = solve_problem(load_problem(_sim(tmp_path, SRC + geo, "a.yaml"), d))
    b = solve_problem(load_problem(_sim(tmp_path, SRC.replace("spectrum: [1]\n", f"spectrum: [1]\n  radius: {r0}\n") + geo,
                                         "b.yaml"), d))
    np.testing.assert_allclose(b.crossing_out[:, b.mesh.layer_faces], a.crossing_out[:, a.mesh.layer_faces], rtol=1e-12)
    g = int(np.argmax(a.source))
    x = a.mesh.edges[-1]
    assert b.phi_face[g, -1] == pytest.approx(a.phi_face[g, -1] * (x / (r0 + x)) ** 2, rel=1e-12)


def test_cavity_conserves_particles(tmp_path):
    """Scattering shell around a void cavity: neutrons scattered back into the cavity cross it and
    re-enter (mirror condition); nothing is lost there."""
    d = tmp_path / "xs"
    d.mkdir()
    write_xs(d / "full.h5", sigma_t=SIG_T, sigma_tr=SIG_T - D_TC, S=S_FULL, S_tc=S_FULL - np.diag(D_TC))
    body = SRC.replace("spectrum: [1]\n", "spectrum: [1]\n  radius: 20\n") + "geometry:\n  - {name: full, thickness: 5, units: cm}\n"
    r = solve_problem(load_problem(_sim(tmp_path, body), d))
    assert r.balance.relative_error < 1e-6
    f0 = r.mesh.layer_faces[0]
    # net crossing at the cavity wall = source (what goes in comes back out)
    assert (r.crossing_out[:, f0] - r.crossing_in[:, f0]).sum() == pytest.approx(1.0, rel=1e-6)
    assert r.crossing_in[:, f0].sum() > 0.1  # substantial return current through the cavity


def _real(name):
    if not (XS / f"{name}.h5").is_file():
        pytest.skip(f"{XS} not generated")


@pytest.mark.slow
def test_mesh_and_sn_convergence(tmp_path):
    """Example (water 30 cm + concrete 1 m, 14.1/5/2 MeV bins): halving tau_max and S16 -> S32
    change the interface N+ totals and layer-average totals by < 1 % (measured: < 0.13 %; per
    group < 0.26 % for groups above 1e-3 of the layer maximum)."""
    _real("water")
    base = (REPO / "examples" / "simulation.yaml").read_text().split("settings:")[0]
    out = {}
    for N, tau in ((16, 1.0), (16, 0.5), (32, 1.0)):
        p = _sim(tmp_path, base + f"settings: {{angular_order: {N}, max_cell_optical_thickness: {tau}}}\n")
        r = solve_problem(load_problem(p, XS))
        out[(N, tau)] = (r.crossing_out[:, r.mesh.layer_faces].sum(0)[1:], r.layer_average_flux)
    ref_n, ref_l = out[(16, 1.0)]
    for key in ((16, 0.5), (32, 1.0)):
        n, lay = out[key]
        np.testing.assert_allclose(n, ref_n, rtol=0.01)
        np.testing.assert_allclose(lay.sum(1), ref_l.sum(1), rtol=0.01)
        for k in range(lay.shape[0]):
            sel = ref_l[k] > 1e-3 * ref_l[k].max()
            np.testing.assert_allclose(lay[k][sel], ref_l[k][sel], rtol=0.01)


def _quick_check_kappa(name, e_eV):
    sys.path.insert(0, str(REPO / "tools"))
    from quick_check import asymptotic_kappa, load_xs, source_group

    xs = load_xs(XS / f"{name}.h5")
    g, _ = source_group(xs["edges"], e_eV)
    return asymptotic_kappa(xs["sigma_tr"], xs["S_tc"], g)


def _local_decay(r, lo, hi, power):
    rc, phi = r.mesh.centers, r.phi.sum(0)
    sel = (rc > lo) & (rc < hi)
    return -np.polyfit(rc[sel], np.log(rc[sel] ** power * phi[sel]), 1)[0]


@pytest.mark.slow
@pytest.mark.parametrize("name, e_MeV, R, window, rtol", [
    ("concrete_ordinary", 200.0, 300.0, (120, 220), 0.05),  # measured -2.9 %
    ("water", 2.0, 250.0, (200, 230), 0.01),                # measured +0.2 % (+13 % at 40-70 cm)
])
def test_deep_attenuation_vs_quick_check(tmp_path, name, e_MeV, R, window, rtol):
    """Local decay deep inside a sphere vs the quick check's infinite-medium kappa (same files).
    Both cases are uncollided-limited (kappa = min Sigma_tr up to the source group), so the
    deep flux goes as exp(-kappa r)/r^2 and r^2 phi is fitted; a scattering mode would need r phi."""
    _real(name)
    kappa, _, how = _quick_check_kappa(name, e_MeV * 1e6)
    assert how == "uncollided"
    body = (f"source:\n  energy_units: MeV\n  energies: [{e_MeV}]\n  spectrum: [1]\n"
            f"geometry:\n  - {{name: {name}, thickness: {R}, units: cm}}\n")
    r = solve_problem(load_problem(_sim(tmp_path, body), XS))
    assert r.balance.relative_error < 1e-5
    assert _local_decay(r, *window, power=2) == pytest.approx(kappa, rel=rtol)


# Ganapol, "Analytical Benchmarks for Nuclear Engineering Applications", NEA/DB/DOC(2008)1,
# Table 3.1.1 (last column, error 1e-6): infinite medium, isotropic scattering, c = 0.9, Sigma = 1,
# unit normal beam on the plane x = 0; total scalar flux (uncollided included).
GANAPOL_3_1_1 = {
    -5.0: 1.02506e-01, -4.0: 1.73596e-01, -3.0: 2.94474e-01, -2.0: 5.01677e-01,
    -1.0: 8.66764e-01, -0.01: 1.66724e+00, 0.01: 2.71018e+00, 1.0: 2.17754e+00,
    2.0: 1.42338e+00, 3.0: 8.83953e-01, 4.0: 5.36683e-01, 5.0: 3.22109e-01,
}


def test_fourier_kernel_vs_ganapol():
    """The point-source reference exact_collided inverts L/(1 - cL), L = arctan(k)/k. The same
    kernel gives the beam-source flux phi_hat = 1/(1 + ik) / (1 - cL), which Ganapol tabulates."""
    c = 0.9

    def g(k):
        L = np.arctan(k) / k if k > 1e-12 else 1.0
        return c * L / (1 - c * L)

    for x, ref in GANAPOL_3_1_1.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, _ = quad(lambda k: g(k) / (1 + k * k), 0, np.inf, weight="cos", wvar=abs(x), limlst=400)
            b, _ = quad(lambda k: g(k) * k / (1 + k * k), 0, np.inf, weight="sin", wvar=abs(x),
                        limlst=400)
        total = (a + np.sign(x) * b) / np.pi + (np.exp(-x) if x > 0 else 0.0)
        assert total == pytest.approx(ref, rel=2e-5), x
