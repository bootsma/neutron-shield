"""Route A vs OpenMC Monte Carlo (design §7.5). Opt-in: ``pytest -m openmc`` (a few minutes).

Each case runs an infinite-medium fixed-source problem (14 MeV + Watt), then collapses
route A with the MC fine-group flux, so both sides share the spectrum. Group quantities
must agree within 3 % or 3 sigma where the MC relative error is < 2 %; P0 matrix
elements carrying >= 5 % of their row must agree within 5 % or 3 sigma for >= 97 % of them.
"""

import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.openmc

CASES = ["h1_free_gas", "water", "o16", "c12", "fe", "concrete_ordinary"]
PARTICLES, BATCHES = 20000, 20


@pytest.fixture(scope="module")
def setup(endf8_xml):
    if shutil.which("openmc") is None:
        pytest.skip("openmc executable not found")
    from pathlib import Path

    from xsgen.generate import prepare_edges
    from xsgen.groups import log_uniform_edges
    from xsgen.materials import load_materials
    from xsgen.providers import CompositeProvider
    from xsgen.providers.openmc_hdf5 import OpenMCHDF5Provider
    from xsgen.verification import reference_cases

    provider = OpenMCHDF5Provider("endf8", (1e-5, 2e7), cross_sections_xml=str(endf8_xml))
    composite = CompositeProvider([provider])
    examples = load_materials(Path(__file__).resolve().parents[1] / "examples" / "materials.yaml")
    edges = prepare_edges(log_uniform_edges(1e-5, 2e7, 100), composite)
    return provider, composite, reference_cases(examples), edges, {}


@pytest.mark.parametrize("case", CASES)
def test_route_a_matches_monte_carlo(setup, case):
    from xsgen.verification import compare, matrix_report, route_a, run_reference

    provider, composite, cases, edges, cache = setup
    mc = run_reference(cases[case], provider, edges, PARTICLES, BATCHES)
    a = route_a(cases[case], composite, mc, cache)
    failures = []
    for c in compare(a, mc):
        assert c.compared.sum() > 40, f"{c.quantity}: too few groups with MC error < 2 %"
        for g in np.where(~c.passed)[0]:
            failures.append(f"{c.quantity} g{g} [{edges[g]:.4g}, {edges[g + 1]:.4g}] eV: "
                            f"A={c.route_a[g]:.5g} MC={c.mc[g]:.5g} ±{c.mc_rel_err[g]:.2%}")
    assert not failures, "\n".join(failures)
    for key, r in matrix_report(a, mc).items():
        assert r["frac_within_5pct_or_3sigma"] >= 0.97, (key, r)
