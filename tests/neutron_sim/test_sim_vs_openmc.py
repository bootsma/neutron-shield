"""neutron-sim vs OpenMC multi-group on the same xsgen data (pytest -m openmc; ~1 min).

Same transport problem (P0, no transport correction), so the S_N solution must agree with Monte
Carlo within max(2 %, 3 sigma) for the sums over groups and max(2 %, 4 sigma) per group,
wherever sigma_MC < 2 % (neutron_sim/verify_openmc.py).
The continuous-energy comparison and the larger cases: tools/sim_openmc_compare.py.
"""

import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.openmc

XS = Path(__file__).resolve().parents[2] / "xs_out"


@pytest.mark.parametrize("name", ["water_14", "water_concrete_watt"])
def test_vs_openmc_mg(name, tmp_path):
    if shutil.which("openmc") is None:
        pytest.skip("openmc executable not found")
    if not (XS / "water.h5").exists() or not (XS / "concrete_ordinary.h5").exists():
        pytest.skip(f"xsgen files not built in {XS}")
    from neutron_sim.verify_openmc import CASES, compare, run_neutron_sim, run_openmc, summary

    case = CASES[name]
    sim = run_neutron_sim(case, XS)
    mc = run_openmc(case, XS, "mg", particles=25_000, batches=20, workdir=tmp_path)
    rows = compare(sim, mc)
    bad = [r for r in rows if r.ok is False]
    assert not bad, summary(rows)
    totals = [r for r in rows if r.group is None and r.ok is not None]
    assert totals, "no total was checked (MC too noisy)"
