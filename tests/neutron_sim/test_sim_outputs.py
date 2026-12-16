"""Step 4: output files, restart round trip and the negative-values check (features/neutron-sim.md)."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from sim_helpers import write_xs
from test_sim_multigroup import D_TC, S_FULL, SIG_T

from neutron_sim.__main__ import main
from neutron_sim.load import load_problem
from neutron_sim.multigroup import solve_problem
from neutron_sim.outputs import NEGATIVE_WARN_RTOL, negative_values, report_text, write_outputs

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(params=[True, False], ids=["tc", "no_tc"])
def run3(tmp_path, request):
    """Three layers (a, b, a) of synthetic 4-group materials, solved and written; with and without
    transport correction (the synthetic correction is extreme: group 3 has mu-bar ~ 0.8)."""
    d = tmp_path / "xs"
    d.mkdir()
    write_xs(d / "a.h5", sigma_t=SIG_T, sigma_tr=SIG_T - D_TC, S=S_FULL, S_tc=S_FULL - np.diag(D_TC))
    write_xs(d / "b.h5", sigma_t=SIG_T * 2, sigma_tr=(SIG_T - D_TC) * 2, S=S_FULL * 1.5,
             S_tc=(S_FULL - np.diag(D_TC)) * 1.5)
    sim = tmp_path / "three.yaml"
    sim.write_text("source:\n  energy_units: MeV\n  energies: [14.1]\n  spectrum: [2.0]\n"
                   "geometry:\n  - {name: a, thickness: 4, units: cm}\n  - {name: b, thickness: 3, units: cm}\n"
                   "  - {name: a, thickness: 5, units: cm}\n"
                   f"settings: {{transport_correction: {str(request.param).lower()}}}\n")
    p = load_problem(sim, d)
    r = solve_problem(p)
    out = tmp_path / "out"
    files = write_outputs(p, r, out)
    return p, r, out, files, d, tmp_path


def test_files_written(run3):
    p, r, out, files, *_ = run3
    names = sorted(f.name for f in files if f.parent == out)
    assert names == sorted(["source_after_1_a.yaml", "source_after_2_b.yaml", "source_after_3_a.yaml",
                            "results.h5", "layer_flux.csv", "interfaces.csv", "REPORT.md"])
    inputs = sorted(f.name for f in files if f.parent == out / "inputs")
    assert inputs == sorted([p.yaml_path.name, "layer_materials.yaml"])
    assert (out / "inputs" / p.yaml_path.name).read_text() == p.yaml_text
    assert all(f.stat().st_size > 0 for f in files)


def test_hdf5_contents(run3):
    p, r, out, *_ = run3
    with h5py.File(out / "results.h5") as f:
        G = len(f["group_edges"]) - 1
        assert f["layer_average_flux"].shape == (3, G)
        assert f["cell/flux"].shape == (G, r.mesh.n_cells)
        assert f["interface/n_plus"].shape == (G, 4)
        np.testing.assert_allclose(f["interface/n_plus"][:, 0].sum(), 2.0)  # source strength 2
        assert np.isnan(f["interface/flux"][:, 0]).all()  # point source at r = 0
        np.testing.assert_allclose(f["layer_outer_radius_cm"][()], [4, 7, 12])
        assert f["balance"].attrs["relative_error"] < 1e-6
        assert "geometry" in f.attrs["input_yaml"] and f.attrs["group_order"] == "ascending"
        assert set(eval_json(f.attrs["materials"])) == {"a", "b"}
        np.testing.assert_allclose(f["layer_average_flux"][()], r.layer_average_flux)


def eval_json(s):
    import json
    return json.loads(s)


def test_csvs(run3):
    p, r, out, *_ = run3
    lines = (out / "layer_flux.csv").read_text().splitlines()
    assert lines[0] == "layer_index,layer,group,E_low_eV,E_high_eV,flux_per_cm2"
    assert len(lines) == 1 + 3 * 4
    row = lines[1 + 4 + 2].split(",")  # layer 2, group 2
    assert row[:3] == ["2", "b", "2"] and float(row[5]) == pytest.approx(r.layer_average_flux[1, 2], rel=1e-15)
    ilines = (out / "interfaces.csv").read_text().splitlines()
    assert len(ilines) == 1 + 4 * 4 and ilines[1].startswith("0,source,0.0,0,")


def test_report(run3):
    p, r, out, *_ = run3
    text = (out / "REPORT.md").read_text()
    for s in ("## Particle balance", "## Layers", "## Negative values check", "Restart approximation",
              "relative error"):
        assert s in text
    tc = p.simulation.settings.transport_correction
    assert ("Negative transport-corrected diagonals (kept as is) in groups 2–3" in text) == tc


def test_transport_correction_partial_current_artifact(run3):
    """Extreme synthetic transport correction: N- of group 3 (negative TC diagonal) is negative and
    attributed to the transport correction, not the mesh; without TC there are no negatives."""
    p, r, *_ = run3
    neg = negative_values(p, r)
    if not p.simulation.settings.transport_correction:
        assert neg == []
        return
    assert neg and all(n.cause == "transport correction" and n.group == 3 and n.quantity == "n_minus" for n in neg)
    text = report_text(p, r, [])
    assert "comes from the transport correction, not the mesh" in text


def test_restart_round_trip(run3):
    """Restart after layer 1 with layers 2-3: runs, source = N+ after layer 1, and (without
    transport correction) the leakage is at least that of the full run (backscatter into layer 1
    and angular spread are ignored). With the extreme synthetic TC, N+ carries the partial-current
    artifact and the sign is not guaranteed (restart 14 % lower here); only that it runs."""
    p, r, out, files, d, tmp = run3
    tc = str(p.simulation.settings.transport_correction).lower()
    sim = tmp / "restart.yaml"
    sim.write_text("source: out/source_after_1_a.yaml\ngeometry:\n  - {name: b, thickness: 3, units: cm}\n"
                   f"  - {{name: a, thickness: 5, units: cm}}\nsettings: {{transport_correction: {tc}}}\n")
    p2 = load_problem(sim, d)
    np.testing.assert_allclose(p2.source_groups, r.crossing_out[:, r.mesh.layer_faces[1]], rtol=1e-15)
    assert p2.simulation.source.radius_cm == pytest.approx(4.0)
    np.testing.assert_allclose(p2.outer_radii_cm, [7, 12])
    r2 = solve_problem(p2)
    assert r2.balance.relative_error < 1e-6
    if tc == "false":
        assert r2.balance.leakage >= r.balance.leakage


def test_negative_values_check(run3):
    p, r, *_ = run3
    if p.simulation.settings.transport_correction:
        pytest.skip("TC case has its own negatives (test_transport_correction_partial_current_artifact)")
    assert negative_values(p, r) == []
    lay = r.layer_average_flux
    # inject: one negligible and one significant negative value in the layer-average flux
    phi = r.phi_col.copy()
    sl = slice(r.mesh.layer_faces[1], r.mesh.layer_faces[2])
    g_small, g_big = 0, 1
    phi[g_small, sl] -= (lay[1, g_small] + 1e-9 * lay[1].max())
    phi[g_big, sl] -= (lay[1, g_big] + 1e-3 * lay[1].max())
    from dataclasses import replace
    bad = replace(r, phi_col=phi)
    neg = {(n.group, n.warn) for n in negative_values(p, bad) if n.quantity == "layer-average flux"}
    assert neg == {(g_small, False), (g_big, True)}
    text = report_text(p, bad, [])
    assert "**WARNING:**" in text and "max_cell_optical_thickness" in text
    assert NEGATIVE_WARN_RTOL == 1e-6


def test_negative_n_plus_clipped_in_restart_file(run3, tmp_path):
    p, r, *_ = run3
    from dataclasses import replace
    j = r.j_out.copy()
    f1 = r.mesh.layer_faces[1]
    j[0, f1] = -(r.crossing_unc[0, f1] + 1e-12) / r.mesh.areas[f1]  # N+ of group 0 slightly negative
    bad = replace(r, j_out=j)
    out = tmp_path / "neg"
    write_outputs(p, bad, out)
    text = (out / "source_after_1_a.yaml").read_text()
    assert "negative_entries_set_to_zero: {0:" in text
    sim = tmp_path / "r.yaml"
    sim.write_text(f"source: {out / 'source_after_1_a.yaml'}\ngeometry:\n  - {{name: b, thickness: 3, units: cm}}\n")
    p2 = load_problem(sim, run3[4])
    assert p2.source_groups[0] == 0


def test_cli_writes_outputs(run3, capsys):
    p, r, out, files, d, tmp = run3
    assert main([str(p.yaml_path), "-d", str(d), "-o", str(tmp / "cli")]) == 0
    assert "wrote 7 files" in capsys.readouterr().out
    assert (tmp / "cli" / "REPORT.md").is_file()
