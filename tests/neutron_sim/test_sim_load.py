from pathlib import Path

import numpy as np
import pytest

from neutron_sim.__main__ import main
from neutron_sim.load import InputError, load_problem
from neutron_sim.xsdata import load_material, load_materials

from sim_helpers import EDGES, SIM, write_xs

REPO = Path(__file__).resolve().parents[2]


def errors_of(path, data_dir):
    with pytest.raises(InputError) as e:
        load_problem(path, data_dir)
    return e.value.errors


def test_load_ok(xs_dir, write_sim):
    p = load_problem(write_sim(), xs_dir)
    np.testing.assert_allclose(p.group_edges, EDGES)
    np.testing.assert_allclose(p.outer_radii_cm, [30, 80])
    np.testing.assert_allclose(p.source_groups, [0, 0, 0, 1])
    assert set(p.materials) == {"mat_a", "mat_b"} and p.source_file is None
    assert len(p.materials["mat_a"].sha256) == 64


def test_material_file_errors(tmp_path):
    assert "file not found" in load_material("nope", tmp_path)[1][0]
    write_xs(tmp_path / "noTC.h5", skip=("nu_scatter_matrix_tc",))
    assert "missing dataset(s) nu_scatter_matrix_tc" in load_material("noTC", tmp_path)[1][0]
    write_xs(tmp_path / "desc.h5", group_order="descending")
    assert "expected 'ascending'" in load_material("desc", tmp_path)[1][0]
    write_xs(tmp_path / "neg.h5", sigma_tr=[1, -0.1, 0, 1])
    errs = load_material("neg", tmp_path)[1]
    assert "sigma_tr <= 0 in group(s) [1, 2]" in errs[0]
    assert load_material("neg", tmp_path, transport_correction=False)[1] == []  # sigma_t is what is used
    write_xs(tmp_path / "shape.h5", S=np.zeros((3, 3)), S_tc=np.zeros((4, 4)))
    assert "nu_scatter_matrix has shape (3, 3)" in load_material("shape", tmp_path)[1][0]
    (tmp_path / "junk.h5").write_text("not hdf5")
    assert "cannot read as HDF5" in load_material("junk", tmp_path)[1][0]


def test_mismatched_group_edges(xs_dir):
    write_xs(xs_dir / "other.h5", edges=np.array([1e-5, 1.0, 1e3, 1e6, 1.5e7]))
    _, errs = load_materials(["mat_a", "other", "mat_a"], xs_dir)
    assert len(errs) == 1 and "group_edges differ from 'mat_a'" in errs[0]


def test_all_errors_listed_together(xs_dir, write_sim):
    text = SIM.replace("units: m}", "units: MeV}").replace("name: mat_a", "name: missing") \
              .replace("[1, 2, 14.1]", "[1, 2, 30]") + "settings: {angular_order: 5, bogus: 1}\n"
    errs = errors_of(write_sim(text), xs_dir)
    joined = "\n".join(errs)
    assert "geometry[1] (mat_b): units: unit 'MeV' is not a length unit" in joined
    assert "material 'missing': file not found" in joined
    assert "settings.angular_order: angular_order must be even" in joined
    assert "settings.bogus: Extra inputs are not permitted" in joined
    assert len(errs) == 4  # spectrum range is checked only once the source and groups are valid


def test_spectrum_outside_groups(xs_dir, write_sim):
    errs = errors_of(write_sim(SIM.replace("[1, 2, 14.1]", "[1, 2, 30]")), xs_dir)
    assert len(errs) == 1 and "source bin 1" in errs[0] and "outside the group range" in errs[0]


def test_yaml_errors(xs_dir, write_sim):
    assert "invalid YAML" in errors_of(write_sim("source: [1,\n"), xs_dir)[0]
    assert "expected a mapping" in errors_of(write_sim("- 1\n"), xs_dir)[0]
    assert "cannot read" in errors_of(xs_dir / "none.yaml", xs_dir)[0]
    errs = errors_of(write_sim("geometry: []\n"), xs_dir)
    assert any(e.startswith("source: Field required") for e in errs)
    assert any(e.startswith("geometry: List should have at least 1 item") for e in errs)


RESTART = """\
source:
  energy_units: eV
  energy_edges: [1.0e-5, 1.0, 1000.0, 1.0e6, 2.0e7]
  spectrum: [0.01, 0.02, 0.03, 0.04]
  radius: 30
  radius_units: cm
metadata: {written_by: test, after_layer: 1}
"""


def test_restart_source_file(xs_dir, write_sim):
    write_sim(RESTART, name="source_after_1_mat_a.yaml")
    sim = write_sim("source: source_after_1_mat_a.yaml\ngeometry:\n  - {name: mat_b, thickness: 50, units: cm}\n")
    p = load_problem(sim, xs_dir)
    assert p.source_file.name == "source_after_1_mat_a.yaml"
    np.testing.assert_allclose(p.source_groups, [0.01, 0.02, 0.03, 0.04])
    np.testing.assert_allclose(p.outer_radii_cm, [80])


def test_restart_source_file_errors(xs_dir, write_sim):
    errs = errors_of(write_sim("source: missing.yaml\ngeometry:\n  - {name: mat_b, thickness: 5, units: cm}\n"), xs_dir)
    assert len(errs) == 1 and errs[0].startswith("source file: cannot read")
    write_sim(RESTART.replace("radius: 30", "radius: -3").replace("metadata", "extra"), name="bad.yaml")
    errs = errors_of(write_sim("source: bad.yaml\ngeometry:\n  - {name: mat_b, thickness: 5, units: cm}\n"), xs_dir)
    assert len(errs) == 2 and all(e.startswith("source file ") for e in errs)


def test_cli(xs_dir, write_sim, capsys):
    assert main([str(write_sim()), "-d", str(xs_dir), "--check"]) == 0
    assert "inputs OK" in capsys.readouterr().out
    assert main([str(write_sim()), "-d", str(xs_dir / "none")]) == 1
    err = capsys.readouterr().err
    assert "2 input error(s), nothing computed" in err and "mat_b" in err
    assert main([str(write_sim()), "-d", str(xs_dir), "-o", str(xs_dir.parent / "out")]) == 0
    out = capsys.readouterr().out
    assert "relative error" in out and "mat_b" in out and "N+ (out)" in out


@pytest.mark.parametrize("data_dir", ["xs_out", "xs_1gev"])
def test_example_with_real_data(data_dir):
    d = REPO / data_dir
    if not (d / "water.h5").is_file():
        pytest.skip(f"{d} not generated")
    p = load_problem(REPO / "examples" / "simulation.yaml", d)
    assert p.source_groups.sum() == pytest.approx(1.0)
    assert p.n_groups in (100, 112)
    for m in p.materials.values():  # thermal upscatter only (round-off entries ignored)
        assert 0 < m.group_edges[m.upscatter_groups.max()] < 100


def test_upscatter_ignores_roundoff(tmp_path):
    S = np.diag([1.0, 1.0, 1.0, 1.0])
    S[0, 1], S[2, 3] = 0.1, 1e-17
    write_xs(tmp_path / "up.h5", S=S)
    assert load_material("up", tmp_path)[0].upscatter_groups.tolist() == [0]
