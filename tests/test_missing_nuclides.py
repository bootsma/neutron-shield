"""options.missing_nuclide_data (error | drop) with synthetic providers (no nuclear data needed)."""
import json

import h5py
import numpy as np
import pytest
from test_generate import WATER, TableProvider, table_type  # noqa: F401 (fixture)

from xsgen.__main__ import main
from xsgen.generate import check_nuclide_coverage, generate_group_xs, prepare_edges
from xsgen.groups import InverseEWeighting, log_uniform_edges
from xsgen.materials import Material
from xsgen.providers import CompositeProvider, ProviderError
from xsgen.providers.config import DataSources

HE_KEYS = {"H1", "O16", "C12", "C13"}  # like JENDL/HE-2007: no H2, O17, O18, B


def composite(policy):
    return CompositeProvider([TableProvider("lo", (1e-5, 2e7)), TableProvider("hi", (2e7, 1e9), keys=HE_KEYS)],
                             missing_nuclide_data=policy)


def material(composition, name="m", basis="atom"):
    return Material.model_validate({"name": name, "density": {"value": 1.0, "units": "g/cm3"},
                                    "fraction_type": basis, "composition": composition})


def test_natural_element_renormalized_keeps_atom_density():
    hi = TableProvider("hi", (2e7, 1e9), keys=HE_KEYS)
    full = WATER.atom_densities()
    dens, notes = WATER.available_atom_densities(hi)
    assert set(dens) == {"H1", "O16"}
    assert dens["H1"] == pytest.approx(full["H1"] + full["H2"], rel=1e-12)
    assert dens["O16"] == pytest.approx(full["O16"] + full["O17"] + full["O18"], rel=1e-12)
    assert len(notes) == 2 and "H2" in notes[0] and "O17, O18" in notes[1]


def test_explicit_nuclide_and_element_without_isotopes_dropped():
    hi = TableProvider("hi", (2e7, 1e9), keys=HE_KEYS)
    dens, notes = material({"H1": 0.1, "C12": 0.8, "B10": 0.1}, basis="weight").available_atom_densities(hi)
    assert set(dens) == {"H1", "C12"} and notes == ["dropped B10 (weight fraction 0.1): no data"]
    dens, notes = material({"B": 4, "C": 1}).available_atom_densities(hi)
    assert set(dens) == {"C12", "C13"}
    assert notes == ["dropped B (weight fraction 0.7826): no data for any of its isotopes"]


def test_provider_with_everything_needs_no_notes():
    dens, notes = WATER.available_atom_densities(TableProvider("lo", (1e-5, 2e7)))
    assert dens == pytest.approx(WATER.atom_densities()) and notes == []


def test_error_policy_lists_every_missing_nuclide_before_computing():
    c = composite("error")
    edges = prepare_edges(log_uniform_edges(1e-5, 1e9, 10), c)
    mats = {"water": WATER, "bpoly": material({"H": 2, "C": 1, "B10": 0.1}, "bpoly")}
    with pytest.raises(ProviderError) as e:
        check_nuclide_coverage(mats, c, edges)
    msg = str(e.value)
    assert "provider 'hi'" in msg and "missing_nuclide_data: drop" in msg
    for part in ("B10 (in bpoly)", "H2 (in water, bpoly)", "O17 (in water)", "O18 (in water)"):
        assert part in msg
    check_nuclide_coverage(mats, c, prepare_edges(log_uniform_edges(1e-5, 2e7, 10), c))  # below 20 MeV: fine


def test_drop_policy_fails_only_when_nothing_is_left():
    c = composite("drop")
    edges = prepare_edges(log_uniform_edges(1e-5, 1e9, 10), c)
    check_nuclide_coverage({"water": WATER}, c, edges)
    with pytest.raises(ProviderError, match="material 'boron' has no nuclide with data"):
        check_nuclide_coverage({"boron": material({"B": 1}, "boron")}, c, edges)


def test_drop_policy_changes_only_the_lacking_provider():
    water = material({"H": 2, "O": 1}, "water")  # no TSL: TableProvider "lo" has none here
    edges = prepare_edges(log_uniform_edges(1e-5, 1e9, 20), composite("drop"))
    r = generate_group_xs(water, composite("drop"), edges, InverseEWeighting(), matrices=False)
    lo, hi = r.parts
    assert lo.composition_notes == [] and set(lo.nuclide_densities) == {"H1", "H2", "O16", "O17", "O18"}
    assert len(hi.composition_notes) == 2 and set(hi.nuclide_densities) == {"H1", "O16"}
    # TableProvider gives every nuclide the same microscopic data, so renormalization keeps Sigma exactly
    full = generate_group_xs(water, CompositeProvider([TableProvider("lo", (1e-5, 2e7)),
                                                       TableProvider("hi", (2e7, 1e9))]),
                             edges, InverseEWeighting(), matrices=False)
    for name in r.xs:
        np.testing.assert_allclose(r.xs[name], full.xs[name], rtol=1e-12)


def test_error_policy_in_generate_names_nuclides():
    edges = prepare_edges(log_uniform_edges(1e-5, 1e9, 10), composite("error"))
    with pytest.raises(ProviderError, match="provider 'hi' has no data for.*H2"):
        generate_group_xs(material({"H": 2, "O": 1}), composite("error"), edges, InverseEWeighting(), matrices=False)


def test_option_validation_and_default():
    spec = {"providers": [{"name": "a", "type": "t", "energy_range": [1, 2]}]}
    assert DataSources.model_validate(spec).options.missing_nuclide_data == "error"
    with pytest.raises(ValueError, match="missing_nuclide_data"):
        DataSources.model_validate({**spec, "options": {"missing_nuclide_data": "ignore"}})


def test_cli_records_policy_and_adjustments(tmp_path, table_type, capsys):  # noqa: F811
    mats = tmp_path / "materials.yaml"
    mats.write_text("materials:\n  water:\n    density: {value: 1.0, units: g/cm3}\n    formula: H2O\n")
    ds = tmp_path / "ds.yaml"
    providers = ("providers:\n"
                 "  - {name: lo, type: table_test, energy_range: [1.0e-5, 2.0e7]}\n"
                 "  - {name: hi, type: table_test, energy_range: [2.0e7, 1.0e9], params: {keys: [H1, O16]}}\n")
    ds.write_text(providers)
    args = [str(mats), "--sources", str(ds), "--out", str(tmp_path / "xs"), "--groups", "10", "--no-matrices"]
    assert main(args) == 1
    assert "missing nuclear data" in capsys.readouterr().err

    ds.write_text(providers + "options: {missing_nuclide_data: drop}\n")
    assert main(args) == 0
    with h5py.File(tmp_path / "xs" / "water.h5") as f:
        assert f.attrs["missing_nuclide_data"] == "drop"
        adj = json.loads(f.attrs["composition_adjustments"])
        assert set(adj) == {"hi"} and len(adj["hi"]) == 2
        assert "A12" in json.loads(f.attrs["assumptions"])
    report = (tmp_path / "xs" / "REPORT.md").read_text()
    assert "| Nuclide coverage | **WARN** |" in report
    assert "- hi [2e+07, 1e+09] eV: H: no data for H2" in report
    assert "| missing_nuclide_data | drop |" in report
