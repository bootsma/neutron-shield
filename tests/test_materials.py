import json
import logging
import re
import textwrap
from pathlib import Path

import pytest

from xsgen.materials import Material, MaterialError, load_materials, parse_formula
from xsgen.nuclides import N_A_BARN, molar_mass, natural_isotopes
from xsgen.tsl import TSL

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "materials.yaml"


def write_yaml(tmp_path, text, name="m.yaml"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text))
    return p


def mat(**spec) -> Material:
    spec.setdefault("name", "test")
    spec.setdefault("density", {"value": 1.0, "units": "g/cm3"})
    return Material.model_validate(spec)


def by_element(densities):
    out = {}
    for k, v in densities.items():
        el = k.rstrip("0123456789")
        out[el] = out.get(el, 0.0) + v
    return out


# --------------------------------------------------------------------------- hand calculations


def test_water_atom_densities_match_hand_calculation():
    water = load_materials(EXAMPLES)["water"]
    # Hand calc: M(H2O) = 2*1.008 + 15.999 = 18.015 g/mol
    n_h2o = 1.0 * 0.602214076 / 18.015
    n = by_element(water.atom_densities())
    assert n["H"] == pytest.approx(2 * n_h2o, rel=1e-3)
    assert n["O"] == pytest.approx(n_h2o, rel=1e-3)
    frac = by_element(water.atom_fractions())
    assert frac["H"] == pytest.approx(2 / 3, rel=1e-4)


def test_water_isotopic_split():
    n = load_materials(EXAMPLES)["water"].atom_densities()
    assert set(n) == {"H1", "H2", "O16", "O17", "O18"}
    abundance = dict(natural_isotopes("H"))
    assert n["H2"] / (n["H1"] + n["H2"]) == pytest.approx(abundance["H2"])


def test_b4c_hand_calculation_and_formula_equals_atom_composition():
    b4c = load_materials(EXAMPLES)["b4c"]
    # Hand calc: M(B4C) = 4*10.811 + 12.011 = 55.255 g/mol
    n_mol = 2.52 * 0.602214076 / 55.255
    n = by_element(b4c.atom_densities())
    assert n["B"] == pytest.approx(4 * n_mol, rel=1e-3)
    assert n["C"] == pytest.approx(n_mol, rel=1e-3)
    # Weight fractions: B = 43.244/55.255
    assert b4c.weight_fractions()["B"] == pytest.approx(43.244 / 55.255, rel=1e-3)

    atom = mat(density={"value": 2.52, "units": "g/cm3"}, fraction_type="atom", composition={"B": 4, "C": 1})
    for k, v in b4c.atom_densities().items():
        assert atom.atom_densities()[k] == pytest.approx(v, rel=1e-12)


def test_nuclide_key_uses_own_mass():
    m = mat(fraction_type="weight", composition={"B10": 1.0})
    assert m.atom_densities() == {"B10": pytest.approx(N_A_BARN / 10.012936862)}


def test_weight_to_atom_round_trip():
    w = mat(fraction_type="weight", composition={"Fe": 0.7, "Cr": 0.2, "Ni": 0.1})
    a = by_element(w.atom_fractions())
    back = mat(fraction_type="atom", composition=a)
    for k, v in w.weight_fractions().items():
        assert back.weight_fractions()[k] == pytest.approx(v, rel=1e-10)


def test_atom_fractions_need_not_sum_to_one():
    a = mat(fraction_type="atom", composition={"H": 2, "O": 1})
    b = mat(fraction_type="atom", composition={"H": 0.2, "O": 0.1})
    assert a.atom_densities() == pytest.approx(b.atom_densities())


def test_density_kg_m3():
    a = mat(density={"value": 1000.0, "units": "kg/m3"}, fraction_type="weight", composition={"O": 1.0})
    b = mat(fraction_type="weight", composition={"O": 1.0})
    assert a.atom_densities() == pytest.approx(b.atom_densities())


# --------------------------------------------------------------------------- impurities (A5)


def test_impurity_10ppm_co():
    m = mat(fraction_type="weight", composition={"Fe": 1.0}, impurities={"Co": 10.0})
    w = m.weight_fractions()
    assert w["Co"] == pytest.approx(1.0e-5)
    assert w["Fe"] == pytest.approx(1 - 1.0e-5)
    assert sum(w.values()) == pytest.approx(1.0)


def test_impurity_added_to_existing_element(caplog):
    m = mat(fraction_type="weight", composition={"Fe": 0.5, "Co": 0.5}, impurities={"Co": 100.0})
    with caplog.at_level(logging.INFO, logger="xsgen.materials"):
        w = m.weight_fractions()
    assert w["Co"] == pytest.approx(0.5 * (1 - 1e-4) + 1e-4)
    assert sum(w.values()) == pytest.approx(1.0)
    assert "impurity 'Co'" in caplog.text


def test_impurities_with_atom_basis_and_unchanged_density():
    m = mat(fraction_type="atom", composition={"H": 2, "O": 1}, impurities={"Eu": 1.0})
    w = m.weight_fractions()
    assert w["Eu"] == pytest.approx(1e-6)
    assert sum(w.values()) == pytest.approx(1.0)
    rho = sum(n * molar_mass(k) for k, n in m.atom_densities().items()) / N_A_BARN
    assert rho == pytest.approx(1.0, rel=1e-6)


def test_concrete_example_totals():
    c = load_materials(EXAMPLES)["concrete_ordinary"]
    w = c.weight_fractions()
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["Co"] == pytest.approx(1.0e-5)
    assert w["Eu"] == pytest.approx(1.0e-6)


# --------------------------------------------------------------------------- weight-sum tolerance


def test_weight_sum_off_warns_and_normalizes(caplog):
    with caplog.at_level(logging.WARNING, logger="xsgen.materials"):
        m = mat(fraction_type="weight", composition={"H": 0.2, "O": 0.7})
    assert "normalizing" in caplog.text
    assert sum(m.weight_fractions().values()) == pytest.approx(1.0)


def test_weight_sum_within_tolerance_is_silent(caplog):
    with caplog.at_level(logging.WARNING, logger="xsgen.materials"):
        mat(fraction_type="weight", composition={"H": 0.1119, "O": 0.8881})
    assert caplog.text == ""


def test_weight_tolerance_configurable(tmp_path, caplog):
    p = write_yaml(tmp_path, """
        materials:
          w:
            density: {value: 1.0, units: g/cm3}
            fraction_type: weight
            composition: {H: 0.11, O: 0.885}
    """)
    with caplog.at_level(logging.WARNING, logger="xsgen.materials"):
        load_materials(p, weight_tolerance=1e-2)
    assert caplog.text == ""
    with caplog.at_level(logging.WARNING, logger="xsgen.materials"):
        load_materials(p, weight_tolerance=1e-3)
    assert "normalizing" in caplog.text


# --------------------------------------------------------------------------- validation errors


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"fraction_type": "weight", "composition": {"Xx": 1.0}}, "not a valid GNDS nuclide"),
        ({"fraction_type": "weight", "composition": {"Fe999": 1.0}}, "Unknown nuclide"),
        ({"fraction_type": "weight", "composition": {"fe56": 1.0}}, "not a valid GNDS nuclide"),
        ({"fraction_type": "weight", "composition": {"Fe5": 1.0}}, "smaller than Z"),
        ({"fraction_type": "weight", "composition": {"Tc": 1.0}}, "no naturally occurring"),
        ({"fraction_type": "weight", "composition": {"B": 0.5, "B10": 0.5}}, "both as an element and as nuclide"),
        ({"fraction_type": "weight", "composition": {"B10": 1.0}, "impurities": {"B": 5.0}}, "both as an element"),
        ({"fraction_type": "weight", "composition": {"H": 0.5, "O": 0.0}}, "must be > 0"),
        ({"fraction_type": "weight", "composition": {"H": 0.5, "O": -0.5}}, "must be > 0"),
        ({"fraction_type": "weight", "composition": {"O": 1.0}, "impurities": {"Co": 0}}, "must be > 0"),
        ({"fraction_type": "weight", "composition": {"O": 1.0}, "impurities": {"Co": 1e6}}, ">= 1e6"),
        ({"fraction_type": "weight", "composition": {"O": 1.0}, "density": {"value": 0, "units": "g/cm3"}}, "density must be > 0"),
        ({"fraction_type": "weight", "composition": {"O": 1.0}, "density": {"value": 1, "units": "g/cc"}}, "unknown density units"),
        ({"fraction_type": "weight", "composition": {"O": 1.0}, "temperature": 0}, "temperature must be > 0"),
        ({"fraction_type": "atom", "composition": {"O": 1.0}, "formula": "H2O"}, "exactly one of"),
        ({"fraction_type": "weight"}, "exactly one of"),
        ({"composition": {"O": 1.0}}, "'fraction_type' (weight | atom) is required"),
        ({"fraction_type": "volume", "composition": {"O": 1.0}}, "fraction_type"),
        ({"fraction_type": "weight", "formula": "H2O"}, "atom-basis input"),
        ({"formula": "H2Q"}, "Unknown element 'Q'"),
        ({"formula": "Ca(OH2"}, "Unbalanced parenthesis"),
        ({"fraction_type": "weight", "composition": {"O": 1.0}, "colour": "red"}, "Extra inputs"),
        ({"fraction_type": "weight", "composition": {"B": 1.0},
          "enrichment": {"B": {"nuclides": {"B10": 96}, "type": "wo"}}}, "not supported in v1"),
        ({"name": "bad name", "fraction_type": "weight", "composition": {"O": 1.0}}, "may only contain"),
    ],
)
def test_validation_errors(spec, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        mat(**spec)


@pytest.mark.parametrize(
    "tsl, message",
    [
        ([{"tsl": "H_in_Unobtainium", "applies_to": "H"}], "Input should be"),
        ([{"tsl": "H_in_H2O", "applies_to": "C"}], "cannot apply it to 'C'"),
        ([{"tsl": "Graphite", "applies_to": "C"}], "not in the material"),
        ([{"tsl": "H_in_H2O", "applies_to": "H2"}], "binds ('H1',), not 'H2'"),
        ([{"tsl": "H_in_H2O", "applies_to": "H"}, {"tsl": "H_in_CH2", "applies_to": "H1"}], "two TSL assignments"),
    ],
)
def test_tsl_validation_errors(tsl, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        mat(fraction_type="atom", composition={"H": 2, "O": 1}, thermal_scattering=tsl)


# --------------------------------------------------------------------------- TSL bindings


def test_tsl_bindings_after_expansion():
    water = load_materials(EXAMPLES)["water"]
    bindings = water.tsl_bindings(water.atom_densities())
    assert bindings == {"H1": TSL.H_IN_H2O, "O16": TSL.O_IN_H2O, "O17": TSL.O_IN_H2O, "O18": TSL.O_IN_H2O}
    # H2 in natural hydrogen stays free gas


class ElementalCarbon:
    def has(self, key):
        return key == "C"


def test_provider_with_elemental_data_keeps_element():
    poly = load_materials(EXAMPLES)["polyethylene"]
    n = poly.atom_densities(ElementalCarbon())
    assert "C" in n and "C12" not in n
    assert n["C"] == pytest.approx(sum(v for k, v in poly.atom_densities().items() if k.startswith("C1")))


def test_tsl_on_elemental_key_is_error():
    g = mat(fraction_type="weight", composition={"C": 1.0}, thermal_scattering=[{"tsl": "Graphite", "applies_to": "C"}])
    with pytest.raises(MaterialError, match="needs isotopic data"):
        g.tsl_bindings(g.atom_densities(ElementalCarbon()))


# --------------------------------------------------------------------------- formula parser


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("H2O", {"H": 2, "O": 1}),
        ("B4C", {"B": 4, "C": 1}),
        ("Ca(OH)2", {"Ca": 1, "O": 2, "H": 2}),
        ("CaCO3", {"Ca": 1, "C": 1, "O": 3}),
        ("Fe2O3", {"Fe": 2, "O": 3}),
        ("Li0.5H0.5", {"Li": 0.5, "H": 0.5}),
    ],
)
def test_parse_formula(formula, expected):
    assert parse_formula(formula) == expected


# --------------------------------------------------------------------------- file loading


def test_examples_load():
    materials = load_materials(EXAMPLES)
    assert set(materials) == {"water", "polyethylene", "borated_poly_enriched", "b4c", "concrete_ordinary"}
    for m in materials.values():
        assert sum(m.weight_fractions().values()) == pytest.approx(1.0)
        assert all(n > 0 for n in m.atom_densities().values())


def test_json_equivalent_to_yaml(tmp_path):
    y = write_yaml(tmp_path, """
        materials:
          water:
            density: {value: 1.0, units: g/cm3}
            fraction_type: atom
            composition: {H: 2, O: 1}
    """)
    j = tmp_path / "m.json"
    j.write_text(json.dumps({"materials": {"water": {
        "density": {"value": 1.0, "units": "g/cm3"}, "fraction_type": "atom", "composition": {"H": 2, "O": 1}}}}))
    assert load_materials(y)["water"] == load_materials(j)["water"]


def test_yaml_12_keeps_no_as_string(tmp_path):
    p = write_yaml(tmp_path, """
        materials:
          nobelium:
            density: {value: 9.9, units: g/cm3}
            fraction_type: weight
            composition: {No259: 1.0}
            source: No
    """)
    assert load_materials(p)["nobelium"].source == "No"


def test_duplicate_yaml_key_is_error(tmp_path):
    p = write_yaml(tmp_path, """
        materials:
          w:
            density: {value: 1.0, units: g/cm3}
            fraction_type: weight
            composition: {H: 0.5, H: 0.5}
    """)
    with pytest.raises(Exception, match="(?i)duplicate"):
        load_materials(p)


def test_error_names_file_and_material(tmp_path):
    p = write_yaml(tmp_path, """
        materials:
          broken:
            density: {value: 1.0, units: g/cm3}
            fraction_type: weight
            composition: {Xx: 1.0}
    """)
    with pytest.raises(MaterialError, match="material 'broken'"):
        load_materials(p)


@pytest.mark.parametrize("text", ["foo: 1\n", "materials: [1, 2]\n", "materials: {}\nextra: 1\n"])
def test_bad_top_level(tmp_path, text):
    p = tmp_path / "m.yaml"
    p.write_text(text)
    with pytest.raises(MaterialError, match="top level"):
        load_materials(p)
