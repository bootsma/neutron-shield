import numpy as np
import pytest
from pydantic import ValidationError

from neutron_sim.models import Layer, Settings, Simulation, Source
from neutron_sim.units import to_cm, to_eV


def test_unit_conversion():
    assert to_cm(1, "m") == pytest.approx(100)
    assert to_cm(10, "mm") == pytest.approx(1)
    assert to_cm(1, "inch") == pytest.approx(2.54)
    np.testing.assert_allclose(to_eV([1, 14.1], "MeV"), [1e6, 1.41e7])
    assert to_eV(1, "keV") == pytest.approx(1e3)


@pytest.mark.parametrize("units, msg", [("furlongz", "unknown unit"), ("MeV", "not a length unit"), ("", "not a length")])
def test_bad_length_units(units, msg):
    with pytest.raises(ValueError, match=msg):
        to_cm(1, units)


def test_bad_energy_units():
    with pytest.raises(ValueError, match="not a energy unit"):
        to_eV(1, "cm")


def src(**kw):
    base = dict(energy_units="MeV", energy_edges=[1, 2, 14.1], spectrum=[0.4, 0.6])
    base.update(kw)
    return Source(**base)


def test_source_ok_and_converted():
    s = src(radius=5, radius_units="mm")
    np.testing.assert_allclose(s.edges_eV, [1e6, 2e6, 1.41e7])
    assert s.radius_cm == pytest.approx(0.5)
    assert s.within_bin == "lethargy"
    s = src(energy_edges=None, energies=[2.5, 14.1])
    np.testing.assert_allclose(s.energies_eV, [2.5e6, 1.41e7])


@pytest.mark.parametrize("kw, msg", [
    (dict(energies=[2, 3]), "exactly one of"),
    (dict(energy_edges=None), "exactly one of"),
    (dict(energy_edges=[1, 2]), "expected 3 values"),
    (dict(energy_edges=[1, 3, 2]), "strictly increasing"),
    (dict(energy_edges=[0, 1, 2]), "> 0"),
    (dict(spectrum=[-1, 2]), ">= 0"),
    (dict(spectrum=[0, 0]), "sum must be > 0"),
    (dict(energy_units="cm"), "energy_units"),
    (dict(radius_units="MeV"), "radius_units"),
    (dict(radius=-1), "greater than or equal"),
    (dict(within_bin="flat"), "lethargy"),
    (dict(extra=1), "Extra inputs"),
])
def test_source_errors(kw, msg):
    with pytest.raises(ValidationError, match=msg):
        src(**kw)


def test_source_collects_several_errors():
    with pytest.raises(ValidationError) as e:
        src(energy_edges=[1, 2], spectrum=[-1, 2], energy_units="parsec")
    text = str(e.value)
    assert "expected 3 values" in text and ">= 0" in text and "energy_units" in text


def test_layer():
    la = Layer(name="concrete", thickness=1.5, units="m")
    assert la.thickness_cm == pytest.approx(150)
    for kw, msg in [(dict(thickness=0), "greater than 0"), (dict(units="MeV"), "length unit"),
                    (dict(name="../x"), "plain file stem"), (dict(cells=0), "greater than or equal")]:
        base = dict(name="concrete", thickness=1, units="m") | kw
        with pytest.raises(ValidationError, match=msg):
            Layer(**base)
    with pytest.raises(ValidationError, match="units"):
        Layer(name="a", thickness=1)  # units required


def test_settings():
    s = Settings()
    assert (s.angular_order, s.transport_correction, s.max_cell_optical_thickness, s.tolerance) == (16, True, 1.0, 1e-8)
    with pytest.raises(ValidationError, match="even"):
        Settings(angular_order=7)
    with pytest.raises(ValidationError):
        Settings(tolerance=0)


def test_simulation_radii():
    sim = Simulation(source=src(radius=10), geometry=[
        Layer(name="a", thickness=30, units="cm"), Layer(name="b", thickness=1, units="m")])
    np.testing.assert_allclose(sim.outer_radii_cm, [40, 140])
    with pytest.raises(ValidationError):
        Simulation(source=src(), geometry=[])
