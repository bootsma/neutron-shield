"""End-to-end pipeline with synthetic providers (no nuclear data needed)."""

import json

import h5py
import numpy as np
import pytest

from xsgen.__main__ import main
from xsgen.generate import generate_group_xs, prepare_edges
from xsgen.groups import FlatWeighting, InverseEWeighting, log_uniform_edges
from xsgen.materials import Material
from xsgen.nuclides import is_element
from xsgen.providers import CompositeProvider, CrossSectionProvider, ProviderError
from xsgen.providers.base import _REGISTRY, register
from xsgen.reactions import Reaction
from xsgen.tsl import TSL


class TableProvider(CrossSectionProvider):
    """Lin-lin tables: elastic = el_scale * f(E), capture = 1/v, nonelastic = 0.5 above 1 MeV."""

    def __init__(self, name, energy_range, el_scale=1.0, tsl=(), keys=None):
        super().__init__(name, energy_range)
        self.el_scale = el_scale
        self.tsl = {TSL(t) for t in tsl}
        self.keys = keys
        self.grid = np.unique(np.concatenate([np.geomspace(self.emin, self.emax, 37), [1e6, 1e6 * (1 + 1e-9)]]))
        self.grid = self.grid[(self.grid >= self.emin) & (self.grid <= self.emax)]

    def has(self, key):
        return not is_element(key) and (self.keys is None or key in self.keys)

    def has_tsl(self, tsl):
        return tsl in self.tsl

    def supported_reactions(self):
        return set(Reaction)

    def _table(self, reaction, tsl):
        g = self.grid
        el = self.el_scale * (2 + np.sin(np.log(g))) * (3.0 if tsl else 1.0)
        cap = 1.0 / np.sqrt(g)
        nonel = np.where(g > 1e6, 0.5, 0.0) + cap
        return {Reaction.ELASTIC: el, Reaction.CAPTURE: cap, Reaction.NONELASTIC: nonel,
                Reaction.TOTAL: el + nonel, Reaction.ABSORPTION: cap, Reaction.INELASTIC: nonel - cap}[reaction]

    def micro(self, key, reaction, energy, temperature=293.6, tsl=None):
        energy = self._check_energies(energy)
        return np.interp(energy, self.grid, self._table(reaction, tsl))

    def energy_grid(self, key, temperature=293.6, tsl=None):
        return self.grid


WATER = Material.model_validate({
    "name": "water", "density": {"value": 1.0, "units": "g/cm3"}, "fraction_type": "atom",
    "composition": {"H": 2, "O": 1}, "thermal_scattering": [{"tsl": "H_in_H2O", "applies_to": "H"}],
})


def composite(tsl=(TSL.H_IN_H2O,)):
    return CompositeProvider([TableProvider("lo", (1e-5, 2e7), tsl=tsl), TableProvider("hi", (2e7, 1e9), el_scale=2.0)])


def test_end_to_end_consistency():
    c = composite()
    edges = prepare_edges(log_uniform_edges(1e-5, 1e9, 100), c)
    assert 2e7 in edges
    r = generate_group_xs(WATER, c, edges, InverseEWeighting(), matrices=False)
    np.testing.assert_allclose(r.xs["sigma_t"], r.xs["sigma_elastic"] + r.xs["sigma_nonelastic"], rtol=1e-12)
    assert (r.xs["sigma_capture"] <= r.xs["sigma_nonelastic"] * (1 + 1e-12)).all()
    assert [p.provider for p in r.parts] == ["lo", "hi"]
    assert r.parts[0].tsl == {"H1": "H_in_H2O"} and r.parts[1].tsl == {}


def test_macroscopic_equals_sum_n_sigma():
    c = CompositeProvider([TableProvider("lo", (1e-5, 2e7))])
    m = Material.model_validate({"name": "o", "density": {"value": 1.0, "units": "g/cm3"},
                                 "fraction_type": "weight", "composition": {"O16": 1.0}})
    edges = log_uniform_edges(1e-5, 2e7, 10)
    r = generate_group_xs(m, c, edges, FlatWeighting(), points_per_group=0, matrices=False)
    n = m.atom_densities()["O16"]
    # capture 1/sqrt(E) collapsed with flat weighting on the provider's lin-lin grid
    p = c.providers[0]
    grid = np.unique(np.concatenate([p.grid, edges]))
    from xsgen.groups import collapse
    np.testing.assert_allclose(r.xs["sigma_capture"], n * collapse(grid, np.interp(grid, p.grid, 1 / np.sqrt(p.grid)),
                                                                     edges, FlatWeighting()), rtol=1e-12)


def test_tsl_missing_is_error_unless_fallback():
    c = composite(tsl=())
    edges = prepare_edges(log_uniform_edges(1e-5, 1e9, 20), c)
    with pytest.raises(ProviderError, match="lacks TSL 'H_in_H2O'"):
        generate_group_xs(WATER, c, edges, InverseEWeighting(), matrices=False)
    r = generate_group_xs(WATER, c, edges, InverseEWeighting(), allow_free_gas_fallback=True, matrices=False)
    assert r.parts[0].tsl_fallbacks == ["H1"]


def test_tsl_changes_only_low_energy_groups():
    edges = prepare_edges(log_uniform_edges(1e-5, 1e9, 50), composite())
    bound = generate_group_xs(WATER, composite(), edges, InverseEWeighting(), matrices=False)
    free = generate_group_xs(WATER, composite(tsl=()), edges, InverseEWeighting(), allow_free_gas_fallback=True, matrices=False)
    hi = edges[:-1] >= 2e7
    np.testing.assert_allclose(bound.xs["sigma_t"][hi], free.xs["sigma_t"][hi])
    assert (bound.xs["sigma_t"][~hi] > free.xs["sigma_t"][~hi]).all()  # synthetic TSL applies at all E < 2e7


def test_missing_nuclide_in_provider():
    c = CompositeProvider([TableProvider("lo", (1e-5, 2e7), keys={"H1", "H2"})])
    with pytest.raises(ProviderError, match="no data for.*O16"):
        generate_group_xs(WATER, c, log_uniform_edges(1e-5, 2e7, 5), InverseEWeighting(), matrices=False)


def test_edges_outside_coverage():
    with pytest.raises(ProviderError, match="not covered"):
        prepare_edges(log_uniform_edges(1e-5, 2e9, 5), composite())


# --------------------------------------------------------------------------- CLI + HDF5


@pytest.fixture
def table_type():
    register("table_test")(TableProvider)
    yield
    del _REGISTRY["table_test"]


def test_cli_writes_hdf5(tmp_path, table_type):
    mats = tmp_path / "materials.yaml"
    mats.write_text(
        "materials:\n"
        "  water:\n"
        "    density: {value: 1.0, units: g/cm3}\n"
        "    formula: H2O\n"
        "    thermal_scattering: [{tsl: H_in_H2O, applies_to: H}]\n"
        "  steel:\n"
        "    density: {value: 7.9, units: g/cm3}\n"
        "    fraction_type: weight\n"
        "    composition: {Fe: 0.7, Cr: 0.2, Ni: 0.1}\n"
        "    impurities: {Co: 10.0}\n"
    )
    ds = tmp_path / "ds.yaml"
    ds.write_text(
        "providers:\n"
        "  - {name: lo, type: table_test, energy_range: [1.0e-5, 2.0e7], params: {tsl: [H_in_H2O]}}\n"
        "  - {name: hi, type: table_test, energy_range: [2.0e7, 1.0e9]}\n"
    )
    out = tmp_path / "xs"
    assert main([str(mats), "--sources", str(ds), "--out", str(out), "--groups", "40", "--no-matrices"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["REPORT.md", "steel.h5", "water.h5"]
    report = (out / "REPORT.md").read_text()
    assert "## Material `steel`" in report and "## Material `water`" in report
    assert "Checks: 0 FAIL" in report and "python -m xsgen" not in report  # run via main(), not -m
    assert "Co59" in report and "A11" in report

    with h5py.File(out / "steel.h5") as f:
        edges = f["group_edges"][()]
        assert edges.size == 41 and edges[0] == 1e-5 and edges[-1] == 1e9 and 2e7 in edges
        for name in ("sigma_t", "sigma_elastic", "sigma_nonelastic", "sigma_capture"):
            assert f[name].shape == (40,) and (f[name][()] >= 0).all()
            assert f[name].attrs["units"] == "1/cm"
        assert set(f["nuclide_densities"]) == {"lo", "hi"}
        assert "Co59" in [n.decode() for n in f["nuclide_densities/lo/nuclides"][()]]
        a = f.attrs
        assert a["material"] == "steel" and a["group_order"] == "ascending"
        assert set(json.loads(a["assumptions"])) == {f"A{i}" for i in range(1, 12)}
        assert set(json.loads(a["input_sha256"])) == {"materials", "data_sources"}
        assert json.loads(a["weighting"])["weighting"] == "1/E"
        assert list(a["library_boundaries_eV"]) == [2e7]
    with h5py.File(out / "water.h5") as f:
        assert json.loads(f.attrs["tsl"])["lo"] == {"H1": "H_in_H2O"}


def test_cli_subset_and_errors(tmp_path, table_type, capsys):
    mats = tmp_path / "m.yaml"
    mats.write_text("materials:\n  o:\n    density: {value: 1.0, units: g/cm3}\n    formula: O2\n")
    ds = tmp_path / "ds.yaml"
    ds.write_text("providers:\n  - {name: lo, type: table_test, energy_range: [1.0e-5, 2.0e7]}\n")
    assert main([str(mats), "--sources", str(ds), "--out", str(tmp_path), "--materials", "nope", "--no-matrices"]) == 1
    assert "unknown materials" in capsys.readouterr().err
    assert main([str(mats), "--sources", str(ds), "--out", str(tmp_path), "--emax", "1e9", "--no-matrices"]) == 1
    assert "not covered" in capsys.readouterr().err
    assert main([str(mats), "--sources", str(ds), "--out", str(tmp_path), "--groups", "8", "--no-matrices"]) == 0
    assert main([str(mats), "--sources", str(ds), "--out", str(tmp_path), "--groups", "8"]) == 1
    assert "cannot supply secondary-neutron distributions" in capsys.readouterr().err
