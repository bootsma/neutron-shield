"""Route-B reference: OpenMC Monte Carlo group constants for comparison with route A (design §7.5).

An infinite homogeneous medium (reflective box) with a fixed source (14 MeV line
plus a Watt fission spectrum) is run in OpenMC with tallies of

* tracklength: flux, total, absorption, scatter per group,
* analog: scatter and nu-scatter with a P1 Legendre filter (row sums, Sigma_s1),
* analog: scatter and nu-scatter group-to-group matrices (P0),
* tracklength: a fine-group flux spectrum.

Route A is then collapsed with the MC fine-group flux as weighting
(``weighting: file``) so both sides use the same spectrum, and the quantities
are compared group by group where the MC relative standard error is small.
This is verification code, not part of the production pipeline.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openmc

from xsgen.generate import GroupResult, generate_group_xs
from xsgen.groups import TabulatedWeighting
from xsgen.materials import Material
from xsgen.providers.composite import CompositeProvider
from xsgen.providers.openmc_hdf5 import OPENMC_TSL, OpenMCHDF5Provider

log = logging.getLogger(__name__)

WATT = (0.988e6, 2.249e-6)  # U-235 thermal fission (a [eV], b [1/eV])


# --------------------------------------------------------------------------- cases


def _mat(name, density, composition, fraction="atom", tsl=None) -> Material:
    d = {"name": name, "density": {"value": density, "units": "g/cm3"}, "fraction_type": fraction,
         "composition": composition}
    if tsl:
        d["thermal_scattering"] = tsl
    return Material.model_validate(d)


def reference_cases(examples: dict[str, Material] | None = None) -> dict[str, Material]:
    """Design §7.5 cases. Pure moderators get 0.1 % B10 so histories end at thermal energies."""
    cases = {
        "h1_free_gas": _mat("h1_free_gas", 0.112, {"H1": 1.0}),
        "o16": _mat("o16", 1.0, {"O16": 0.999, "B10": 0.001}),
        "c12": _mat("c12", 1.7, {"C12": 0.999, "B10": 0.001}),
        "fe": _mat("fe", 7.874, {"Fe": 1.0}),
    }
    for name in ("water", "concrete_ordinary"):
        if examples and name in examples:
            cases[name] = examples[name]
    return cases


# --------------------------------------------------------------------------- Monte Carlo


@dataclass
class MCResult:
    edges: np.ndarray                       # ascending, like route A
    xs: dict[str, np.ndarray]               # per group (1/cm): sigma_t, sigma_a, sigma_s, nu_sigma_s, sigma_s1
    rel_err: dict[str, np.ndarray]          # relative standard errors
    matrices: dict[str, np.ndarray]         # scatter_matrix, nu_scatter_matrix (1/cm), [from, to]
    matrix_rel_err: dict[str, np.ndarray]
    fine_edges: np.ndarray
    fine_flux: np.ndarray                   # integral flux per fine bin
    particles: int = 0
    info: dict = field(default_factory=dict)


def openmc_material(material: Material, provider: OpenMCHDF5Provider) -> openmc.Material:
    m = openmc.Material(name=material.name, temperature=material.temperature)
    densities = material.atom_densities(provider)
    for key, n in densities.items():
        m.add_nuclide(key, n)
    m.set_density("sum")
    for tsl in sorted(set(material.tsl_bindings(densities).values()), key=lambda t: t.value):
        m.add_s_alpha_beta(OPENMC_TSL[tsl])
    return m


def fine_edges_for(edges: np.ndarray, per_group: int) -> np.ndarray:
    return np.unique(np.concatenate([np.geomspace(a, b, per_group + 1) for a, b in zip(edges[:-1], edges[1:])]))


def _ratio(rate, rate_sd, flux, flux_sd):
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(flux > 0, rate / flux, 0.0)
        rel = np.sqrt(np.where(rate > 0, (rate_sd / rate) ** 2, np.inf) + np.where(flux > 0, (flux_sd / flux) ** 2, np.inf))
    return value, rel


def run_reference(
    material: Material,
    provider: OpenMCHDF5Provider,
    edges: np.ndarray,
    particles: int = 20000,
    batches: int = 20,
    fine_per_group: int = 20,
    native_grid: bool = True,
    threads: int | None = None,
    workdir: str | Path | None = None,
    seed: int = 1,
) -> MCResult:
    """Run OpenMC for an infinite medium of ``material`` and return group constants (ascending groups).

    The fine flux used as route-A weighting is tallied on ``fine_per_group`` log bins per group,
    plus (``native_grid``) every point of the nuclides' native energy grids, so the flux
    depressions at resonances are resolved."""
    mat = openmc_material(material, provider)
    materials = openmc.Materials([mat])
    materials.cross_sections = str(provider.xml)
    box = openmc.model.RectangularParallelepiped(-1e3, 1e3, -1e3, 1e3, -1e3, 1e3, boundary_type="reflective")
    geometry = openmc.Geometry([openmc.Cell(fill=mat, region=-box)])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles, settings.batches = particles, batches
    settings.seed = seed
    energy = openmc.stats.Mixture([0.5, 0.5], [openmc.stats.Discrete([1.4e7], [1.0]), openmc.stats.Watt(*WATT)])
    settings.source = openmc.IndependentSource(space=openmc.stats.Point(), energy=energy)
    settings.temperature = {"method": "nearest", "tolerance": 200.0, "default": material.temperature}
    settings.output = {"tallies": False}

    ef = openmc.EnergyFilter(edges)
    fine = fine_edges_for(edges, fine_per_group)
    if native_grid:  # resolve resonance flux dips (self-shielding) in the weighting
        densities = material.atom_densities(provider)
        grids = [provider.energy_grid(k, material.temperature) for k in densities]
        fine = np.unique(np.concatenate([fine] + grids))
        fine = fine[(fine >= edges[0]) & (fine <= edges[-1])]
    t_xs = openmc.Tally(name="xs")
    t_xs.filters = [ef]
    t_xs.scores = ["flux", "total", "absorption", "scatter"]
    t_xs.estimator = "tracklength"
    t_p1 = openmc.Tally(name="p1")
    t_p1.filters = [ef, openmc.LegendreFilter(1)]
    t_p1.scores = ["scatter", "nu-scatter"]
    t_mat = openmc.Tally(name="matrix")
    t_mat.filters = [ef, openmc.EnergyoutFilter(edges)]
    t_mat.scores = ["scatter", "nu-scatter"]
    t_fine = openmc.Tally(name="fine")
    t_fine.filters = [openmc.EnergyFilter(fine)]
    t_fine.scores = ["flux"]
    t_fine.estimator = "tracklength"
    tallies = openmc.Tallies([t_xs, t_p1, t_mat, t_fine])

    model = openmc.Model(geometry, materials, settings, tallies)
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(workdir) if workdir else Path(tmp)
        cwd.mkdir(parents=True, exist_ok=True)
        sp_path = model.run(cwd=cwd, threads=threads, output=False)
        with openmc.StatePoint(sp_path) as sp:
            G = len(edges) - 1

            def get(name, score, shape=None):
                t = sp.get_tally(name=name)
                mean = t.get_values(scores=[score]).ravel()
                sd = t.get_values(scores=[score], value="std_dev").ravel()
                return (mean.reshape(shape), sd.reshape(shape)) if shape else (mean, sd)

            flux, flux_sd = get("xs", "flux")
            xs, rel = {}, {}
            for key, score in (("sigma_t", "total"), ("sigma_a", "absorption"), ("sigma_s", "scatter")):
                xs[key], rel[key] = _ratio(*get("xs", score), flux, flux_sd)
            for key, score in (("sigma_s_analog", "scatter"), ("nu_sigma_s", "nu-scatter")):
                m, sd = get("p1", score, (G, 2))
                xs[key], rel[key] = _ratio(m[:, 0], sd[:, 0], flux, flux_sd)
                if score == "nu-scatter":
                    xs["sigma_s1"], rel["sigma_s1"] = _ratio(m[:, 1], sd[:, 1], flux, flux_sd)
            matrices, mrel = {}, {}
            for key, score in (("scatter_matrix", "scatter"), ("nu_scatter_matrix", "nu-scatter")):
                m, sd = get("matrix", score, (G, G))
                with np.errstate(divide="ignore", invalid="ignore"):
                    matrices[key] = np.where(flux[:, None] > 0, m / flux[:, None], 0.0)
                    mrel[key] = np.where(m > 0, sd / m, np.inf)
            fine_flux, _ = get("fine", "flux")
    return MCResult(edges, xs, rel, matrices, mrel, fine, fine_flux, particles * batches)


# --------------------------------------------------------------------------- route A with the MC spectrum


def mc_weighting(mc: MCResult) -> TabulatedWeighting:
    """Pointwise phi(E) from the fine-group MC flux (bin averages at bin log-centres, lin-lin between)."""
    fe = mc.fine_edges
    density = mc.fine_flux / np.diff(fe)
    floor = 1e-12 * density.max()
    density = np.maximum(density, floor)
    centres = np.sqrt(fe[:-1] * fe[1:])
    e = np.concatenate([[fe[0]], centres, [fe[-1]]])
    phi = np.concatenate([[density[0]], density, [density[-1]]])
    return TabulatedWeighting(e, phi, source=f"OpenMC fine-group flux ({mc.particles} histories)")


def route_a(material: Material, composite: CompositeProvider, mc: MCResult, cache: dict | None = None) -> GroupResult:
    return generate_group_xs(material, composite, mc.edges, mc_weighting(mc), transfer_cache=cache)


# --------------------------------------------------------------------------- comparison


@dataclass
class Comparison:
    quantity: str
    route_a: np.ndarray
    mc: np.ndarray
    mc_rel_err: np.ndarray
    compared: np.ndarray       # bool per group
    passed: np.ndarray         # bool per group (True where not compared)
    scale: np.ndarray          # denominator used for relative differences

    @property
    def rel_diff(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.scale > 0, (self.route_a - self.mc) / self.scale, 0.0)

    @property
    def ok(self) -> bool:
        return bool(self.passed.all())

    def worst(self) -> tuple[int, float]:
        d = np.where(self.compared, np.abs(self.rel_diff), 0.0)
        g = int(np.argmax(d))
        return g, float(self.rel_diff[g])


def compare(a: GroupResult, mc: MCResult, rtol: float = 0.03, nsigma: float = 3.0,
            max_rel_err: float = 0.02) -> list[Comparison]:
    """Design §7.5 criteria: groups with MC relative error < 2 %, |A - B| <= max(3 %, 3 sigma)."""
    xs = a.xs
    nu_s_a = a.matrices["nu_scatter_matrix"].sum(axis=1)
    pairs = [
        ("sigma_t", xs["sigma_t"], "sigma_t", None),
        ("sigma_a", xs["sigma_a"], "sigma_a", None),
        ("sigma_s", xs["sigma_s"], "sigma_s", None),
        ("nu_sigma_s (row sum)", nu_s_a, "nu_sigma_s", None),
        # Sigma_s1 can be ~0 (thermal, heavy nuclides): differences relative to nu*Sigma_s
        ("sigma_s1", xs["sigma_t"] - xs["sigma_tr"], "sigma_s1", "nu_sigma_s"),
    ]
    out = []
    for label, va, key, scale_key in pairs:
        vb, rb = mc.xs[key], mc.rel_err[key]
        scale = np.abs(mc.xs[scale_key]) if scale_key else np.abs(vb)
        with np.errstate(invalid="ignore"):  # empty MC groups: rel_err nan/inf, excluded below
            err = rb * np.abs(vb)
        if scale_key:
            compared = mc.rel_err[scale_key] < max_rel_err
            err = np.where(np.isfinite(err), err, 0.0)
        else:
            compared = rb < max_rel_err
        diff = np.abs(va - vb)
        passed = ~compared | (diff <= np.maximum(rtol * scale, nsigma * err))
        out.append(Comparison(label, va, vb, rb, compared, passed, scale))
    return out


def matrix_report(a: GroupResult, mc: MCResult, min_fraction: float = 0.05, max_rel_err: float = 0.05) -> dict:
    """Element-wise P0 comparison (reported, looser): elements carrying >= 5 % of their row
    with MC relative error < 5 %."""
    out = {}
    for key in ("scatter_matrix", "nu_scatter_matrix"):
        ma, mb, rb = a.matrices[key], mc.matrices[key], mc.matrix_rel_err[key]
        rows = mb.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            sel = (mb >= min_fraction * rows) & (rb < max_rel_err)
            rel = np.where(sel, (ma - mb) / mb, 0.0)
            z = np.where(sel, (ma - mb) / (rb * mb), 0.0)
        i = np.unravel_index(int(np.argmax(np.abs(rel))), rel.shape)
        out[key] = {"elements": int(sel.sum()), "max_rel_diff": float(rel[i]), "at": [int(i[0]), int(i[1])],
                    "frac_within_5pct_or_3sigma": float(((np.abs(rel) <= 0.05) | (np.abs(z) <= 3))[sel].mean())
                    if sel.any() else 1.0}
    return out
