"""Compare neutron-sim with OpenMC for concentric spheres around a central point source.

Verification code (features/neutron-sim.md, step 5), not used by the solver.

* ``mode="mg"``: OpenMC multi-group with the same xsgen files (P0 isotropic scattering, total =
  sigma_t, nu-scatter matrix, multiplicity = nu-scatter / scatter). This is the same transport
  problem as neutron-sim without transport correction, so differences are S_N / mesh error and
  Monte Carlo noise. Pass: |ratio - 1| <= max(rtol, n * sigma_MC) wherever sigma_MC < max_rel, with n = 3 for the sums
  over groups and n = 4 per group (about 200 group checks per case, and sigma from batch statistics
  has t-distribution tails: at 3 sigma a few false failures per case are expected).
* ``mode="ce"``: OpenMC continuous energy with the xsgen material definitions (data <= 20 MeV).
  Differences also include the multigroup approximation (P0 vs transport-corrected P0, flux
  weighting, self-shielding); these are reported, not asserted.

Quantities, per group and summed over groups, per source neutron:
N+ and N- (neutrons crossing each layer's outer sphere outward / inward; N- is zero at the
outer vacuum surface) and the volume-averaged flux in each layer.
"""

from __future__ import annotations

import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import quad

from .load import load_problem
from .multigroup import solve_problem

WATT = (0.988e6, 2.249e-6)  # U-235 thermal fission (a [eV], b [1/eV]), as xsgen.verification


@dataclass(frozen=True)
class Case:
    name: str
    layers: tuple[tuple[str, float], ...]  # (material, thickness in cm), centre outward
    source: str = "14MeV"  # "14MeV" (14.1 MeV line) or "watt"


CASES = {
    "water_14": Case("water_14", (("water", 30.0),)),
    "concrete_14": Case("concrete_14", (("concrete_ordinary", 100.0),)),
    "water_concrete_14": Case("water_concrete_14", (("water", 30.0), ("concrete_ordinary", 100.0))),
    "water_watt": Case("water_watt", (("water", 30.0),), "watt"),
    "water_concrete_watt": Case("water_concrete_watt", (("water", 30.0), ("concrete_ordinary", 100.0)), "watt"),
}


@dataclass
class Tallies:
    """Per source neutron. Arrays (L, G): N+ / N- at each layer's outer sphere, layer-average flux."""
    n_out: np.ndarray
    n_in: np.ndarray
    flux: np.ndarray
    n_out_sd: np.ndarray | None = None
    n_in_sd: np.ndarray | None = None
    flux_sd: np.ndarray | None = None
    total_sd: dict | None = None  # {"N+"|"N-"|"flux": (L,)} sd of the group sums, tallied directly
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- neutron-sim side

def watt_bins(edges: np.ndarray) -> np.ndarray:
    """Watt probabilities in each [edges[i], edges[i+1]] (eV), normalised over the whole range."""
    a, b = WATT

    def pdf(e):
        return np.exp(-e / a) * np.sinh(np.sqrt(b * e))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = np.array([quad(pdf, lo, hi, limit=200)[0] for lo, hi in zip(edges[:-1], edges[1:])])
    return p / p.sum()


def _source_yaml(case: Case, edges: np.ndarray) -> str:
    if case.source == "14MeV":
        return "source:\n  energy_units: MeV\n  energies: [14.1]\n  spectrum: [1]\n"
    if case.source == "watt":
        p = watt_bins(edges)
        return ("source:\n  energy_units: eV\n"
                f"  energy_edges: [{', '.join(repr(float(e)) for e in edges)}]\n"
                f"  spectrum: [{', '.join(repr(float(v)) for v in p)}]\n")
    raise ValueError(f"unknown source {case.source!r}")


def run_neutron_sim(case: Case, data_dir: Path, angular_order: int = 16, tau_max: float = 1.0,
                    transport_correction: bool = False) -> Tallies:
    data_dir = Path(data_dir)
    with h5py.File(data_dir / f"{case.layers[0][0]}.h5") as f:
        edges = f["group_edges"][()]
    text = (_source_yaml(case, edges) + "geometry:\n"
            + "".join(f"  - {{name: {m}, thickness: {t!r}, units: cm}}\n" for m, t in case.layers)
            + f"settings:\n  angular_order: {angular_order}\n  transport_correction: {str(transport_correction).lower()}\n"
            f"  max_cell_optical_thickness: {tau_max!r}\n")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"{case.name}.yaml"
        p.write_text(text)
        problem = load_problem(p, data_dir)
    r = solve_problem(problem)
    faces = r.mesh.layer_faces[1:]
    return Tallies(n_out=r.crossing_out[:, faces].T, n_in=r.crossing_in[:, faces].T, flux=r.layer_average_flux,
                   info={"cells": len(r.mesh.edges) - 1, "balance": r.balance.relative_error})


# --------------------------------------------------------------------------- OpenMC side

def mg_library(names, data_dir: Path, path: Path):
    """Write an OpenMC MGXS library (descending groups) from xsgen files; return its EnergyGroups."""
    import openmc

    lib = groups = None
    for name in names:
        with h5py.File(Path(data_dir) / f"{name}.h5") as f:
            edges = f["group_edges"][()]
            if groups is None:
                groups = openmc.mgxs.EnergyGroups(edges)
                lib = openmc.MGXSLibrary(groups)
            nu = np.clip(f["nu_scatter_matrix"][()], 0.0, None)[::-1, ::-1]  # round-off negatives
            s = np.clip(f["scatter_matrix"][()], 0.0, None)[::-1, ::-1]
            xd = openmc.XSdata(name, groups)
            xd.order = 0
            xd.set_total(f["sigma_t"][()][::-1])
            xd.set_absorption(f["sigma_a"][()][::-1])
        xd.set_scatter_matrix(nu[:, :, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            xd.set_multiplicity_matrix(np.where(s > 0, nu / s, 1.0))
        lib.add_xsdata(xd)
    lib.export_to_hdf5(str(path))
    return groups


def _ce_materials(names, sources: Path, materials_yaml: Path):
    from xsgen.materials import load_materials
    from xsgen.providers import load_data_sources
    from xsgen.verification import openmc_material

    provider = load_data_sources(sources).build().providers[0]
    defs = load_materials(materials_yaml)
    mats = {n: openmc_material(defs[n], provider) for n in names}
    return mats, str(provider.xml), {n: defs[n].temperature for n in names}


def run_openmc(case: Case, data_dir: Path, mode: str = "mg", particles: int = 50_000, batches: int = 20,
               threads: int | None = None, seed: int = 1, sources: Path | None = None,
               materials_yaml: Path | None = None, workdir: Path | None = None) -> Tallies:
    import openmc

    names = list(dict.fromkeys(m for m, _ in case.layers))
    with h5py.File(Path(data_dir) / f"{names[0]}.h5") as f:
        edges = f["group_edges"][()]
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(workdir) if workdir else Path(tmp)
        cwd.mkdir(parents=True, exist_ok=True)
        settings = openmc.Settings()
        settings.run_mode = "fixed source"
        settings.particles, settings.batches, settings.seed = particles, batches, seed
        settings.output = {"tallies": False}
        if mode == "mg":
            mg_library(names, data_dir, cwd / "mgxs.h5")
            mats = {}
            for n in names:
                m = openmc.Material(name=n)
                m.add_macroscopic(n)
                m.set_density("macro", 1.0)
                mats[n] = m
            materials = openmc.Materials(mats.values())
            materials.cross_sections = str(cwd / "mgxs.h5")
            settings.energy_mode = "multi-group"
        elif mode == "ce":
            mats, xml, temps = _ce_materials(names, sources, materials_yaml)
            materials = openmc.Materials(mats.values())
            materials.cross_sections = xml
            settings.temperature = {"method": "nearest", "tolerance": 200.0,
                                    "default": float(next(iter(temps.values())))}
        else:
            raise ValueError(f"unknown mode {mode!r}")
        energy = (openmc.stats.Discrete([1.41e7], [1.0]) if case.source == "14MeV"
                  else openmc.stats.Watt(*WATT))
        settings.source = openmc.IndependentSource(space=openmc.stats.Point(), energy=energy)

        radii = np.cumsum([t for _, t in case.layers])
        spheres = [openmc.Sphere(r=float(r)) for r in radii]
        spheres[-1].boundary_type = "vacuum"
        cells, inner = [], None
        for (name, _), s in zip(case.layers, spheres):
            cells.append(openmc.Cell(fill=mats[name], region=-s if inner is None else (+inner & -s)))
            inner = s
        geometry = openmc.Geometry(cells)

        # Per group, and over all groups in one bin: one history scores in many groups, so the
        # variance of a sum is not the sum of the group variances.
        tallies = openmc.Tallies()
        for suffix, ef in (("", openmc.EnergyFilter(edges)), ("_tot", openmc.EnergyFilter(edges[[0, -1]]))):
            t = openmc.Tally(name=f"flux{suffix}")
            t.filters = [openmc.CellFilter(cells), ef]
            t.scores = ["flux"]
            t.estimator = "tracklength"
            tallies.append(t)
            for k, s in enumerate(spheres):
                for d, frm in (("out", cells[k]), ("in", cells[k + 1] if k + 1 < len(cells) else None)):
                    if frm is None:
                        continue
                    t = openmc.Tally(name=f"{d}{k}{suffix}")
                    t.filters = [openmc.SurfaceFilter([s]), openmc.CellFromFilter([frm]), ef]
                    t.scores = ["current"]
                    tallies.append(t)

        sp_path = openmc.Model(geometry, materials, settings, tallies).run(cwd=cwd, threads=threads, output=False)
        L, G = len(cells), len(edges) - 1
        n_out, n_in, sd_out, sd_in = (np.zeros((L, G)) for _ in range(4))
        total_sd = {q: np.zeros(L) for q in ("N+", "N-", "flux")}
        with openmc.StatePoint(sp_path) as sp:
            t = sp.get_tally(name="flux")
            vol = 4 / 3 * np.pi * np.diff(np.concatenate([[0.0], radii]) ** 3)
            flux = t.mean.reshape(L, G) / vol[:, None]
            flux_sd = t.std_dev.reshape(L, G) / vol[:, None]
            total_sd["flux"] = sp.get_tally(name="flux_tot").std_dev.ravel() / vol
            for k in range(L):
                total_sd["N+"][k] = sp.get_tally(name=f"out{k}_tot").std_dev.ravel()[0]
                if k + 1 < L:
                    total_sd["N-"][k] = sp.get_tally(name=f"in{k}_tot").std_dev.ravel()[0]
                t = sp.get_tally(name=f"out{k}")
                n_out[k], sd_out[k] = t.mean.ravel(), t.std_dev.ravel()
                if k + 1 < L:
                    t = sp.get_tally(name=f"in{k}")
                    n_in[k], sd_in[k] = -t.mean.ravel(), t.std_dev.ravel()  # signed along the normal
    return Tallies(n_out, n_in, flux, sd_out, sd_in, flux_sd, total_sd, info={"histories": particles * batches})


# --------------------------------------------------------------------------- comparison

@dataclass
class Row:
    quantity: str  # "N+", "N-" or "flux"
    layer: int
    group: int | None  # None = sum over groups
    sim: float
    mc: float
    mc_rel: float  # relative standard deviation of the MC value
    ok: bool | None  # None = not checked (MC too noisy or zero)

    @property
    def diff(self) -> float:
        return self.sim / self.mc - 1 if self.mc else np.nan


def compare(sim: Tallies, mc: Tallies, rtol: float = 0.02, nsigma: float = 3.0, nsigma_group: float = 4.0,
            max_rel: float = 0.02) -> list[Row]:
    rows = []
    for q, a, b, sd in (("N+", sim.n_out, mc.n_out, mc.n_out_sd), ("N-", sim.n_in, mc.n_in, mc.n_in_sd),
                        ("flux", sim.flux, mc.flux, mc.flux_sd)):
        for k in range(a.shape[0]):
            s_tot = mc.total_sd[q][k] if mc.total_sd else np.sqrt((sd[k] ** 2).sum())  # (underestimate)
            items = [(None, a[k].sum(), b[k].sum(), s_tot)]
            items += [(g, a[k, g], b[k, g], sd[k, g]) for g in range(a.shape[1])]
            for g, x, y, s in items:
                if y <= 0:
                    if g is None and x == 0:
                        continue  # N- at the outer vacuum surface
                    rows.append(Row(q, k, g, x, y, np.inf, None))
                    continue
                rel = s / y
                n = nsigma if g is None else nsigma_group
                ok = None if rel >= max_rel else bool(abs(x / y - 1) <= max(rtol, n * rel))
                rows.append(Row(q, k, g, x, y, rel, ok))
    return rows


def summary(rows: list[Row]) -> str:
    lines = [f"{'qty':5} {'layer':>5} {'neutron-sim':>12} {'OpenMC':>12} {'MC rel':>8} {'diff':>8}  "
             "groups checked / failed, worst checked group"]
    for q in ("N+", "N-", "flux"):
        for k in sorted({r.layer for r in rows if r.quantity == q}):
            tot = [r for r in rows if r.quantity == q and r.layer == k and r.group is None]
            grp = [r for r in rows if r.quantity == q and r.layer == k and r.group is not None and r.ok is not None]
            if not tot:
                continue
            t = tot[0]
            worst = max(grp, key=lambda r: abs(r.diff) / max(0.02, 4 * r.mc_rel), default=None)
            w = f"g{worst.group} {worst.diff:+.1%} (MC {worst.mc_rel:.1%})" if worst else "-"
            lines.append(f"{q:5} {k:5d} {t.sim:12.4e} {t.mc:12.4e} {t.mc_rel:8.2%} {t.diff:+8.2%}  "
                         f"{len(grp):3d} / {sum(not r.ok for r in grp):<3d} {w}")
    return "\n".join(lines)
