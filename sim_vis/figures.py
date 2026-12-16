"""Load neutron-sim inputs and results, and draw them with matplotlib.

Spectra are drawn per unit lethargy: value in group g / ln(E_hi / E_lo). On the logarithmic
energy axis used here, the area under each curve is then proportional to the number of neutrons
(or the fluence) in that energy range, whatever the group widths.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from ruamel.yaml import YAML

from neutron_sim.models import RestartFile, Simulation

MATERIALS_FILE = "layer_materials.yaml"
UNITS = "cm⁻² per source unit"
NOTE = ("All values per source unit (as the source spectrum was given). Flux: fluence (cm⁻²) for a source "
        "given as a count, flux density (cm⁻² s⁻¹) for a source in n/s. Spectra per unit lethargy: "
        "value in a group / ln(E_high / E_low).")
COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#ff9da7",
          "#9c755f", "#bab0ac"]


# --------------------------------------------------------------------------- loading

@dataclass
class Inputs:
    yaml_path: Path
    simulation: Simulation
    materials: dict  # layer material name -> {density_g_cm3, weight_fractions, material_definition}; may be empty


def _yaml(path: Path):
    return YAML(typ="safe", pure=True).load(Path(path).read_text())


def find_simulation_yaml(folder: Path) -> Path:
    """The simulation YAML in <folder>/inputs/ (a neutron-sim output folder) or in <folder>."""
    folder = Path(folder)
    for d in (folder / "inputs", folder):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.y*ml")):
            if p.name == MATERIALS_FILE:
                continue
            try:
                raw = _yaml(p)
            except Exception:
                continue
            if isinstance(raw, dict) and "geometry" in raw:
                return p
    raise FileNotFoundError(f"no simulation YAML (with 'geometry') in {folder}/inputs or {folder}")


def _materials_from_xs(names, data_dir: Path) -> dict:
    out = {}
    for name in names:
        path = Path(data_dir) / f"{name}.h5"
        if not path.exists():
            continue
        entry = {}
        with h5py.File(path, "r") as f:
            for key in ("material_definition", "weight_fractions"):
                if key in f.attrs:
                    v = f.attrs[key]
                    entry[key] = json.loads(v.decode() if isinstance(v, bytes) else v)
            if "density_g_cm3" in f.attrs:
                entry["density_g_cm3"] = float(f.attrs["density_g_cm3"])
        out[name] = entry
    return out


def load_inputs(path: Path, data_dir: Path | None = None) -> Inputs:
    """`path` is a simulation YAML or a neutron-sim output folder (uses its inputs/ copy).

    Material compositions come from inputs/layer_materials.yaml next to the YAML, else from the
    xsgen files in `data_dir`; without either, the geometry is drawn without compositions."""
    path = Path(path)
    yaml_path = find_simulation_yaml(path) if path.is_dir() else path
    raw = _yaml(yaml_path)
    if isinstance(raw.get("source"), str):  # restart file: relative to the YAML, or copied next to it
        ref = Path(raw["source"])
        candidates = [ref] if ref.is_absolute() else [yaml_path.parent / ref]
        candidates.append(yaml_path.parent / ref.name)
        src = next((c for c in candidates if c.exists()), None)
        if src is None:
            raise FileNotFoundError(f"restart source {raw['source']!r} not found (tried {', '.join(map(str, candidates))})")
        raw = {**raw, "source": RestartFile.model_validate(_yaml(src)).source.model_dump(exclude_none=True)}
    sim = Simulation.model_validate(raw)
    names = list(dict.fromkeys(la.name for la in sim.geometry))
    mfile = yaml_path.parent / MATERIALS_FILE
    if mfile.exists():
        materials = _yaml(mfile) or {}
    elif data_dir is not None:
        materials = _materials_from_xs(names, data_dir)
    else:
        materials = {}
    return Inputs(yaml_path, sim, materials)


@dataclass
class Results:
    group_edges_eV: np.ndarray  # G+1
    source: np.ndarray  # G, per group
    layer_names: list[str]
    outer_radius_cm: np.ndarray  # L
    layer_flux: np.ndarray  # (L, G) volume-average flux
    face_radius_cm: np.ndarray  # L+1: inner radius, then each layer's outer radius
    n_plus: np.ndarray  # (G, L+1) neutrons crossing outward
    face_flux: np.ndarray  # (G, L+1) scalar flux (fluence) at the faces
    flux_units: str


def load_results(run_dir: Path) -> Results:
    with h5py.File(Path(run_dir) / "results.h5", "r") as f:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["layer_names"][()]]
        units = f.attrs.get("flux_units", "cm^-2 per source unit")
        return Results(
            group_edges_eV=f["group_edges"][()], source=f["source"][()], layer_names=names,
            outer_radius_cm=f["layer_outer_radius_cm"][()], layer_flux=f["layer_average_flux"][()],
            face_radius_cm=f["interface/radius_cm"][()], n_plus=f["interface/n_plus"][()],
            face_flux=f["interface/flux"][()], flux_units=units.decode() if isinstance(units, bytes) else units)


# --------------------------------------------------------------------------- helpers

def _per_lethargy(values: np.ndarray, edges_eV: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float) / np.log(edges_eV[1:] / edges_eV[:-1])


def _positive(v: np.ndarray) -> np.ndarray:
    """Log axes: non-positive values (e.g. negligible negative groups, see REPORT.md) are left out."""
    v = np.array(v, dtype=float)
    v[~(v > 0)] = np.nan
    return v


def _set_decades(ax, curves, decades: float):
    top = max((np.nanmax(c) for c in curves if np.any(np.isfinite(c))), default=None)
    if top:
        ax.set_ylim(top * 10.0 ** -decades, top * 3)


def _composition(entry: dict, min_fraction: float = 0.01, per_line: int = 5) -> str:
    wf = entry.get("weight_fractions") or {}
    if not wf:
        return "composition unknown"
    items = sorted(wf.items(), key=lambda kv: -kv[1])
    major = [f"{el} {100 * w:.3g}%" for el, w in items if w >= min_fraction]
    minor = len(items) - len(major)
    if minor:
        major.append(f"+{minor} below {100 * min_fraction:g}%")
    lines = [", ".join(major[i:i + per_line]) for i in range(0, len(major), per_line)]
    return "weight: " + "\n        ".join(lines)


USE_PYPLOT = False  # set by the CLI for --show: figures are then created by pyplot (window support)


def _figure(**kw) -> Figure:
    if USE_PYPLOT:
        import matplotlib.pyplot as plt

        return plt.figure(**kw)
    return Figure(**kw)


def _layer_color(k: int) -> str:
    return COLORS[k % len(COLORS)]


def _label_layers(names, radii):
    return [f"after {k + 1}: {n} (r = {r:g} cm)" for k, (n, r) in enumerate(zip(names, radii))]


# --------------------------------------------------------------------------- figures

def figure_input(inp: Inputs) -> Figure:
    """Geometry (layers with names, thickness, density, weight fractions) and the source spectrum."""
    sim = inp.simulation
    fig = _figure(figsize=(14, 6.5), layout="constrained")
    ax_g, ax_s = fig.subplots(1, 2, width_ratios=[1.2, 1])

    # Geometry: the radius from the centre outward, one coloured band per layer
    r0 = sim.source.radius_cm
    outer = sim.outer_radii_cm
    inner = np.concatenate([[r0], outer[:-1]])
    total = outer[-1]
    handles = []
    if r0 > 0:
        ax_g.barh(0, r0, left=0, height=0.6, color="white", edgecolor="k", hatch="//")
        handles.append(Patch(facecolor="white", edgecolor="k", hatch="//", label=f"void cavity, r = {r0:g} cm"))
    for k, (layer, a, b) in enumerate(zip(sim.geometry, inner, outer)):
        c = _layer_color(k)
        ax_g.barh(0, b - a, left=a, height=0.6, color=c, edgecolor="k")
        if (b - a) / total > 0.04:
            ax_g.text((a + b) / 2, 0, f"{k + 1}. {layer.name}", ha="center", va="center", rotation=90,
                      fontsize=9, color="k", bbox={"boxstyle": "round", "fc": "white", "alpha": 0.7, "lw": 0})
        else:
            ax_g.annotate(f"{k + 1}", ((a + b) / 2, 0.3), (0, 8), textcoords="offset points", ha="center",
                          fontsize=8)
        entry = inp.materials.get(layer.name, {})
        rho = entry.get("density_g_cm3")
        rho_s = f", {rho:.4g} g/cm³" if rho is not None else ""
        handles.append(Patch(facecolor=c, edgecolor="k",
                             label=f"{k + 1}. {layer.name}: {layer.thickness:g} {layer.units}{rho_s}, "
                                   f"r = {a:g}–{b:g} cm\n        {_composition(entry)}"))
    ax_g.plot([0], [0], marker="*", ms=18, color="gold", mec="k", zorder=5, clip_on=False)
    handles.insert(0, ax_g.lines[-1])
    handles[0].set_label("point source")
    ax_g.set_xlim(0, total * 1.01)
    ax_g.set_ylim(-0.5, 0.5)
    ax_g.set_yticks([])
    ax_g.set_xlabel("radius (cm)")
    ax_g.set_title(f"Geometry: {len(sim.geometry)} spherical layers, outer radius {total:g} cm")
    ax_g.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, frameon=False,
                handlelength=1.5, alignment="left")

    # Source spectrum, in MeV
    src = sim.source
    if src.edges_eV is not None:
        e = src.edges_eV / 1e6
        vals = _per_lethargy(src.intensity, src.edges_eV)
        ax_s.stairs(_positive(vals), e, color="k", lw=1.5, label=f"bins ({src.within_bin} within a bin)")
        ax_s.set_ylabel("source per unit lethargy")
        span = vals[vals > 0]
    else:
        e = src.energies_eV / 1e6
        ax_s.vlines(e, 0, src.intensity, color="k", lw=2)
        ax_s.plot(e, src.intensity, "ko", label="lines")
        ax_s.set_ylabel("source intensity per line")
        span = src.intensity[src.intensity > 0]
        ax_s.set_xlim(e.min() / 3, e.max() * 3)
    ax_s.set_xscale("log")
    if span.size and span.max() / span.min() > 100:
        ax_s.set_yscale("log")
    elif src.energies_eV is not None:
        ax_s.set_ylim(0, span.max() * 1.15)
    ax_s.set_xlabel("energy (MeV)")
    ax_s.set_title(f"Source: total {src.intensity.sum():.4g} (source units)")
    ax_s.grid(True, which="both", alpha=0.3)
    ax_s.legend(fontsize=8)
    fig.suptitle(f"neutron-sim input: {inp.yaml_path.name}")
    return fig


def figure_spectra(res: Results, decades: float = 10.0) -> Figure:
    """Source and outward crossings (N+) after every layer; fluence at every layer's outer surface."""
    e = res.group_edges_eV / 1e6
    fig = _figure(figsize=(14, 5.5), layout="constrained")
    ax_n, ax_f = fig.subplots(1, 2)
    labels = _label_layers(res.layer_names, res.outer_radius_cm)

    curves = [_positive(_per_lethargy(res.source, res.group_edges_eV))]
    ax_n.stairs(curves[0], e, color="k", lw=2, label="source")
    for k, lab in enumerate(labels):
        c = _positive(_per_lethargy(res.n_plus[:, k + 1], res.group_edges_eV))
        curves.append(c)
        ax_n.stairs(c, e, color=_layer_color(k), lw=1.5, label=f"{lab}, total {np.nansum(res.n_plus[:, k + 1]):.3g}")
    _set_decades(ax_n, curves, decades)
    ax_n.set_ylabel("N+ (crossing outward) per unit lethargy")
    ax_n.set_title("Source and neutrons leaving each layer")

    curves = []
    for k, lab in enumerate(labels):
        c = _positive(_per_lethargy(res.face_flux[:, k + 1], res.group_edges_eV))
        curves.append(c)
        ax_f.stairs(c, e, color=_layer_color(k), lw=1.5, label=f"{lab}, total {np.nansum(res.face_flux[:, k + 1]):.3g}")
    _set_decades(ax_f, curves, decades)
    ax_f.set_ylabel(f"fluence per unit lethargy ({UNITS})")
    ax_f.set_title("Fluence at the outer surface of each layer")
    fig.text(0.5, -0.02, NOTE, ha="center", va="top", fontsize=8)

    for ax in (ax_n, ax_f):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("energy (MeV)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    return fig


def figure_layer_flux(res: Results, decades: float = 10.0) -> Figure:
    """Volume-average flux in each layer: spectra and totals."""
    e = res.group_edges_eV / 1e6
    fig = _figure(figsize=(14, 5.5), layout="constrained")
    ax_s, ax_b = fig.subplots(1, 2, width_ratios=[1.6, 1])
    inner = np.concatenate([[res.face_radius_cm[0]], res.outer_radius_cm[:-1]])
    labels = [f"{k + 1}. {n} ({a:g}–{b:g} cm)" for k, (n, a, b) in
              enumerate(zip(res.layer_names, inner, res.outer_radius_cm))]

    curves = []
    for k, lab in enumerate(labels):
        c = _positive(_per_lethargy(res.layer_flux[k], res.group_edges_eV))
        curves.append(c)
        ax_s.stairs(c, e, color=_layer_color(k), lw=1.5, label=lab)
    _set_decades(ax_s, curves, decades)
    ax_s.set_xscale("log")
    ax_s.set_yscale("log")
    ax_s.set_xlabel("energy (MeV)")
    ax_s.set_ylabel(f"average flux per unit lethargy ({UNITS})")
    ax_s.set_title("Average flux density spectrum in each layer")
    ax_s.grid(True, which="both", alpha=0.3)
    ax_s.legend(fontsize=8)

    totals = np.nansum(res.layer_flux, axis=1)
    x = np.arange(len(totals))
    bars = ax_b.bar(x, np.where(totals > 0, totals, np.nan), color=[_layer_color(k) for k in x], edgecolor="k")
    ax_b.bar_label(bars, labels=[f"{t:.3g}" for t in totals], fontsize=8)
    ax_b.set_xticks(x, [f"{k + 1}. {n}" for k, n in enumerate(res.layer_names)], rotation=30, ha="right")
    if np.all(totals > 0) and totals.max() / totals.min() > 30:
        ax_b.set_yscale("log")
    ax_b.set_ylabel(f"average flux, all energies ({UNITS})")
    ax_b.set_title("Average flux density per layer")
    ax_b.grid(True, axis="y", which="both", alpha=0.3)
    fig.text(0.5, -0.02, NOTE, ha="center", va="top", fontsize=8)
    return fig
