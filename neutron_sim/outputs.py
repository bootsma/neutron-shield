"""Output files of a neutron-sim run (features/neutron-sim.md, decision 5).

- source_after_<k>_<layer>.yaml: restart source = neutrons crossing outward at the outer radius
  of layer k (N+ per group, group edges in eV, radius r_k). Use as `source: <file>` with the
  remaining layers. Negative N+ (diamond-difference noise in a negligible group) cannot be a
  source: such entries are set to 0 in this file only and listed in its metadata and the report.
- results.h5: mesh, per-cell flux, layer-average flux, interface flux / N+ / N-, balance,
  convergence; inputs and material hashes as attributes.
- layer_flux.csv, interfaces.csv: long format, one row per (layer or interface, group).
- inputs/: copy of the simulation YAML (verbatim), the restart source file it names (if any), and
  layer_materials.yaml (definition, density and weight fractions of each layer's material, from the
  xsgen files), so the folder documents its own source and geometry (used by sim_vis).
- REPORT.md: inputs, data provenance, mesh, convergence, balance, per-layer table, negative-value
  check, restart approximation.

Flux units: cm^-2 per source unit (fluence for a source given as a count, flux density for n/s).
All output files keep the computed values (no clipping), except the restart spectra above.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from ruamel.yaml import YAML

from . import __version__
from .load import Problem
from .multigroup import MultigroupResult
from .xsdata import _attr, provenance_summary

NEGATIVE_WARN_RTOL = 1e-6  # negative values above this fraction of the row maximum: warning

RESTART_NOTE = (
    "Restart approximation: the neutrons crossing r_k outward are restarted as moving radially "
    "outward from a point source inside a void sphere of radius r_k. This ignores their angular "
    "spread (radial is the most penetrating direction, so conservative) and the neutrons that "
    "outer layers scatter back into inner layers and that would later re-emerge (N- at r_k)."
)


@dataclass(frozen=True)
class NegativeValue:
    where: str  # e.g. "layer 1 (water)" or "interface 2 (r = 130 cm)"
    quantity: str
    group: int
    value: float
    relative: float  # |value| / max of that row
    warn: bool
    cause: str = "mesh"  # "mesh" (diamond difference) or "transport correction" (partial currents)


def _ranges(groups) -> str:
    """[1, 2, 3, 7] -> '1–3, 7'."""
    out, groups = [], sorted(groups)
    i = 0
    while i < len(groups):
        j = i
        while j + 1 < len(groups) and groups[j + 1] == groups[j] + 1:
            j += 1
        out.append(f"{groups[i]}" if i == j else f"{groups[i]}–{groups[j]}")
        i = j + 1
    return ", ".join(out)


def _names(problem: Problem) -> list[str]:
    return [la.name for la in problem.simulation.geometry]


def _interfaces(problem: Problem, r: MultigroupResult) -> list[tuple[int, str, float]]:
    """(face index, label, radius) for the inner radius and each layer's outer radius."""
    f = r.mesh.layer_faces
    inner = "source" if problem.simulation.source.radius_cm == 0 else "cavity"
    labels = [inner] + [f"after {k + 1} {n}" for k, n in enumerate(_names(problem))]
    return [(int(f[i]), labels[i], float(r.mesh.edges[f[i]])) for i in range(len(f))]


def interface_data(problem: Problem, r: MultigroupResult) -> dict[str, np.ndarray]:
    faces = r.mesh.layer_faces
    phi = r.phi_face[:, faces]
    if r.mesh.edges[faces[0]] == 0:
        phi[:, 0] = np.nan  # point source at r = 0: undefined
    return {
        "radius_cm": r.mesh.edges[faces],
        "n_plus": r.crossing_out[:, faces],  # (G, L+1)
        "n_minus": r.crossing_in[:, faces],
        "phi": phi,
    }


def negative_values(problem: Problem, r: MultigroupResult) -> list[NegativeValue]:
    """Negative entries of the layer-average flux and interface outputs, relative to their row max.

    Negative N+ or N- in a group with a negative transport-corrected diagonal are attributed to the
    transport correction: in that model the collided flux of such a group is a negative correction,
    and only the scalar flux and the net crossing N+ - N- are meaningful, not the split into
    partial currents. They do not shrink with a finer mesh (checked: 4-group test material, tau_max
    1 -> 0.2). Other negatives are diamond-difference noise or a too-coarse mesh."""
    out = []
    tc_groups = set(r.negative_tc_diagonal_groups)
    names = _names(problem)
    lay = r.layer_average_flux
    for k in range(lay.shape[0]):
        row = lay[k]
        mx = np.nanmax(np.abs(row)) if np.any(np.isfinite(row)) else 0.0
        for g in np.nonzero(row < 0)[0]:
            rel = abs(row[g]) / mx if mx > 0 else np.inf
            out.append(NegativeValue(f"layer {k + 1} ({names[k]})", "layer-average flux", int(g), float(row[g]),
                                     float(rel), rel > NEGATIVE_WARN_RTOL))
    data = interface_data(problem, r)
    for i, (_, label, rad) in enumerate(_interfaces(problem, r)):
        for q in ("n_plus", "n_minus", "phi"):
            row = data[q][:, i]
            fin = row[np.isfinite(row)]
            mx = np.abs(fin).max() if len(fin) else 0.0
            for g in np.nonzero(row < 0)[0]:
                rel = abs(row[g]) / mx if mx > 0 else np.inf
                cause = "transport correction" if (q != "phi" and int(g) in tc_groups) else "mesh"
                out.append(NegativeValue(f"interface {i} ({label}, r = {rad:.6g} cm)", q, int(g), float(row[g]),
                                         float(rel), rel > NEGATIVE_WARN_RTOL, cause))
    return out


def _yaml() -> YAML:
    y = YAML(typ="safe", pure=True)
    y.default_flow_style = None
    y.width = 4096
    y.representer.sort_base_mapping_type_on_output = False  # keep `source` first
    return y


def write_restart_sources(problem: Problem, r: MultigroupResult, out: Path) -> list[Path]:
    paths = []
    data = interface_data(problem, r)
    names = _names(problem)
    for k, name in enumerate(names, start=1):
        n_plus = data["n_plus"][:, k]
        clipped = {int(g): float(n_plus[g]) for g in np.nonzero(n_plus < 0)[0]}
        spectrum = np.where(n_plus < 0, 0.0, n_plus)
        rk = float(data["radius_cm"][k])
        doc = {
            "source": {
                "energy_units": "eV",
                "energy_edges": [float(e) for e in r.group_edges],
                "spectrum": [float(s) for s in spectrum],
                "radius": rk,
                "radius_units": "cm",
            },
            "metadata": {
                "written_by": f"neutron-sim {__version__}",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "simulation": str(problem.yaml_path),
                "after_layer": k,
                "layer": name,
                "remaining_layers": names[k:],
                "quantity": "N+ per group: neutrons crossing the sphere r outward, per source unit of the original run",
                "n_plus_total": float(n_plus.sum()),
                "n_minus_total": float(data["n_minus"][:, k].sum()),
                "negative_entries_set_to_zero": clipped,
                "note": RESTART_NOTE,
            },
        }
        path = out / f"source_after_{k}_{name}.yaml"
        buf = io.StringIO()
        _yaml().dump(doc, buf)
        header = (f"# Restart source written by neutron-sim: neutrons leaving layer {k} ({name}) at r = {rk:.6g} cm.\n"
                  f"# Use as `source: {path.name}` with the remaining layers ({', '.join(names[k:]) or 'none'}).\n")
        path.write_text(header + buf.getvalue())
        paths.append(path)
    return paths


def write_hdf5(problem: Problem, r: MultigroupResult, path: Path) -> Path:
    import h5py

    data = interface_data(problem, r)
    m = r.mesh
    b = r.balance
    with h5py.File(path, "w") as f:
        f["group_edges"] = r.group_edges
        f["source"] = r.source
        f["layer_names"] = np.array(_names(problem), dtype=h5py.string_dtype())
        f["layer_outer_radius_cm"] = problem.outer_radii_cm
        f["layer_average_flux"] = r.layer_average_flux  # (L, G)
        g = f.create_group("mesh")
        g["edges_cm"] = m.edges
        g["centers_cm"] = m.centers
        g["volumes_cm3"] = m.volumes
        g["layer_of_cell"] = m.layer_of_cell
        g["layer_faces"] = m.layer_faces
        g = f.create_group("cell")
        g["flux"] = r.phi  # (G, n_cells)
        g["flux_uncollided"] = r.phi_unc
        g = f.create_group("interface")
        g["radius_cm"] = data["radius_cm"]
        g["n_plus"] = data["n_plus"]  # (G, L+1)
        g["n_minus"] = data["n_minus"]
        g["flux"] = data["phi"]
        g = f.create_group("balance")
        for k, v in (("source", b.source), ("net_removal", b.net_removal), ("leakage", b.leakage),
                     ("relative_error", b.relative_error)):
            g.attrs[k] = v
        if b.absorption is not None:
            g.attrs["absorption"] = b.absorption
            g.attrs["net_nxn_production"] = b.production
            g["absorption_by_layer"] = b.absorption_by_layer
        g["net_removal_by_layer"] = b.removal_by_layer
        g = f.create_group("convergence")
        s = r.stats
        g["iterations"] = s.iterations
        g["passes"] = s.passes
        g["negative_psi"] = s.negative_psi
        g["negative_collided_cells"] = s.negative_collided_cells
        g["negative_total_cells"] = r.negative_total_cells
        g["max_cell_residual"] = s.max_cell_residual
        g.attrs["seconds"] = s.seconds
        g.attrs["upscatter_top_group"] = r.upscatter_top
        g.attrs["removed_upscatter_fraction"] = r.removed_upscatter_fraction
        a = f.attrs
        a["neutron_sim_version"] = __version__
        a["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        a["group_order"] = "ascending"
        a["layout"] = "flux and crossings are [group, cell/interface]; layer_average_flux is [layer, group]"
        a["flux_units"] = "cm^-2 per source unit (fluence for a count source, flux density for n/s)"
        a["crossing_units"] = "neutrons per source unit (n/s for an n/s source)"
        a["input_yaml_path"] = str(problem.yaml_path)
        a["input_yaml"] = problem.yaml_text
        if problem.source_file is not None:
            a["source_file_path"] = str(problem.source_file)
            a["source_file"] = problem.source_file.read_text()
        a["data_dir"] = str(problem.data_dir)
        a["materials"] = json.dumps({n: provenance_summary(x) for n, x in problem.materials.items()})
        a["settings"] = json.dumps(r.settings)
        a["negative_tc_diagonal_groups"] = json.dumps(r.negative_tc_diagonal_groups)
    return path


def write_csvs(problem: Problem, r: MultigroupResult, out: Path) -> list[Path]:
    e = r.group_edges
    names = _names(problem)
    p1 = out / "layer_flux.csv"
    with open(p1, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["layer_index", "layer", "group", "E_low_eV", "E_high_eV", "flux_per_cm2"])
        for k, row in enumerate(r.layer_average_flux):
            for g, v in enumerate(row):
                w.writerow([k + 1, names[k], g, repr(float(e[g])), repr(float(e[g + 1])), repr(float(v))])
    data = interface_data(problem, r)
    p2 = out / "interfaces.csv"
    with open(p2, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["interface", "label", "radius_cm", "group", "E_low_eV", "E_high_eV", "n_plus", "n_minus",
                    "flux_per_cm2"])
        for i, (_, label, rad) in enumerate(_interfaces(problem, r)):
            for g in range(len(e) - 1):
                w.writerow([i, label, repr(rad), g, repr(float(e[g])), repr(float(e[g + 1])),
                            repr(float(data["n_plus"][g, i])), repr(float(data["n_minus"][g, i])),
                            repr(float(data["phi"][g, i]))])
    return [p1, p2]


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def report_text(problem: Problem, r: MultigroupResult, files: list[Path]) -> str:
    sim, st, m, b, s = problem.simulation, problem.simulation.settings, r.mesh, r.balance, r.stats
    names = _names(problem)
    data = interface_data(problem, r)
    G = len(r.group_edges) - 1
    L = len(names)
    lines = [f"# neutron-sim report: {problem.yaml_path.name}", "",
             f"neutron-sim {__version__}, {datetime.now(timezone.utc).isoformat(timespec='seconds')}", ""]

    lines += ["## Input", "", f"Simulation file `{problem.yaml_path}`:", "", "```yaml", problem.yaml_text.rstrip(), "```", ""]
    if problem.source_file is not None:
        lines += [f"Source from restart file `{problem.source_file}`.", ""]
    src = r.source
    nz = np.nonzero(src)[0]
    lines += [f"Point source at the centre, cavity radius {sim.source.radius_cm:.6g} cm; total {src.sum():.6g} "
              f"(source units) in groups {nz.min()}–{nz.max()} "
              f"([{r.group_edges[nz.min()]:.4g}, {r.group_edges[nz.max() + 1]:.4g}] eV).", ""]

    lines += ["## Cross-section data", "", f"Data folder `{problem.data_dir}`, {G} groups "
              f"[{r.group_edges[0]:.4g}, {r.group_edges[-1]:.4g}] eV (ascending, 0-based indices below).", ""]
    rows = []
    for n, x in problem.materials.items():
        p = provenance_summary(x)
        rows.append([n, f"`{p['file']}`", p["sha256"][:16] + "…", p["xsgen_version"], p["timestamp_utc"],
                     f"`{p['command']}`" if p["command"] else ""])
    lines += _table(["material", "file", "sha256", "xsgen", "generated", "command"], rows) + [""]
    tc = "Σ_tr + nu_scatter_matrix_tc (transport-corrected P0)" if st.transport_correction else \
        "Σ_t + nu_scatter_matrix (P0, no transport correction)"
    lines += [f"Cross sections used: {tc}."]
    if r.negative_tc_diagonal_groups:
        lines += [f"Negative transport-corrected diagonals (kept as is) in groups {_ranges(r.negative_tc_diagonal_groups)}."]
    lines += [""]

    lines += ["## Method and mesh", "",
              f"S{st.angular_order} Gauss–Legendre, diamond difference in space, weighted diamond in angle "
              "(Morel–Montry); analytic uncollided flux and first-collision source; collided flux by GMRES "
              f"(tolerance {st.tolerance:g}); no negative-flux fixup (linear diamond-difference solution).", ""]
    rows = []
    for k, la in enumerate(sim.geometry):
        sl = slice(m.layer_faces[k], m.layer_faces[k + 1])
        w = m.widths[sl]
        smax = float(problem.materials[la.name].total(st.transport_correction).max())
        rows.append([k + 1, la.name, f"{la.thickness_cm:.6g}", f"{problem.outer_radii_cm[k]:.6g}", len(w),
                     f"{w.min():.3g}–{w.max():.3g}", f"{smax * w.max():.3g}"])
    lines += _table(["layer", "material", "thickness (cm)", "outer r (cm)", "cells", "cell width (cm)",
                     "max cell τ"], rows) + [""]

    lines += ["## Convergence", ""]
    down = slice(r.upscatter_top + 1, G)
    lines += [f"Run time {s.seconds:.1f} s, {m.n_cells} cells.",
              f"Downscatter groups {r.upscatter_top + 1}–{G - 1}: up to {int(s.iterations[down].max(initial=0))} "
              f"GMRES iterations per group, up to {int(s.passes[down].max(initial=0))} passes."]
    if r.upscatter_top >= 0:
        lines += [f"Upscatter block groups 0–{r.upscatter_top} (below {r.group_edges[r.upscatter_top + 1]:.4g} eV), "
                  f"solved coupled: {int(s.iterations[0])} iterations ({int(s.passes[0])} GMRES pass(es))."]
    else:
        lines += ["No upscatter."]
    if r.removed_upscatter_fraction > 0:
        lines += [f"Round-off upscatter removed: at most {r.removed_upscatter_fraction:.2g} of a row."]
    lines += [f"Largest per-cell relative residual: {s.max_cell_residual.max():.2g}.",
              f"Negative outgoing angular values (diamond difference, not fixed): {int(s.negative_psi.sum())} "
              f"in {int(np.sum(s.negative_psi > 0))} groups; negative total-flux group-cells: "
              f"{int(r.negative_total_cells.sum())}.", ""]

    lines += ["## Particle balance", "", "Per source unit: source = net removal + leakage, "
              "net removal = absorption − net (n,xn) production.", ""]
    rows = [["source", f"{b.source:.8g}"], ["net removal", f"{b.net_removal:.8g}"], ["leakage", f"{b.leakage:.8g}"]]
    if b.absorption is not None:
        rows += [["absorption", f"{b.absorption:.8g}"], ["net (n,xn) production", f"{b.production:.8g}"]]
    rows += [["relative error", f"{b.relative_error:.2e}"]]
    lines += _table(["quantity", "value"], rows) + [""]

    lines += ["## Layers", "",
              "N+ / N− = neutrons crossing the outer sphere of the layer outward / inward (per source unit); "
              "transmission = N+ out / N+ in; flux in cm⁻² per source unit.", ""]
    rows = []
    lay = r.layer_average_flux
    for k in range(L):
        n_in, n_out = data["n_plus"][:, k].sum(), data["n_plus"][:, k + 1].sum()
        rows.append([k + 1, names[k], f"{data['radius_cm'][k + 1]:.6g}", f"{n_out:.4e}", f"{data['n_minus'][:, k + 1].sum():.4e}",
                     f"{n_out / n_in:.4e}" if n_in > 0 else "—", f"{np.nansum(data['phi'][:, k + 1]):.4e}",
                     f"{lay[k].sum():.4e}", f"{b.removal_by_layer[k]:.4e}"])
    lines += _table(["layer", "material", "outer r (cm)", "N+ out", "N− at outer r", "transmission",
                     "total φ at outer r", "total layer-average φ", "net removal"], rows) + [""]

    lines += ["## Negative values check", ""]
    neg = negative_values(problem, r)
    if not neg:
        lines += ["No negative values in the layer-average flux or the interface outputs.", ""]
    else:
        warn_mesh = [n for n in neg if n.warn and n.cause == "mesh"]
        warn_tc = [n for n in neg if n.warn and n.cause != "mesh"]
        if warn_mesh:
            lines += [f"**WARNING:** {len(warn_mesh)} negative value(s) larger than {NEGATIVE_WARN_RTOL:g} of the "
                      "largest group value in their layer/interface. The mesh is probably too coarse there: reduce "
                      "`max_cell_optical_thickness` or set `cells` for the affected layer(s) and rerun.", ""]
        if warn_tc:
            lines += [f"**WARNING:** {len(warn_tc)} negative partial crossing(s) (N+ or N−) larger than "
                      f"{NEGATIVE_WARN_RTOL:g} of their row in groups with a negative transport-corrected diagonal. "
                      "This comes from the transport correction, not the mesh: the collided flux of these groups "
                      "is a negative correction, so only the scalar flux and the net crossing N+ − N− are "
                      "meaningful there. A finer mesh will not remove it; compare with "
                      "`transport_correction: false` if these groups matter (also for restart sources, which "
                      "use N+).", ""]
        if not warn_mesh and not warn_tc:
            lines += [f"{len(neg)} negative value(s), all below {NEGATIVE_WARN_RTOL:g} of the largest group value in "
                      "their layer/interface: diamond-difference noise in negligible groups; values kept as computed.", ""]
        rows = [[n.where, n.quantity, n.group, f"{n.value:.3e}", f"{n.relative:.2e}", n.cause,
                 "warn" if n.warn else "note"] for n in sorted(neg, key=lambda n: -n.relative)[:40]]
        lines += _table(["where", "quantity", "group", "value", "relative", "cause", ""], rows)
        if len(neg) > 40:
            lines += ["", f"(and {len(neg) - 40} more; see results.h5)"]
        lines += [""]

    lines += ["## Restart files", "", RESTART_NOTE, "",
              "N− at r_k measures the neglected return current: the larger N−/N+ at r_k, the more a restart "
              "after layer k overstates what reaches the outer layers.", ""]
    rows = []
    for k in range(1, L + 1):
        npl, nmi = data["n_plus"][:, k], data["n_minus"][:, k]
        clipped = int(np.sum(npl < 0))
        rows.append([f"`source_after_{k}_{names[k - 1]}.yaml`", f"{npl.sum():.4e}",
                     f"{nmi.sum() / npl.sum():.3f}" if npl.sum() > 0 else "—", clipped or ""])
    lines += _table(["file", "N+ total", "N−/N+", "negative N+ set to 0"], rows) + [""]

    lines += ["## Files", ""] + [f"- `{p.parent.name + '/' if p.parent.name == 'inputs' else ''}{p.name}`" for p in files] + ["",
              "Flux units: cm⁻² per source unit (fluence for a count source, flux density for n/s). "
              "Groups ascending in energy. All values as computed (no clipping), except negative N+ entries "
              "in the restart sources, which are set to 0 there and listed above.", ""]
    return "\n".join(lines)


def write_inputs(problem: Problem, out: Path) -> list[Path]:
    """Copy the source and geometry inputs to <out>/inputs/ (see module docstring)."""
    d = Path(out) / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    files = [d / problem.yaml_path.name]
    files[0].write_text(problem.yaml_text)
    if problem.source_file is not None:
        files.append(d / problem.source_file.name)
        files[-1].write_text(problem.source_file.read_text())
    mats = {}
    for name in dict.fromkeys(_names(problem)):
        mat = problem.materials[name]
        entry = {"xs_file": str(mat.path), "sha256": mat.sha256}
        with h5py.File(mat.path, "r") as f:
            for key in ("material_definition", "weight_fractions"):
                if key in f.attrs:
                    entry[key] = json.loads(_attr(f.attrs[key]))
            if "density_g_cm3" in f.attrs:
                entry["density_g_cm3"] = float(f.attrs["density_g_cm3"])
        mats[name] = entry
    files.append(d / "layer_materials.yaml")
    yaml = YAML()
    yaml.default_flow_style = None
    buf = io.StringIO()
    yaml.dump(mats, buf)
    files[-1].write_text("# Materials of the simulation layers, copied from the xsgen files by neutron-sim\n"
                         + buf.getvalue())
    return files


def write_outputs(problem: Problem, r: MultigroupResult, out: Path) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = write_inputs(problem, out)
    files += write_restart_sources(problem, r, out)
    files.append(write_hdf5(problem, r, out / "results.h5"))
    files += write_csvs(problem, r, out)
    report = out / "REPORT.md"
    files.append(report)
    report.write_text(report_text(problem, r, files))
    return files
