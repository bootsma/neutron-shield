"""Run report (REPORT.md) written next to the generated HDF5 files.

States what was used (inputs, nuclear data files with checksums, settings, assumptions)
and the result of consistency and sanity checks for every material, so a dataset can
be reviewed and reproduced without the nuclear data library at hand.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from xsgen.generate import GroupResult
from xsgen.output import ASSUMPTIONS, sha256_file

#: Reference energies (eV) for the summary table of each material.
PROBE_ENERGIES = {"thermal 0.0253 eV": 0.0253, "1 eV": 1.0, "1 keV": 1e3, "100 keV": 1e5,
                  "1 MeV": 1e6, "14 MeV": 1.4e7}


@dataclass
class Check:
    name: str
    status: str      # PASS, WARN, INFO, FAIL
    detail: str


# --------------------------------------------------------------------------- checks


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    scale = np.maximum(np.abs(b), 1e-300)
    return float(np.max(np.abs(a - b) / scale)) if a.size else 0.0


def material_checks(r: GroupResult) -> list[Check]:
    xs, e = r.xs, r.edges
    out: list[Check] = []

    def add(name, ok, detail, fail="FAIL"):
        out.append(Check(name, "PASS" if ok else fail, detail))

    adj = [f"{p.provider}: {n}" for p in r.parts for n in p.composition_notes]
    out.append(Check("Nuclide coverage", "WARN" if adj else "PASS",
                     f"{len(adj)} composition adjustment(s) for missing data (missing_nuclide_data: drop; listed below)"
                     if adj else "every provider has every nuclide"))
    neg = [k for k, v in xs.items() if k != "mu_bar" and (v < 0).any()]
    add("Cross sections non-negative", not neg, "all >= 0" if not neg else f"negative: {neg}")
    d = _rel(xs["sigma_elastic"] + xs["sigma_nonelastic"], xs["sigma_t"])
    add("sigma_t = sigma_elastic + sigma_nonelastic", d < 1e-5, f"max relative difference {d:.1e} (tolerance 1e-5)", "WARN")
    cap_ok = True
    if "sigma_a" in xs:
        cap_ok = bool((xs["sigma_capture"] <= xs["sigma_a"] * (1 + 1e-9) + 1e-300).all())
        add("sigma_capture <= sigma_a", cap_ok, "capture is part of the no-neutron-out reactions", "WARN")
    if not r.matrices:
        out.append(Check("Transfer matrices", "INFO", "not generated (--no-matrices)"))
        return out

    ti, m = r.transfer_info, r.matrices
    s, p, tc = m["scatter_matrix"], m["nu_scatter_matrix"], m["nu_scatter_matrix_tc"]
    dev = ti["row_sum_max_relative_deviation"]
    add("Scatter-matrix row sums = sigma_t - sigma_a", dev <= 1e-4,
        f"largest deviation before row renormalization {dev:.1e} (limit 1e-4; enforced)")
    d = _rel(s.sum(axis=1), xs["sigma_s"])
    add("sigma_s = row sums of scatter_matrix", d < 1e-10, f"max relative difference {d:.1e}")
    corr = np.diag(p) - np.diag(tc)
    d = _rel(xs["sigma_tr"], xs["sigma_t"] - corr)
    add("sigma_tr = sigma_t - (diagonal of nu_scatter_matrix - nu_scatter_matrix_tc)", d < 1e-10,
        f"max relative difference {d:.1e}")
    full = xs["mu_bar"] * p.sum(axis=1)
    keep = np.ones(len(full), dtype=bool)
    keep[ti.get("tc_capped_groups", [])] = False
    d = _rel(corr[keep], full[keep]) if keep.any() else 0.0
    add("correction = mu_bar * nu_sigma_s outside tc_capped_groups", d < 1e-10,
        f"max relative difference {d:.1e}; capped (> {ti.get('transport_correction_cap_eV', 0):.3g} eV, "
        f"in-group production): {len(ti.get('tc_capped_groups', []))} groups")
    add("Uncorrected matrices non-negative", bool((s >= -1e-15).all() and (p >= -1e-15).all()),
        f"min element {min(s.min(), p.min()):.2e}")
    off = ~np.eye(len(tc), dtype=bool)
    add("nu_scatter_matrix_tc differs only on the diagonal", bool(np.array_equal(tc[off], p[off])), "")
    cut = ti["thermal_cutoff_eV"]
    above = e[:-1] >= cut
    up = float(np.triu(s, 1)[above].sum() / max(s[above].sum(), 1e-300)) if above.any() else 0.0
    add("No upscatter above the thermal cutoff", up < 1e-6,
        f"cutoff {cut:.4g} eV; upscatter fraction above it {up:.1e} (enforced)")
    add("mu_bar within [-1, 1]", bool((np.abs(xs["mu_bar"]) <= 1).all()),
        f"range [{xs['mu_bar'].min():.3f}, {xs['mu_bar'].max():.3f}]")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(s.sum(axis=1) > 0, p.sum(axis=1) / s.sum(axis=1), 1.0)
    out.append(Check("Neutron yield per scattering event (production/count)", "INFO",
                     f"range [{ratio.min():.4f}, {ratio.max():.4f}]; > 1 from (n,2n) etc., < 1 where MT5 yields < 1"))
    ng = ti["negative_tc_diagonal_groups"]
    out.append(Check("Negative transport-corrected diagonals", "INFO",
                     f"{len(ng)} groups (allowed, design §7.2)" + (f": {_ranges(ng)}" if ng else "")))
    fb = ti["mu_bar_fallback_nuclides"]
    out.append(Check("Elastic angular data", "WARN" if fb else "PASS",
                     f"isotropic-CM fallback used for {fb}" if fb else "library angular distributions for all nuclides"))
    tsl_fb = [n for part in r.parts for n in part.tsl_fallbacks]
    out.append(Check("Thermal scattering (TSL)", "WARN" if tsl_fb else "PASS",
                     f"free gas used instead of the requested TSL for {tsl_fb}" if tsl_fb
                     else "requested TSL tables applied" if any(p.tsl for p in r.parts) else "free gas (no TSL requested)"))
    w = ti["warnings"]
    out.append(Check("Energy balance of library distributions", "WARN" if w else "PASS",
                     f"{len(w)} reaction(s) exceed E + Q somewhere (library data, reproduced as in OpenMC; listed below)"
                     if w else "nu * mean E' <= E + Q everywhere"))
    return out


def _ranges(groups: list[int]) -> str:
    if not groups:
        return ""
    out, start, prev = [], groups[0], groups[0]
    for g in groups[1:] + [None]:
        if g is not None and g == prev + 1:
            prev = g
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if g is not None:
            start = prev = g
    return ", ".join(out)


# --------------------------------------------------------------------------- formatting


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _g(x: float) -> str:
    return f"{x:.4g}"


def _probe_rows(r: GroupResult) -> list[list[str]]:
    rows = []
    for label, energy in PROBE_ENERGIES.items():
        if not r.edges[0] <= energy < r.edges[-1]:
            continue
        g = int(np.searchsorted(r.edges, energy, side="right") - 1)
        xs = r.xs
        row = [label, f"{g} [{_g(r.edges[g])}, {_g(r.edges[g + 1])}]", _g(xs["sigma_t"][g]),
               _g(1 / xs["sigma_t"][g]) if xs["sigma_t"][g] > 0 else "inf"]
        if r.matrices:
            row += [_g(xs["sigma_s"][g]), _g(xs["sigma_a"][g]), f"{xs['mu_bar'][g]:.3f}", _g(xs["sigma_tr"][g])]
        else:
            row += [_g(xs["sigma_elastic"][g]), _g(xs["sigma_capture"][g])]
        rows.append(row)
    return rows


def _hash_files(files: dict[str, str], cache: dict[str, str]) -> list[list[str]]:
    rows = []
    for name, path in files.items():
        if path not in cache:
            try:
                cache[path] = sha256_file(path)
            except OSError as e:
                cache[path] = f"unreadable: {e}"
        rows.append([f"`{name}`", f"`{path}`", f"`{cache[path][:16]}…`"])
    return rows


# --------------------------------------------------------------------------- report


def write_report(
    path: str | Path,
    results: list[tuple[GroupResult, Path]],
    provider_metadata: dict[str, Any],
    group_structure: str,
    prov: dict[str, Any],
    settings: dict[str, Any],
) -> Path:
    """Write REPORT.md describing one xsgen run (all materials of the run)."""
    import h5py
    import openmc

    path = Path(path)
    file_hashes: dict[str, str] = {}
    first = results[0][0]
    edges = first.edges
    L: list[str] = []
    a = L.append

    a("# xsgen run report\n")
    a(f"Generated {prov.get('timestamp_utc', '')} by xsgen {prov.get('xsgen_version', '')}. "
      "The HDF5 files in this folder are self-contained: the nuclear data library is not needed "
      "to use them, only to regenerate them.\n")
    statuses = [(r.material.name, c) for r, _ in results for c in material_checks(r)]
    n_fail = sum(c.status == "FAIL" for _, c in statuses)
    n_warn = sum(c.status == "WARN" for _, c in statuses)
    a(f"**Summary:** {len(results)} materials, {len(edges) - 1} groups, "
      f"{'matrices P0 + transport correction' if first.matrices else 'cross sections only'}. "
      f"Checks: {n_fail} FAIL, {n_warn} WARN.\n")

    a("## Outputs\n")
    rows = []
    for r, out in results:
        m = r.material
        tsl = ", ".join(f"{k}: {v}" for p in r.parts for k, v in p.tsl.items()) or "free gas"
        rows.append([f"`{out.name}`", m.name, f"{m.density.g_per_cm3:.5g}", f"{m.temperature:g}",
                     sum(len(p.nuclide_densities) for p in r.parts), tsl, f"`{sha256_file(out)[:16]}…`"])
    a(_table(["File", "Material", "Density (g/cm³)", "T (K)", "Nuclides", "TSL", "SHA-256"], rows) + "\n")

    a("## Reproduce\n")
    a(f"```bash\n{prov.get('command', '')}\n```\n")
    a("Inputs:\n")
    a(_table(["Input", "Path", "SHA-256"],
             [[k, f"`{prov['input_paths'][k]}`", f"`{v[:16]}…`"] for k, v in prov.get("input_sha256", {}).items()]) + "\n")
    a(f"Software: Python {platform.python_version()}, numpy {np.__version__}, openmc {openmc.__version__}, "
      f"h5py {h5py.__version__}, {platform.system()} {platform.machine()}.\n")

    a("## Nuclear data\n")
    a(_table(["Provider", "Type", "Energy range (eV)", "Library"],
             [[p["name"], p["type"], f"[{_g(p['energy_range_eV'][0])}, {_g(p['energy_range_eV'][1])})",
               f"`{p.get('cross_sections_xml', p.get('path', ''))}`"] for p in provider_metadata["providers"]]) + "\n")
    bounds = provider_metadata.get("boundaries_eV", [])
    a(f"Library boundaries (group edges, hard switch): {', '.join(_g(b) for b in bounds) or 'none'}.\n")
    for p in provider_metadata["providers"]:
        temps = p.get("temperatures_used_K", {})
        if temps:
            pairs = sorted({(k.split('@')[1], round(v, 1)) for k, v in temps.items()})
            a(f"Temperatures ({p['name']}): " + "; ".join(f"requested {req} K → tabulated {used} K" for req, used in pairs)
              + " (nearest tabulated temperature, A10).\n")
        files = p.get("data_files", {})
        if files:
            a(f"<details><summary>{len(files)} data files read by provider '{p['name']}' (with SHA-256)</summary>\n")
            a(_table(["Data", "File", "SHA-256"], _hash_files(files, file_hashes)) + "\n")
            a("</details>\n")

    a("## Settings\n")
    a(_table(["Setting", "Value"], [
        ["Group structure", group_structure],
        ["Groups", f"{len(edges) - 1}, ascending (group 0 = lowest energy), [{_g(edges[0])}, {_g(edges[-1])}] eV"],
        ["Weighting spectrum", json.dumps(first.weighting)],
        ["Refinement points per group", first.points_per_group],
        *[[k, v] for k, v in settings.items()],
        ["Thermal cutoff", f"{first.transfer_info.get('thermal_cutoff_eV', float('nan')):.4g} eV (TSL upper energy / 400 kT)"
         if first.matrices else "n/a"],
    ]) + "\n")
    a("Assumptions (also stored in every file's `assumptions` attribute):\n")
    a(_table(["#", "Assumption"], [[k, v] for k, v in ASSUMPTIONS.items()]) + "\n")
    a("Physics and method: see `xsgen/README.md` in the repository.\n")

    for r, out in results:
        m = r.material
        a(f"## Material `{m.name}`\n")
        a(f"Density {m.density.g_per_cm3:.6g} g/cm³, temperature {m.temperature:g} K"
          + (f", source: {m.source}" if m.source else "") + ".\n")
        checks = material_checks(r)
        a(_table(["Check", "Result", "Detail"], [[c.name, f"**{c.status}**", c.detail] for c in checks]) + "\n")
        if r.matrices:
            a("Values (macroscopic, 1/cm; mfp = 1/Σ_t in cm):\n")
            a(_table(["Energy", "Group [eV]", "Σ_t", "mfp", "Σ_s", "Σ_a", "μ̄", "Σ_tr"], _probe_rows(r)) + "\n")
        else:
            a(_table(["Energy", "Group [eV]", "Σ_t", "mfp", "Σ_elastic", "Σ_capture"], _probe_rows(r)) + "\n")
        wf = m.weight_fractions()
        a("<details><summary>Composition and nuclide densities</summary>\n")
        a(_table(["Element/nuclide", "Weight fraction"], [[k, f"{v:.6g}"] for k, v in wf.items()]) + "\n")
        for part in r.parts:
            a(f"Provider '{part.provider}' [{_g(part.energy_range[0])}, {_g(part.energy_range[1])}] eV, "
              f"{part.grid_points} collapse grid points:\n")
            a(_table(["Nuclide", "N (atoms/b·cm)", "TSL"],
                     [[k, f"{n:.6e}", part.tsl.get(k, "")] for k, n in part.nuclide_densities.items()]) + "\n")
        a("</details>\n")
        adj = [(p.provider, p.energy_range, n) for p in r.parts for n in p.composition_notes]
        if adj:
            a("Composition adjustments for missing nuclear data (only within that provider's energy range):\n")
            a("\n".join(f"- {prov} [{_g(rng[0])}, {_g(rng[1])}] eV: {n}" for prov, rng, n in adj) + "\n")
        if r.matrices and r.transfer_info["warnings"]:
            a("<details><summary>Library energy-balance warnings</summary>\n")
            a("\n".join(f"- {w}" for w in r.transfer_info["warnings"]) + "\n")
            a("</details>\n")
        if r.notes:
            a("Notes:\n" + "\n".join(f"- {n}" for n in r.notes) + "\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))
    return path
