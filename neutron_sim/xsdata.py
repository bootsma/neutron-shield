"""Load xsgen material files (<data_dir>/<name>.h5) and check them for use by the solver.

Format: xsgen/README.md §8 and §11 (ascending groups, edges in eV, cross sections and
[from, to] matrices in 1/cm).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REQUIRED_DATASETS = ("group_edges", "sigma_t", "sigma_tr", "nu_scatter_matrix", "nu_scatter_matrix_tc")
EDGES_RTOL = 1e-10
UPSCATTER_RTOL = 1e-12  # relative to the row sum; smaller entries are round-off


@dataclass(frozen=True)
class MaterialXS:
    name: str
    path: Path
    sha256: str
    group_edges: np.ndarray  # G+1, eV, ascending
    sigma_t: np.ndarray  # G, 1/cm
    sigma_tr: np.ndarray  # G, 1/cm
    nu_scatter: np.ndarray  # G x G [from, to], 1/cm
    nu_scatter_tc: np.ndarray  # G x G, transport-corrected diagonal (may be negative)
    sigma_a: np.ndarray | None = None  # G, reactions without an outgoing neutron (optional; balance split)
    attrs: dict = field(default_factory=dict)  # provenance-related attributes, as strings/floats

    @property
    def n_groups(self) -> int:
        return len(self.sigma_t)

    def total(self, transport_correction: bool) -> np.ndarray:
        return self.sigma_tr if transport_correction else self.sigma_t

    def scatter(self, transport_correction: bool) -> np.ndarray:
        return self.nu_scatter_tc if transport_correction else self.nu_scatter

    @property
    def upscatter_groups(self) -> np.ndarray:
        """Groups whose scattering to higher groups exceeds UPSCATTER_RTOL of their row sum.

        The 20 MeV xsgen files carry round-off upscatter (~1e-17 of the row) up to ~15 MeV; an
        exact != 0 test would turn the whole matrix into one upscatter block.
        """
        up = np.triu(np.abs(self.nu_scatter), k=1).sum(axis=1)
        row = np.abs(self.nu_scatter).sum(axis=1)
        return np.nonzero(up > UPSCATTER_RTOL * row)[0]


_ATTRS = ("material", "xsgen_version", "group_structure", "thermal_cutoff_eV", "provenance",
          "input_sha256", "negative_tc_diagonal_groups", "scattering_order", "scattering_correction")


def _attr(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_material(name: str, data_dir: Path, transport_correction: bool = True) -> tuple[MaterialXS | None, list[str]]:
    """Read and check one material file. Returns (material or None, error messages)."""
    import h5py

    path = Path(data_dir) / f"{name}.h5"
    if not path.is_file():
        return None, [f"material {name!r}: file not found: {path}"]
    where = f"material {name!r} ({path})"
    try:
        with h5py.File(path, "r") as f:
            missing = [d for d in REQUIRED_DATASETS if d not in f]
            if missing:
                hint = " (cross sections only? rerun xsgen with matrices)" if "nu_scatter_matrix_tc" in missing else ""
                return None, [f"{where}: missing dataset(s) {', '.join(missing)}{hint}"]
            data = {d: np.asarray(f[d][()], dtype=float) for d in REQUIRED_DATASETS}
            sigma_a = np.asarray(f["sigma_a"][()], dtype=float) if "sigma_a" in f else None
            order = _attr(f.attrs.get("group_order"))
            attrs = {k: _attr(f.attrs[k]) for k in _ATTRS if k in f.attrs}
    except OSError as e:
        return None, [f"{where}: cannot read as HDF5: {e}"]

    errors = []
    if order != "ascending":
        errors.append(f"{where}: group_order is {order!r}, expected 'ascending'")
    edges = data["group_edges"]
    G = len(edges) - 1
    if edges.ndim != 1 or G < 1:
        return None, errors + [f"{where}: group_edges must be a 1-D array with at least 2 values"]
    if not np.all(np.isfinite(edges)) or edges[0] <= 0 or np.any(np.diff(edges) <= 0):
        errors.append(f"{where}: group_edges must be finite, > 0 and strictly increasing")
    for d in ("sigma_t", "sigma_tr"):
        if data[d].shape != (G,):
            errors.append(f"{where}: {d} has shape {data[d].shape}, expected ({G},)")
    for d in ("nu_scatter_matrix", "nu_scatter_matrix_tc"):
        if data[d].shape != (G, G):
            errors.append(f"{where}: {d} has shape {data[d].shape}, expected ({G}, {G})")
    if errors:
        return None, errors
    for d in REQUIRED_DATASETS:
        if not np.all(np.isfinite(data[d])):
            errors.append(f"{where}: {d} contains non-finite values")
    tot_name = "sigma_tr" if transport_correction else "sigma_t"
    bad = np.nonzero(~(data[tot_name] > 0))[0]
    if len(bad):
        errors.append(f"{where}: {tot_name} <= 0 in group(s) {bad.tolist()} (ascending, 0-based)")
    if errors:
        return None, errors
    return MaterialXS(
        name=name, path=path, sha256=sha256_file(path), group_edges=edges,
        sigma_t=data["sigma_t"], sigma_tr=data["sigma_tr"],
        nu_scatter=data["nu_scatter_matrix"], nu_scatter_tc=data["nu_scatter_matrix_tc"], attrs=attrs,
        sigma_a=sigma_a if sigma_a is not None and sigma_a.shape == (G,) else None,
    ), []


def load_materials(names, data_dir: Path, transport_correction: bool = True) -> tuple[dict[str, MaterialXS], list[str]]:
    """Load each distinct material once and check that all share the same group edges."""
    materials: dict[str, MaterialXS] = {}
    errors: list[str] = []
    for name in dict.fromkeys(names):
        mat, errs = load_material(name, data_dir, transport_correction)
        errors += errs
        if mat is not None:
            materials[name] = mat
    if materials:
        ref = next(iter(materials.values()))
        for mat in list(materials.values())[1:]:
            if mat.group_edges.shape != ref.group_edges.shape or not np.allclose(
                mat.group_edges, ref.group_edges, rtol=EDGES_RTOL, atol=0
            ):
                errors.append(
                    f"material {mat.name!r}: group_edges differ from {ref.name!r} "
                    f"({mat.n_groups} vs {ref.n_groups} groups, "
                    f"[{mat.group_edges[0]:.6g}, {mat.group_edges[-1]:.6g}] vs "
                    f"[{ref.group_edges[0]:.6g}, {ref.group_edges[-1]:.6g}] eV); all layers need the same groups"
                )
    return materials, errors


def provenance_summary(mat: MaterialXS) -> dict:
    """Short provenance record for reports (xsgen command, version, timestamp, input hashes)."""
    prov = mat.attrs.get("provenance")
    try:
        prov = json.loads(prov) if isinstance(prov, str) else (prov or {})
    except json.JSONDecodeError:
        prov = {"raw": prov}
    return {
        "file": str(mat.path), "sha256": mat.sha256, "xsgen_version": mat.attrs.get("xsgen_version"),
        "command": prov.get("command"), "timestamp_utc": prov.get("timestamp_utc"),
        "group_structure": mat.attrs.get("group_structure"),
    }
