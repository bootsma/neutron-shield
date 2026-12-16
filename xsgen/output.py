"""HDF5 writer and provenance metadata (design §7, §2.5)."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

import xsgen
from xsgen.generate import GroupResult

#: v1 assumptions (§10); every output file records them.
ASSUMPTIONS: dict[str, str] = {
    "A1": "weighting spectrum: see attribute 'weighting' (default 1/E)",
    "A2": "group structure: see attribute 'group_structure'",
    "A3": "P0 matrices from library distributions for all neutron-emitting reactions; free-gas "
          "kernel below 400 kT and S(alpha,beta) below the TSL upper energy; target at rest above",
    "A4": "transport correction from the P1 moment of the same kernels (diagonal of "
          "nu_scatter_matrix_tc); isotropic-CM elastic fallback listed in mu_bar_fallback_nuclides; "
          "negative corrected diagonals allowed (negative_tc_diagonal_groups); above "
          "transport_correction_cap_eV (20 MeV) the correction is capped at the in-group production "
          "nu_scatter_matrix[g, g] (tc_capped_groups), because secondary neutrons make "
          "mu_bar * nu_sigma_s exceed sigma_t there",
    "A5": "impurities ppm by weight; main composition scaled by (1 - sum w_imp)",
    "A6": "sigma_a = sigma_t - sigma_s = reactions with no outgoing neutron",
    "A7": "secondary neutrons only as described by the evaluated library",
    "A8": "provider ranges contiguous, no overlap; hard switch at boundaries, which are group edges",
    "A9": "free gas unless TSL specified; missing TSL is an error unless allow_free_gas_fallback",
    "A10": "temperature: nearest tabulated temperature (see provider metadata)",
    "A11": "collapse on union of native energy grids (+ refinement points); infinitely dilute",
    "A12": "missing nuclide in a needed provider: error, or (drop) natural elements renormalized over the "
           "isotopes present and other nuclides dropped within that provider's range; see composition_adjustments",
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _command_line() -> str:
    import shlex

    argv = list(sys.argv)
    if argv and argv[0].endswith(("xsgen/__main__.py", "xsgen\\__main__.py")):
        argv = ["python", "-m", "xsgen"] + argv[1:]
    return " ".join(shlex.quote(a) for a in argv)


def provenance(inputs: dict[str, str | Path | None]) -> dict[str, Any]:
    """Input-file hashes, command line, code version and timestamp."""
    return {
        "input_sha256": {k: sha256_file(v) for k, v in inputs.items() if v is not None},
        "input_paths": {k: str(Path(v).resolve()) for k, v in inputs.items() if v is not None},
        "command": _command_line(),
        "xsgen_version": xsgen.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_group_xs(
    path: str | Path,
    result: GroupResult,
    provider_metadata: dict[str, Any],
    group_structure: str,
    prov: dict[str, Any],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = result.material
    with h5py.File(path, "w") as f:
        f.create_dataset("group_edges", data=result.edges).attrs["units"] = "eV"
        for name, values in result.xs.items():
            f.create_dataset(name, data=values).attrs["units"] = "1" if name == "mu_bar" else "1/cm"
        for name, values in result.matrices.items():
            ds = f.create_dataset(name, data=values, compression="gzip")
            ds.attrs["units"] = "1/cm"
            ds.attrs["index"] = "[from_group, to_group]"

        nd = f.create_group("nuclide_densities")
        nd.attrs["units"] = "atoms/(barn cm)"
        for part in result.parts:
            g = nd.create_group(part.provider)
            g.attrs["energy_range_eV"] = np.array(part.energy_range)
            keys = list(part.nuclide_densities)
            g.create_dataset("nuclides", data=np.array(keys, dtype=h5py.string_dtype()))
            g.create_dataset("density", data=np.array([part.nuclide_densities[k] for k in keys]))

        a = f.attrs
        a["material"] = m.name
        a["density_g_cm3"] = m.density.g_per_cm3
        a["temperature_requested_K"] = m.temperature
        a["source"] = m.source or ""
        a["material_definition"] = m.model_dump_json(exclude_none=True)
        a["weight_fractions"] = json.dumps(m.weight_fractions())
        a["tsl"] = json.dumps({p.provider: (p.tsl or "free gas") for p in result.parts})
        a["tsl_free_gas_fallback"] = json.dumps({p.provider: p.tsl_fallbacks for p in result.parts if p.tsl_fallbacks})
        a["weighting"] = json.dumps(result.weighting)
        a["group_structure"] = group_structure
        a["n_groups"] = len(result.edges) - 1
        a["group_order"] = "ascending"
        a["points_per_group_refinement"] = result.points_per_group
        a["matrix_index_convention"] = "M[from_group, to_group]"
        if result.matrices:
            ti = result.transfer_info
            a["scattering_order"] = "P0"
            a["scattering_correction"] = "transport_corrected"
            a["thermal_cutoff_eV"] = ti["thermal_cutoff_eV"]
            a["negative_tc_diagonal_groups"] = np.array(ti["negative_tc_diagonal_groups"], dtype=int)
            a["transport_correction_cap_eV"] = ti["transport_correction_cap_eV"]
            a["tc_capped_groups"] = np.array(ti["tc_capped_groups"], dtype=int)
            a["mu_bar_fallback_nuclides"] = json.dumps(ti["mu_bar_fallback_nuclides"])
            a["row_sum_max_relative_deviation"] = ti["row_sum_max_relative_deviation"]
            a["transfer_warnings"] = json.dumps(ti["warnings"])
        else:
            a["scattering_order"] = "none (cross sections only)"
        a["library_boundaries_eV"] = np.array(provider_metadata.get("boundaries_eV", []), dtype=float)
        a["providers"] = json.dumps(provider_metadata)
        a["missing_nuclide_data"] = provider_metadata.get("missing_nuclide_data", "error")
        # {provider: [note, ...]}: renormalized natural elements / dropped nuclides (policy "drop")
        a["composition_adjustments"] = json.dumps({p.provider: p.composition_notes
                                                   for p in result.parts if p.composition_notes})
        a["assumptions"] = json.dumps(ASSUMPTIONS)
        a["provenance"] = json.dumps(prov)
        a["input_sha256"] = json.dumps(prov.get("input_sha256", {}))
        a["xsgen_version"] = prov.get("xsgen_version", xsgen.__version__)
        a["timestamp_utc"] = prov.get("timestamp_utc", "")
        a["notes"] = json.dumps(result.notes)
    return path
