"""Synthetic xsgen-format material files and simulation YAML writers for neutron_sim tests."""

from pathlib import Path

import h5py
import numpy as np

EDGES = np.array([1e-5, 1.0, 1e3, 1e6, 2e7])  # 4 groups, eV


def write_xs(path: Path, edges=EDGES, sigma_t=None, sigma_tr=None, S=None, S_tc=None,
             group_order="ascending", skip=()):
    G = len(edges) - 1
    sigma_t = np.full(G, 1.0) if sigma_t is None else np.asarray(sigma_t, float)
    sigma_tr = sigma_t * 0.9 if sigma_tr is None else np.asarray(sigma_tr, float)
    S = np.diag(np.full(G, 0.5)) if S is None else np.asarray(S, float)
    S_tc = S - np.diag(sigma_t - sigma_tr) if S_tc is None else np.asarray(S_tc, float)
    data = {"group_edges": edges, "sigma_t": sigma_t, "sigma_tr": sigma_tr,
            "nu_scatter_matrix": S, "nu_scatter_matrix_tc": S_tc}
    with h5py.File(path, "w") as f:
        for k, v in data.items():
            if k not in skip:
                f[k] = v
        if group_order is not None:
            f.attrs["group_order"] = group_order
        f.attrs["material"] = path.stem
        f.attrs["xsgen_version"] = "test"
    return path


SIM = """\
source:
  energy_units: MeV
  energy_edges: [1, 2, 14.1]
  spectrum: [0.4, 0.6]
geometry:
  - {name: mat_a, thickness: 30, units: cm}
  - {name: mat_b, thickness: 0.5, units: m}
"""
