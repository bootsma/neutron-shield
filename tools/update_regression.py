#!/usr/bin/env python
"""Write the golden values used by tests/test_regression.py (design §11 step 9).

Usage:
    python tools/update_regression.py            # rewrite tests/data/regression.json

Run it only after a deliberate change to the physics or the nuclear data, and say why in
the commit message: the regression test exists to catch every other change.

Cases (coarse groups to stay fast):
  endf8:   every material of examples/materials.yaml, 12 groups [1e-5, 2e7] eV, cross
           sections; water also with transfer matrices (sigma_s, mu_bar, sigma_tr).
  1gev:    examples/data_sources_1gev.yaml (missing_nuclide_data: drop), water and
           concrete_ordinary, 8 groups [1e5, 1e9] eV, cross sections only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xsgen.generate import generate_group_xs, prepare_edges  # noqa: E402
from xsgen.groups import InverseEWeighting, log_uniform_edges  # noqa: E402
from xsgen.materials import load_materials  # noqa: E402
from xsgen.providers import load_data_sources  # noqa: E402

OUT = ROOT / "tests" / "data" / "regression.json"
XS = ("sigma_t", "sigma_elastic", "sigma_nonelastic", "sigma_capture")
MATRIX_XS = ("sigma_s", "sigma_a", "mu_bar", "sigma_tr")

CASES = {
    "endf8": {"sources": "examples/data_sources.yaml", "emin": 1e-5, "emax": 2e7, "groups": 12,
              "materials": None, "matrices": ["water"]},
    "1gev": {"sources": "examples/data_sources_1gev.yaml", "emin": 1e5, "emax": 1e9, "groups": 8,
             "materials": ["water", "concrete_ordinary"], "matrices": []},
}


def compute(case: dict) -> dict:
    """{material: {quantity: list}} for one case (also used by the test)."""
    composite = load_data_sources(ROOT / case["sources"]).build()
    materials = load_materials(ROOT / "examples" / "materials.yaml")
    names = case["materials"] or list(materials)
    edges = prepare_edges(log_uniform_edges(case["emin"], case["emax"], case["groups"]), composite)
    out = {"_edges": edges.tolist()}
    for name in names:
        with_matrices = name in case["matrices"]
        r = generate_group_xs(materials[name], composite, edges, InverseEWeighting(), matrices=with_matrices)
        keys = XS + (MATRIX_XS if with_matrices else ())
        out[name] = {k: np.asarray(r.xs[k]).tolist() for k in keys}
    return out


def main() -> int:
    data = {name: {"case": case, "values": compute(case)} for name, case in CASES.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: " + ", ".join(f"{k} ({len(v['values']) - 1} materials)"
                                                           for k, v in data.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
