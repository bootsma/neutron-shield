"""neutron-sim command line: `neutron-sim simulation.yaml [-d xs_out] [-o sim_out/<stem>]`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .load import InputError, Problem, load_problem


def _summary(p: Problem) -> str:
    sim = p.simulation
    s = p.source_groups
    nz = np.nonzero(s)[0]
    lines = [
        f"input: {p.yaml_path}" + (f" (source from {p.source_file})" if p.source_file else ""),
        f"groups: {p.n_groups} [{p.group_edges[0]:.4g}, {p.group_edges[-1]:.4g}] eV from {p.data_dir}",
        f"source: total {s.sum():.6g} in groups {nz.min()}-{nz.max()} (ascending, 0-based), "
        f"cavity radius {sim.source.radius_cm:g} cm",
        "layers (outer radius):",
    ]
    for layer, r in zip(sim.geometry, p.outer_radii_cm):
        lines.append(f"  {layer.name:<24} {layer.thickness_cm:10.4g} cm  -> r = {r:.6g} cm")
    st = sim.settings
    lines.append(
        f"settings: S{st.angular_order}, transport_correction={st.transport_correction}, "
        f"max_cell_optical_thickness={st.max_cell_optical_thickness:g}, tolerance={st.tolerance:g}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="neutron-sim", description=__doc__)
    ap.add_argument("simulation", type=Path, help="simulation YAML")
    ap.add_argument("-d", "--data-dir", type=Path, default=Path("xs_out"), help="xsgen output folder (default: xs_out)")
    ap.add_argument("-o", "--output", type=Path, default=None, help="output folder (default: sim_out/<yaml stem>)")
    ap.add_argument("--check", action="store_true", help="validate the inputs only")
    args = ap.parse_args(argv)

    try:
        problem = load_problem(args.simulation, args.data_dir)
    except InputError as e:
        print(f"neutron-sim: {len(e.errors)} input error(s), nothing computed:\n{e}", file=sys.stderr)
        return 1
    print(_summary(problem))
    if args.check:
        print("inputs OK")
        return 0
    print("neutron-sim: inputs OK; the transport solver is not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
