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


def _result_summary(p: Problem, r) -> str:
    b, st = r.balance, r.stats
    f = r.mesh.layer_faces
    n_plus = r.crossing_out[:, f].sum(axis=0)
    n_minus = r.crossing_in[:, f].sum(axis=0)
    block = f"groups 0-{r.upscatter_top}" if r.upscatter_top >= 0 else "none"
    lines = [
        f"solved in {st.seconds:.1f} s: {r.mesh.n_cells} cells, S{r.settings['angular_order']}, upscatter block {block}, "
        f"{int(st.iterations.max())} GMRES iterations max per solve",
        f"balance: source {b.source:.6g} = net removal {b.net_removal:.6g} + leakage {b.leakage:.6g} "
        f"(relative error {b.relative_error:.1e})",
    ]
    if b.absorption is not None:
        lines.append(f"         absorption {b.absorption:.6g}, net (n,xn) production {b.production:.6g}")
    lines.append(f"{'interface':<28}{'r (cm)':>10}{'N+ (out)':>14}{'N- (in)':>14}")
    names = ["source" if p.simulation.source.radius_cm == 0 else "cavity"] + [la.name for la in p.simulation.geometry]
    for k, name in enumerate(names):
        lines.append(f"{name:<28}{r.mesh.edges[f[k]]:>10.4g}{n_plus[k]:>14.4e}{n_minus[k]:>14.4e}")
    neg = int(r.negative_total_cells.sum())
    if neg:
        lines.append(f"note: {neg} group-cells with negative total flux (see REPORT.md, negative values check)")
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
    from .multigroup import solve_problem
    from .solver import ConvergenceError

    try:
        result = solve_problem(problem, progress=lambda m: print(f"  {m}", flush=True))
    except ConvergenceError as e:
        print(f"neutron-sim: {e}", file=sys.stderr)
        return 3
    print(_result_summary(problem, result))
    from .outputs import negative_values, write_outputs

    out = args.output or Path("sim_out") / args.simulation.stem
    files = write_outputs(problem, result, out)
    print(f"wrote {len(files)} files to {out}/ (see REPORT.md)")
    warn = [n for n in negative_values(problem, result) if n.warn]
    if warn:
        causes = ", ".join(sorted({n.cause for n in warn}))
        print(f"WARNING: {len(warn)} significant negative value(s) in the outputs ({causes}); "
              "see 'Negative values check' in REPORT.md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
