"""Command line: python -m xsgen materials.yaml --sources data_sources.yaml ... (design §7)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from xsgen.generate import check_nuclide_coverage, generate_group_xs, prepare_edges
from xsgen.groups import GroupError, log_uniform_edges, make_weighting, read_group_edges
from xsgen.materials import DEFAULT_WEIGHT_TOLERANCE, MaterialError, load_materials
from xsgen.output import provenance, write_group_xs
from xsgen.report import write_report
from xsgen.providers import ProviderError, load_data_sources


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m xsgen", description="Generate multigroup cross sections per material.")
    p.add_argument("materials", type=Path, help="materials YAML/JSON file")
    p.add_argument("--sources", type=Path, required=True, help="data_sources YAML/JSON file")
    p.add_argument("--out", type=Path, default=Path("xs_out"), help="output directory (default xs_out/)")
    p.add_argument("--materials", dest="names", nargs="+", help="only these materials")
    g = p.add_argument_group("group structure")
    g.add_argument("--emin", type=float, help="eV (default: lowest provider energy)")
    g.add_argument("--emax", type=float, help="eV (default: highest provider energy)")
    g.add_argument("--groups", type=int, default=100, help="number of log-uniform groups (default 100)")
    g.add_argument("--group-edges", type=Path, help="file of ascending edges in eV (overrides --groups/--emin/--emax)")
    w = p.add_argument_group("weighting")
    w.add_argument("--weighting", choices=["1/E", "flat", "file"], default="1/E")
    w.add_argument("--weighting-file", type=Path, help="two columns: E [eV], phi (for --weighting file)")
    w.add_argument("--points-per-group", type=int, default=20,
                   help="log-spaced refinement points per group added to the native grids (default 20)")
    p.add_argument("--no-matrices", action="store_true",
                   help="cross sections only: skip transfer matrices, sigma_s/sigma_a and the transport correction")
    p.add_argument("--report", default="REPORT.md", help="run report file name in --out (default REPORT.md)")
    p.add_argument("-j", "--jobs", type=int, help="parallel processes for transfer matrices (default: all CPUs)")
    p.add_argument("--weight-tolerance", type=float, default=DEFAULT_WEIGHT_TOLERANCE,
                   help="warn if weight fractions deviate from 1 by more than this")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        materials = load_materials(args.materials, weight_tolerance=args.weight_tolerance)
        if args.names:
            unknown = sorted(set(args.names) - set(materials))
            if unknown:
                raise MaterialError(f"unknown materials {unknown}; available: {sorted(materials)}")
            materials = {n: materials[n] for n in args.names}
        sources = load_data_sources(args.sources)
        composite = sources.build()

        if args.group_edges:
            edges = read_group_edges(args.group_edges)
            structure = f"file:{args.group_edges}"
        else:
            emin = args.emin if args.emin is not None else composite.emin
            emax = args.emax if args.emax is not None else composite.emax
            edges = log_uniform_edges(emin, emax, args.groups)
            structure = f"log-uniform {args.groups} groups [{emin:g}, {emax:g}] eV"
        edges = prepare_edges(edges, composite)
        check_nuclide_coverage(materials, composite, edges)
        weighting = make_weighting(args.weighting, args.weighting_file)

        prov = provenance({
            "materials": args.materials,
            "data_sources": args.sources,
            "group_edges": args.group_edges,
            "weighting_file": args.weighting_file,
        })
        cache: dict = {}
        results = []
        for name, material in materials.items():
            result = generate_group_xs(material, composite, edges, weighting,
                                       sources.options.allow_free_gas_fallback, args.points_per_group,
                                       matrices=not args.no_matrices, transfer_cache=cache,
                                       workers=args.jobs)
            out = write_group_xs(args.out / f"{name}.h5", result, composite.metadata(), structure, prov)
            results.append((result, out))
            print(f"{name}: {out}")
        settings = {
            "Transfer matrices": "no (--no-matrices)" if args.no_matrices else "P0 + transport correction",
            "allow_free_gas_fallback": sources.options.allow_free_gas_fallback,
            "boundary_blend": sources.options.boundary_blend,
            "missing_nuclide_data": sources.options.missing_nuclide_data,
        }
        report = write_report(args.out / args.report, results, composite.metadata(), structure, prov, settings)
        print(f"report: {report}")
    except (MaterialError, ProviderError, GroupError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
