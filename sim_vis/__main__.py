"""sim-vis: figures of neutron-sim inputs and results.

  sim-vis input  examples/simulation.yaml -d xs_1gev     # geometry + source, before running
  sim-vis input  sim_out/simulation                      # the same, from a run's inputs/ copy
  sim-vis output sim_out/simulation                      # all figures of a run -> sim_out/simulation/figures/

Without installing: python -m sim_vis ... from the repository root.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sim-vis", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("input", help="geometry (layers, materials) and source spectrum")
    pi.add_argument("path", type=Path, help="simulation YAML, or a neutron-sim output folder")
    pi.add_argument("-d", "--data-dir", type=Path, default=Path("xs_out"),
                    help="xsgen folder for the material compositions when not in an output folder (default: xs_out)")
    pi.add_argument("-o", "--output", type=Path, help="figure file (default: input.png next to the YAML, "
                                                       "or <run>/figures/input.png)")

    po = sub.add_parser("output", help="all figures of a run: input, spectra after each layer, layer flux")
    po.add_argument("run_dir", type=Path, help="neutron-sim output folder (with results.h5)")
    po.add_argument("-o", "--output", type=Path, help="folder for the figures (default: <run_dir>/figures)")
    po.add_argument("--decades", type=float, default=10.0, help="decades shown on the log flux axes (default 10)")

    for p in (pi, po):
        p.add_argument("--format", default="png", help="png (default), pdf, svg, ...")
        p.add_argument("--dpi", type=int, default=150)
        p.add_argument("--show", action="store_true", help="also open the figures in a window")
    args = ap.parse_args(argv)

    from . import figures
    from .figures import figure_input, figure_layer_flux, figure_spectra, load_inputs, load_results

    figures.USE_PYPLOT = args.show

    figs: list[tuple[object, Path]] = []
    try:
        if args.cmd == "input":
            inp = load_inputs(args.path, args.data_dir)
            if args.output:
                out = args.output
            elif args.path.is_dir():
                out = args.path / "figures" / f"input.{args.format}"
            else:
                out = args.path.with_name(f"{args.path.stem}_input.{args.format}")
            figs.append((figure_input(inp), out))
        else:
            if not (args.run_dir / "results.h5").exists():
                print(f"sim-vis: {args.run_dir}/results.h5 not found (run neutron-sim first)", file=sys.stderr)
                return 1
            out_dir = args.output or args.run_dir / "figures"
            try:
                figs.append((figure_input(load_inputs(args.run_dir)), out_dir / f"input.{args.format}"))
            except FileNotFoundError as e:  # runs from before inputs/ was written
                print(f"sim-vis: no input figure ({e})", file=sys.stderr)
            res = load_results(args.run_dir)
            figs.append((figure_spectra(res, args.decades), out_dir / f"spectra_after_layers.{args.format}"))
            figs.append((figure_layer_flux(res, args.decades), out_dir / f"layer_flux.{args.format}"))
    except (FileNotFoundError, ValueError) as e:
        print(f"sim-vis: {e}", file=sys.stderr)
        return 1

    for fig, path in figs:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
        print(f"wrote {path}")
    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
