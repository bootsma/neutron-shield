"""Compare route A (xsgen) with OpenMC Monte Carlo group constants (design §7.5).

    python tools/mgxs_compare.py --sources examples/data_sources.yaml --cases water fe \
        [--particles 20000 --batches 20 --groups 100 --csv out_dir]

Prints a per-quantity summary and the worst groups; with --csv writes per-group tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xsgen.generate import prepare_edges  # noqa: E402
from xsgen.groups import log_uniform_edges  # noqa: E402
from xsgen.materials import load_materials  # noqa: E402
from xsgen.providers import load_data_sources  # noqa: E402
from xsgen.verification import compare, matrix_report, reference_cases, route_a, run_reference  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", type=Path, default=ROOT / "examples" / "data_sources.yaml")
    p.add_argument("--materials", type=Path, default=ROOT / "examples" / "materials.yaml")
    p.add_argument("--cases", nargs="+", help="default: all")
    p.add_argument("--groups", type=int, default=100)
    p.add_argument("--particles", type=int, default=20000)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--threads", type=int)
    p.add_argument("--fine-per-group", type=int, default=20, help="fine flux bins per group for the weighting")
    p.add_argument("--csv", type=Path, help="directory for per-group CSV tables")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR)

    composite = load_data_sources(args.sources).build()
    provider = composite.providers[0]
    cases = reference_cases(load_materials(args.materials))
    names = args.cases or list(cases)
    edges = prepare_edges(log_uniform_edges(provider.emin, provider.emax, args.groups), composite)
    cache: dict = {}
    failed = []
    for name in names:
        t0 = time.time()
        mc = run_reference(cases[name], provider, edges, args.particles, args.batches,
                           fine_per_group=args.fine_per_group, threads=args.threads)
        t1 = time.time()
        a = route_a(cases[name], composite, mc, cache)
        t2 = time.time()
        print(f"\n=== {name}: MC {mc.particles} histories {t1 - t0:.0f} s, route A {t2 - t1:.0f} s")
        for c in compare(a, mc):
            g, d = c.worst()
            status = "PASS" if c.ok else f"FAIL in {int((~c.passed).sum())} groups"
            print(f"  {c.quantity:22s} compared {int(c.compared.sum()):3d} groups, worst {d:+.4f} "
                  f"(g{g}, {edges[g]:.3g} eV, MC err {c.mc_rel_err[g]:.3f})  {status}")
            for gg in np.where(~c.passed)[0][:8]:
                print(f"      g{gg:3d} [{edges[gg]:.4g}, {edges[gg + 1]:.4g}] A={c.route_a[gg]:.5g} "
                      f"MC={c.mc[gg]:.5g} ±{c.mc_rel_err[gg] * 100:.2f}%  diff {c.rel_diff[gg] * 100:+.2f}%")
            if not c.ok:
                failed.append(f"{name}:{c.quantity}")
            if args.csv:
                args.csv.mkdir(parents=True, exist_ok=True)
                with open(args.csv / f"{name}_{c.quantity.split()[0]}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["group", "e_lo", "e_hi", "route_a", "mc", "mc_rel_err", "rel_diff", "compared", "passed"])
                    for i in range(len(c.mc)):
                        w.writerow([i, edges[i], edges[i + 1], c.route_a[i], c.mc[i], c.mc_rel_err[i],
                                    c.rel_diff[i], int(c.compared[i]), int(c.passed[i])])
        print("  matrix elements:", json.dumps(matrix_report(a, mc)))
    print("\nFAILED: " + ", ".join(failed) if failed else "\nall comparisons pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
