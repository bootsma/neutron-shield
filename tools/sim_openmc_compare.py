#!/usr/bin/env python
"""Compare neutron-sim with OpenMC (multi-group or continuous energy) for sphere cases.

Examples:
  python tools/sim_openmc_compare.py --mode mg                       # all cases, xs_out
  python tools/sim_openmc_compare.py --mode ce --cases water_14 --particles 1000000
See neutron_sim/verify_openmc.py for the cases and the pass criterion.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neutron_sim.verify_openmc import CASES, compare, run_neutron_sim, run_openmc, summary  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["mg", "ce"], default="mg")
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    p.add_argument("-d", "--data-dir", type=Path, default=ROOT / "xs_out")
    p.add_argument("--sources", type=Path, default=ROOT / "examples" / "data_sources.yaml")
    p.add_argument("--materials", type=Path, default=ROOT / "examples" / "materials.yaml")
    p.add_argument("--particles", type=int, default=50_000, help="per batch")
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--threads", type=int)
    p.add_argument("--angular-order", type=int, default=16)
    p.add_argument("--tc", action=argparse.BooleanOptionalAction, default=None,
                   help="neutron-sim transport correction (default: off for mg, on for ce)")
    args = p.parse_args(argv)

    failed = []
    for name in args.cases:
        case = CASES[name]
        t0 = time.time()
        tc = args.mode == "ce" if args.tc is None else args.tc
        sim = run_neutron_sim(case, args.data_dir, args.angular_order, transport_correction=tc)
        t1 = time.time()
        mc = run_openmc(case, args.data_dir, args.mode, args.particles, args.batches, args.threads,
                        sources=args.sources, materials_yaml=args.materials)
        rows = compare(sim, mc)
        bad = [r for r in rows if r.ok is False]
        print(f"\n== {name} ({args.mode}, neutron-sim TC {'on' if tc else 'off'}); neutron-sim {t1 - t0:.0f} s, OpenMC {time.time() - t1:.0f} s, "
              f"{len(bad)} failed checks")
        print(summary(rows))
        if bad and args.mode == "mg":
            failed.append(name)
    if failed:
        print(f"\nFAILED (mg criterion): {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
