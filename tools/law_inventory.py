#!/usr/bin/env python
"""List the secondary-neutron distribution laws used by the nuclides of a materials file.

Usage:
    python tools/law_inventory.py examples/materials.yaml --sources examples/data_sources.yaml [--csv laws.csv]

For every provider, expands each material as that provider would, then lists
(nuclide, MT, ACE law, frame) for every neutron-emitting reaction plus the
thermal-scattering tables used. Design §7.4 / §11 step 5.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xsgen.materials import load_materials  # noqa: E402
from xsgen.providers import load_data_sources  # noqa: E402
from xsgen.transfer.inventory import nuclide_inventory, summarize, thermal_inventory, to_rows  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("materials", type=Path)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--csv", type=Path, help="write one row per (nuclide, MT, distribution)")
    args = p.parse_args(argv)

    materials = load_materials(args.materials)
    composite = load_data_sources(args.sources).build()
    all_rows = []
    for provider in composite.providers:
        if not hasattr(provider, "nuclide_data"):
            print(f"[{provider.name}] provider type '{provider.type_name}' does not expose raw data; skipped")
            continue
        nuclides, tsls = set(), set()
        for m in materials.values():
            dens = m.atom_densities(provider)
            nuclides |= set(dens)
            tsls |= set(m.tsl_bindings(dens).values())
        entries = []
        for key in sorted(nuclides):
            entries += nuclide_inventory(provider.nuclide_data(key))
        rows = summarize(entries)

        print(f"\n=== provider '{provider.name}' [{provider.emin:g}, {provider.emax:g}) eV: "
              f"{len(nuclides)} nuclides, {len(entries)} neutron distributions")
        print(f"{'law':>4}  {'frame':5} {'count':>5}  description / MTs / nuclides")
        for r in rows:
            mts = ",".join(map(str, r["mts"]))
            nucs = ", ".join(r["nuclides"]) if len(r["nuclides"]) <= 8 else f"{len(r['nuclides'])} nuclides"
            print(f"{r['law']:>4}  {r['frame']:5} {r['count']:>5}  {r['description']}\n"
                  f"{'':18}MT {mts}\n{'':18}{nucs}")
        unknown = [e for e in entries if e.law < 0]
        fission = sorted({e.nuclide for e in entries if e.fission})
        if unknown:
            print(f"!! {len(unknown)} distributions with unknown law: {sorted({e.description for e in unknown})}")
        if fission:
            print(f"!! fission reactions present in: {fission} (error in v1)")
        for tsl in sorted(tsls, key=lambda t: t.value):
            for t in thermal_inventory(provider.thermal_table(tsl)):
                print(f"  TSL {tsl.value:10} {t['part']:9} {t['distribution']} (xs: {t['xs']}) binds {t['nuclides']}")
        all_rows += [{"provider": provider.name, **row} for row in to_rows(entries)]

    if args.csv and all_rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nwrote {len(all_rows)} rows to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
