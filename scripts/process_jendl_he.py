#!/usr/bin/env python
"""Process JENDL/HE-2007 ENDF-6 files to OpenMC HDF5 with NJOY (design §11 step 8).

JENDL/HE-2007 (20 MeV - 3 GeV, 105 nuclides) is published only as ENDF-6, so each file
is run through NJOY 2016 (reconr, broadr, acer) by openmc.data.IncidentNeutron.from_njoy
at a single temperature (293.6 K), written as <Nuclide>.h5, and listed in a
cross_sections.xml next to them. Re-running adds/replaces nuclides and rewrites the xml
from every .h5 present, so the output can be built up incrementally.

Get the data first (the JAEA server blocks scripted downloads; use a browser):
  https://wwwndc.jaea.go.jp/ftpnd/ftp/JENDL/jendl-he2007n.tar.gz
and extract it into $NUCLEAR_DATA_DIR (gives JENDL-HE-2007/*.jhe).

Usage (env with openmc and njoy2016, e.g. conda env xsgen):
  python -I scripts/process_jendl_he.py                     # nuclides used by examples/
  python -I scripts/process_jendl_he.py Fe56 O16 H1         # explicit list
  python -I scripts/process_jendl_he.py --all               # all 105 files (hours)

Defaults: --endf-dir $NUCLEAR_DATA_DIR/JENDL-HE-2007, --output-dir
$NUCLEAR_DATA_DIR/jendl-he2007-hdf5, NUCLEAR_DATA_DIR defaults to ../nuclear_data
next to the repository.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEMPERATURE = 293.6  # K

# Nuclides of examples/materials.yaml (natural elements expanded) that JENDL/HE-2007 has.
# B10, B11, H2, O17, O18, Eu151, Eu153 are not in JENDL/HE-2007.
EXAMPLE_NUCLIDES = [
    "H1", "C12", "C13", "O16", "Na23", "Al27", "Si28", "Si29", "Si30",
    "Ca40", "Ca42", "Ca43", "Ca44", "Ca46", "Ca48", "Fe54", "Fe56", "Fe57", "Fe58", "Co59",
]


def jhe_name(nuclide: str) -> str:
    """'Fe56' -> 'fe056n.jhe', 'Am242_m1' -> 'am242mn.jhe'."""
    m = re.fullmatch(r"([A-Z][a-z]?)(\d+)(_m1)?", nuclide)
    if not m:
        raise SystemExit(f"bad nuclide name '{nuclide}' (expected e.g. Fe56)")
    return f"{m[1].lower()}{int(m[2]):03d}{'m' if m[3] else ''}n.jhe"


# Particle-production MTs (n,Xn), (n,Xp), (n,Xpi+/0/-). Most JENDL/HE files give the
# neutron emission in MT5/MF6 and these only for other particles; the H1 file instead gives
# the MT5 neutrons in MT201/MF6 (LAW 7), which NJOY 2016 ACER cannot process
# ("error in advance"). For such files these MTs are stripped before NJOY and MT201's
# neutron distribution is attached to MT5 with yield sigma_201 / sigma_5 (see _attach_mt201).
PRODUCTION_MTS = {201, 203, 207, 208, 209, 210}


def _clean_endf(src: Path, dst: Path, strip_mts: set[int]) -> None:
    """Copy an ENDF-6 file replacing non-ASCII bytes (Co59 has one in its MF1 text) and
    dropping the sections (and MF1 directory entries) of ``strip_mts``."""
    lines = src.read_bytes().decode("ascii", errors="replace").replace("\ufffd", " ").splitlines()
    out = []
    stripping = False
    for line in lines:
        mf, mt = int(line[70:72].strip() or 0), int(line[72:75].strip() or 0)
        if mt in strip_mts:
            stripping = True
            continue
        if stripping and mt == 0 and mf != 0:  # the stripped section's SEND record
            stripping = False
            continue
        stripping = False
        out.append(line)
    if strip_mts:
        _fix_directory(out, strip_mts)
    dst.write_text("\n".join(out) + "\n")


def _fix_directory(lines: list[str], strip_mts: set[int]) -> None:
    """Remove ``strip_mts`` from the MF1/MT451 directory (its last NXC lines) and update NXC."""
    idx = [i for i, ln in enumerate(lines) if ln[70:75] == " 1451"]
    nxc = int(lines[idx[3]][55:66])  # 4th record: TEMP, 0, LDRV, 0, NWD, NXC
    directory = idx[-nxc:]
    drop = [i for i in directory if int(lines[i][33:44]) in strip_mts]
    head = lines[idx[3]]
    lines[idx[3]] = head[:55] + f"{nxc - len(drop):11d}" + head[66:]
    for i in reversed(drop):
        del lines[i]


def _needs_mt201(endf: Path) -> bool:
    """True when MT201 has neutron MF6 data but MT5 has no MF6 (the H1 layout)."""
    mf6 = set()
    for line in endf.read_bytes().decode("ascii", errors="replace").splitlines():
        if line[70:72] == " 6":
            mf6.add(int(line[72:75].strip() or 0))
    return 201 in mf6 and 5 not in mf6


def _law7_to_law61(dist):
    """Convert ENDF LAW 7 (lab angle, then E' per angle; OpenMC LaboratoryAngleEnergy, which
    OpenMC cannot write to HDF5) to the equivalent lab-frame law 61 (E', then angle per E').

    Per incident energy, with angle nodes mu_j, p(mu_j) and f_j(E') on the union E' grid:
    P(E') = trapezoid over mu of p(mu_j) f_j(E') and p(mu_j | E') = p(mu_j) f_j(E') / P(E').
    The joint density is lin-lin in mu and E' between nodes, as in the ENDF file; unit-base
    incident interpolation (22) becomes lin-lin (2), as OpenMC samples law 61.
    """
    import numpy as np
    import openmc.data
    from openmc.stats import Tabular

    def tab(x, pdf):
        t = Tabular(x, pdf, "linear-linear")
        t.c = t.cdf()  # OpenMC's law-61 HDF5 writer needs the CDF
        return t

    energy_out, mu_out = [], []
    for mu_dist, eouts in zip(dist.mu, dist.energy_out):
        mu = np.asarray(mu_dist.x, dtype=float)
        pmu = np.asarray(mu_dist.p, dtype=float)
        grid = np.unique(np.concatenate([np.asarray(f.x, dtype=float) for f in eouts]))
        joint = np.array([pj * np.interp(grid, f.x, f.p, left=0.0, right=0.0) for pj, f in zip(pmu, eouts)])
        marginal = np.trapezoid(joint, mu, axis=0)
        norm = np.trapezoid(marginal, grid)
        energy_out.append(tab(grid, marginal / norm))
        angles = []
        for i in range(grid.size):
            cond = joint[:, i]
            area = np.trapezoid(cond, mu)
            angles.append(tab(mu, cond / area) if area > 0 else tab(np.array([-1.0, 1.0]), np.array([0.5, 0.5])))
        mu_out.append(angles)
    return openmc.data.CorrelatedAngleEnergy([len(dist.energy)], [2], np.asarray(dist.energy), energy_out, mu_out)


def _attach_mt201(data, endf: Path) -> None:
    """Rebuild MT5 (ACER drops it when it has no MF6) from MF3 on the NJOY energy grid, and give
    it the neutron product of MT201: same distribution, yield sigma_201 / sigma_5.

    Used only above ~270 MeV (pion threshold) where 0 K and 293.6 K cross sections are equal.
    """
    import numpy as np
    import openmc.data

    ev = openmc.data.endf.Evaluation(str(endf))
    mt5 = openmc.data.Reaction.from_endf(ev, 5)
    mt201 = openmc.data.Reaction.from_endf(ev, 201)
    (neutron,) = [p for p in mt201.products if p.particle == "neutron"]
    neutron.distribution = [_law7_to_law61(dd) if isinstance(dd, openmc.data.LaboratoryAngleEnergy) else dd
                            for dd in neutron.distribution]
    t = f"{round(TEMPERATURE)}K"
    grid = data.energy[t]
    s5 = np.asarray(mt5.xs["0K"](grid), dtype=float)
    i = max(int(np.argmax(s5 > 0)) - 1, 0)  # threshold index: last zero before the threshold
    xs = openmc.data.Tabulated1D(grid[i:], s5[i:])
    xs._threshold_idx = i
    s201 = np.asarray(mt201.xs["0K"](grid[i:]), dtype=float) * np.asarray(neutron.yield_(grid[i:]), dtype=float)
    neutron.yield_ = openmc.data.Tabulated1D(grid[i:], np.divide(s201, s5[i:], out=np.zeros_like(s201),
                                                                 where=s5[i:] > 0))
    rx = openmc.data.Reaction(5)
    rx.q_value = mt5.q_value
    rx.center_of_mass = False  # LAW 7 is in the lab frame
    rx.xs[t] = xs
    rx.products = [neutron]
    data.reactions[5] = rx
    data.reactions = dict(sorted(data.reactions.items()))


def process(endf: Path, out_dir: Path) -> str:
    import openmc.data

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        mt201 = _needs_mt201(endf)
        clean = tmp / endf.name
        _clean_endf(endf, clean, PRODUCTION_MTS if mt201 else set())
        cwd = os.getcwd()
        os.chdir(tmp)  # NJOY writes tape files to the working directory
        try:
            data = openmc.data.IncidentNeutron.from_njoy(
                str(clean), temperatures=[TEMPERATURE],
                heatr=False, gaspr=False, purr=False,  # not used by xsgen; saves NJOY time
            )
            if mt201:
                full = tmp / f"full_{endf.name}"
                _clean_endf(endf, full, set())
                _attach_mt201(data, full)
        finally:
            os.chdir(cwd)
    path = out_dir / f"{data.name}.h5"
    partial = path.with_suffix(".h5.partial")
    data.export_to_hdf5(partial, "w")
    openmc.data.IncidentNeutron.from_hdf5(partial)  # fails on anything OpenMC cannot read back
    partial.replace(path)
    e = data.energy[f"{round(TEMPERATURE)}K"]
    return f"{data.name}: {e[0]:.3g}-{e[-1]:.3g} eV, {len(data.reactions)} reactions -> {path.name}"


def write_library(out_dir: Path) -> Path:
    import openmc.data

    lib = openmc.data.DataLibrary()
    for h5 in sorted(out_dir.glob("*.h5")):
        lib.register_file(h5)
    xml = out_dir / "cross_sections.xml"
    lib.export_to_xml(xml)
    return xml


def main() -> int:
    data_dir = Path(os.environ.get("NUCLEAR_DATA_DIR", REPO.parent / "nuclear_data"))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("nuclides", nargs="*", help="e.g. Fe56 O16 (default: those used by examples/)")
    ap.add_argument("--all", action="store_true", help="process every .jhe file")
    ap.add_argument("--endf-dir", type=Path, default=data_dir / "JENDL-HE-2007")
    ap.add_argument("--output-dir", type=Path, default=data_dir / "jendl-he2007-hdf5")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true", help="reprocess nuclides already present")
    args = ap.parse_args()

    if args.all:
        files = sorted(args.endf_dir.glob("*.jhe"))
    else:
        files = [args.endf_dir / jhe_name(n) for n in (args.nuclides or EXAMPLE_NUCLIDES)]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        print(f"not in {args.endf_dir}: {missing}", file=sys.stderr)
        return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)

    todo = files
    if not args.force:
        done = {jhe_name(p.stem) for p in args.output_dir.glob("*.h5")}
        todo = [f for f in files if f.name not in done]
    print(f"{len(files) - len(todo)} already processed, {len(todo)} to run", flush=True)

    failed = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        futures = {pool.submit(process, f, args.output_dir): f for f in todo}
        for fut in as_completed(futures):
            try:
                print(fut.result(), flush=True)
            except Exception as e:  # keep going; report at the end
                failed.append(futures[fut].name)
                print(f"FAILED {futures[fut].name}: {e}", file=sys.stderr, flush=True)

    xml = write_library(args.output_dir)
    print(f"wrote {xml}")
    if failed:
        print(f"failed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
