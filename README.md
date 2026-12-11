# neutron-shield

`xsgen`: multigroup neutron cross-section generator for 1D spherical shielding
calculations.

- **How it works (process, physics, assumptions, output format): [xsgen/README.md](xsgen/README.md)**
- Design decisions and history: [xs_material_database_design.md](xs_material_database_design.md)
- Planned work: [features/todo.md](features/todo.md)

## Environment

```bash
conda create -n xsgen -c conda-forge python=3.12 openmc h5py numpy pydantic ruamel.yaml pytest
conda activate xsgen
```

## Nuclear data

```bash
scripts/download_nuclear_data.sh            # installs into $NUCLEAR_DATA_DIR, default ../nuclear_data (next to this repo)
```

The library is needed only to **generate** data; the output files are self-contained.
By default the library lives in a `nuclear_data` folder next to the repository
(`<parent>/nuclear_data`, outside git). `examples/data_sources.yaml` points at
`${NUCLEAR_DATA_DIR:-../../nuclear_data}` (relative to the yaml), so to keep the library elsewhere
(another disk, a network share) set one variable:

```bash
export NUCLEAR_DATA_DIR=/mnt/share/nuclear_data
```

Paths in `data_sources.yaml` accept `${VAR}`, `${VAR:-default}`, `~`, and paths relative to the
yaml file. The tests use the same variable.

Downloads ENDF/B-VIII.0 in OpenMC HDF5 format (~3.4 GB download, 13 GB installed, from <https://openmc.org/data/>),
checks its size and SHA-256, and extracts it. Re-running resumes an interrupted
download and skips libraries that are already installed.

## Tests

```bash
python -m pytest
```

Tests needing nuclear data skip when it is not installed (ENDF/B-VIII.0, and the
JENDL/HE-2007 HDF5 built by `scripts/process_jendl_he.py` for the tests above 20 MeV).
`tests/test_regression.py` compares the example materials with golden values in
`tests/data/regression.json` (about a minute); after a deliberate change to physics,
numerics or data, regenerate them with `python tools/update_regression.py` and say why
in the commit. The OpenMC Monte Carlo
comparisons (design §7.5) take a few minutes and are opt-in:

```bash
python -m pytest -m openmc
python tools/mgxs_compare.py --cases water fe --particles 50000 --csv cmp/   # detailed report
```

## Status

- [x] Step 1–2: materials (loading, validation, conversions, impurities), TSL and reaction enums
- [x] Step 3: providers (OpenMC HDF5, composite with coverage checks, data_sources.yaml)
- [x] Step 4: exact group collapse, HDF5 writer, CLI
- [x] Step 5: law inventory (`python tools/law_inventory.py examples/materials.yaml --sources examples/data_sources.yaml`)
- [x] Step 6: transfer engine — P0 scatter/production matrices, transport correction, free-gas and S(α,β) kernels (`--no-matrices` for cross sections only)
- [x] Step 7: OpenMC Monte Carlo reference comparisons for H1, water, O16, C12, Fe, concrete (all pass)
- [x] Step 8: JENDL/HE-2007 above 20 MeV to 1 GeV (`scripts/process_jendl_he.py`, `examples/data_sources_1gev.yaml`, `options.missing_nuclide_data`)
- [x] Step 9: regression tests (golden values, `tools/update_regression.py`), tests above 20 MeV and for `missing_nuclide_data`, example group structure `examples/group_edges_1gev.txt`
- [x] Step 10: quick-check attenuation benchmark (`tools/quick_check.py`, design §14)

Transfer matrices are computed in parallel over nuclides (`-j`, default all CPUs). With
many processes, set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to avoid BLAS oversubscription.

## Usage

```bash
python -m xsgen examples/materials.yaml --sources examples/data_sources.yaml --groups 100 --out xs_out/
```

Writes `xs_out/<material>.h5` and `xs_out/REPORT.md`, a record of the run: inputs and every
library file read (with SHA-256), settings, assumptions, per-material checks and key values.

Quick check (design §14) on an output folder — concrete attenuation length vs NCRP 144
(117 g/cm²) at 200 MeV and 1 GeV, and a 2 MeV water/polyethylene sanity check; needs
only the HDF5 files (generate them with transfer matrices, to 1 GeV for Check 1):

```bash
python -m xsgen examples/materials.yaml --sources examples/data_sources_1gev.yaml --group-edges examples/group_edges_1gev.txt --materials concrete_ordinary water polyethylene --out xs_1gev/
python tools/quick_check.py xs_1gev/ --md xs_1gev/QUICK_CHECK.md --csv xs_1gev/quick_check.csv
```

Method and options: `xsgen/README.md` §14.
