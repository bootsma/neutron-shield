# neutron-shield

`xsgen`: multigroup neutron cross-section generator for 1D spherical shielding
calculations. Design: [xs_material_database_design.md](xs_material_database_design.md).

## Environment

```bash
conda create -n xsgen -c conda-forge python=3.12 openmc h5py numpy pydantic ruamel.yaml pytest
conda activate xsgen
```

## Nuclear data

```bash
scripts/download_nuclear_data.sh            # installs into ~/nuclear_data (or $NUCLEAR_DATA_DIR, or a given dir)
export OPENMC_CROSS_SECTIONS=~/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml
```

Downloads ENDF/B-VIII.0 in OpenMC HDF5 format (~3.4 GB download, 13 GB installed, from <https://openmc.org/data/>),
checks its size and SHA-256, and extracts it. Re-running resumes an interrupted
download and skips libraries that are already installed.

## Tests

```bash
python -m pytest
```

Tests marked `openmc` (route-B reference comparisons) need the `openmc`
executable and nuclear data, and are skipped otherwise.

## Status

- [x] Step 1–2: materials (loading, validation, conversions, impurities), TSL and reaction enums
- [x] Step 3: providers (OpenMC HDF5, composite with coverage checks, data_sources.yaml)
- [x] Step 4: exact group collapse, HDF5 writer, CLI
- [x] Step 5: law inventory (`python tools/law_inventory.py examples/materials.yaml --sources examples/data_sources.yaml`)
- [x] Step 6: transfer engine — P0 scatter/production matrices, transport correction, free-gas and S(α,β) kernels (`--no-matrices` for cross sections only)
- [ ] Step 7+: OpenMC MGXS reference tests, JENDL/HE above 20 MeV — see design §11

## Usage

```bash
python -m xsgen examples/materials.yaml --sources examples/data_sources.yaml --groups 100 --out xs_out/
```
