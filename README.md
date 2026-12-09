# neutron-shield

`xsgen`: multigroup neutron cross-section generator for 1D spherical shielding
calculations. Design: [xs_material_database_design.md](xs_material_database_design.md).

## Environment

```bash
conda create -n xsgen -c conda-forge python=3.12 openmc h5py numpy pydantic ruamel.yaml pytest
conda activate xsgen
```

## Tests

```bash
python -m pytest
```

Tests marked `openmc` (route-B reference comparisons) need the `openmc`
executable and nuclear data, and are skipped otherwise.

## Status

- [x] Step 1–2: materials (loading, validation, conversions, impurities), TSL and reaction enums
- [ ] Step 3+: providers, group collapse, transfer engine — see design §11
