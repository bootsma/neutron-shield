# To do

Planned work not yet started. Each larger item gets its own file in this folder
(`features/<name>.md`: goal, motivation, design, acceptance criteria). Design
background: [../xs_material_database_design.md](../xs_material_database_design.md) (§11 order, §9 open questions).

## Features

- [ ] **Batch kernel evaluation over incident energies (optional GPU)** —
  [batch-incident-energies.md](batch-incident-energies.md). Speed up transfer
  matrices; CuPy only after batching, and only if measured faster.

## Remaining implementation steps (design §11)

- [x] Step 8: high-energy provider (JENDL/HE-2007 via NJOY → OpenMC HDF5) and transfer matrices 20 MeV–1 GeV
- [x] Step 9: regression tests and example files
- [x] Step 10: quick-check attenuation benchmark (design §14, `tools/quick_check.py`)

## Open questions (design §9)

- [x] Eu/Co impurities: no data above 20 MeV in some libraries — `options.missing_nuclide_data` (error | drop)
- [ ] Optional: TENDL as a 20–200 MeV provider for B10/B11/Eu (JENDL/HE has no boron; B4C loses 80 % of its atoms above 20 MeV with `drop`)
- [ ] Solver interface: confirm group order, negative transport-corrected diagonals and non-conserving production matrix
