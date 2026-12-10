# To do

Planned work not yet started. Each larger item gets its own file in this folder
(`features/<name>.md`: goal, motivation, design, acceptance criteria). Design
background: [../xs_material_database_design.md](../xs_material_database_design.md) (§11 order, §9 open questions).

## Features

- [ ] **Batch kernel evaluation over incident energies (optional GPU)** —
  [batch-incident-energies.md](batch-incident-energies.md). Speed up transfer
  matrices; CuPy only after batching, and only if measured faster.

## Remaining implementation steps (design §11)

- [ ] Step 8: high-energy provider (JENDL/HE ACE) and transfer matrices 20 MeV–1 GeV
- [ ] Step 9: regression tests and example files
- [ ] Step 10: quick-check attenuation benchmark (design §14)

## Open questions (design §9)

- [ ] Eu/Co impurities: no data above 20 MeV in some libraries; policy to decide
- [ ] Solver interface: confirm group order, negative transport-corrected diagonals and non-conserving production matrix
