# To do

Planned work not yet started. Each larger item gets its own file in this folder
(`features/<name>.md`: goal, motivation, design, acceptance criteria). Design
background: [../xs_material_database_design.md](../xs_material_database_design.md) (§11 order, §9 open questions).

## Features

- [ ] **Batch kernel evaluation over incident energies (optional GPU)** —
  [batch-incident-energies.md](batch-incident-energies.md). Speed up transfer
  matrices; CuPy only after batching, and only if measured faster.
- [ ] **neutron-sim: 1D spherical multigroup S_N shielding solver** —
  [neutron-sim.md](neutron-sim.md). Consumer of the xsgen files; point source,
  layered shields, restart source after each layer, per-layer flux.
  Steps 1–5 done (input, transport, multigroup + balance, outputs + restart, verification + README).
- [ ] **P_N scattering matrices (xsgen) + anisotropic scattering in neutron-sim** — the OpenMC
  continuous-energy comparison (neutron-sim.md, step 5) shows diagonal transport correction is off
  by −5 % to +46 % in N+ through 30 cm water; P0 without TC by −47 % to −67 %.

## Remaining implementation steps (design §11)

- [x] Step 8: high-energy provider (JENDL/HE-2007 via NJOY → OpenMC HDF5) and transfer matrices 20 MeV–1 GeV
- [x] Step 9: regression tests and example files
- [x] Step 10: quick-check attenuation benchmark (design §14, `tools/quick_check.py`)

## Found by the quick check (design §14, 2026-12-11)

- [x] **Transport correction fails above ~100 MeV** (fixed: capped at the in-group production above 20 MeV, design §7.2; concrete λ 111 g/cm²) — with several neutrons per collision
  σ_tr = σ_t − μ̄·νΣ_s → 0 or < 0 (concrete groups 110–111); v1 λ in concrete is 210 g/cm²
  at 100 MeV, 358 at 200 MeV, undefined at 1 GeV vs NCRP 117 (straight-ahead with the same
  data: 111). Needs P1+ matrices (§13) or a different correction at high energy.
- [x] **Water/polyethylene to 1 GeV stopped on "upscatter above the thermal cutoff"** (H1 MT5
  from the converted JENDL/HE LAW 7 reaches E' > E at its 279 MeV threshold) — outgoing
  probability above E is now moved to the incident group, with a warning.
- [x] **JENDL/HE Si28 MT3 wrong between 20 and 22 MeV** — `sigma_nonelastic` is now σ_t − σ_elastic.

## Open questions (design §9)

- [x] Eu/Co impurities: no data above 20 MeV in some libraries — `options.missing_nuclide_data` (error | drop)
- [ ] Optional: TENDL as a 20–200 MeV provider for B10/B11/Eu (JENDL/HE has no boron; B4C loses 80 % of its atoms above 20 MeV with `drop`)
- [x] Solver interface: confirm group order, negative transport-corrected diagonals and non-conserving production matrix — neutron-sim uses ascending groups and `M[from, to]`, accepts negative TC diagonals (reports the negative partial currents they cause) and the non-conserving ν-scatter matrix (balance includes net (n,xn) production)
