# neutron-sim — overview and implementation plan (APPROVED by the user, 2026-12-14)

## Hand-over for a new session or agent (read first)

- Repo: `/home/ronin/neutron-project/neutron-shield`, branch `phase1-materials`; conda env
  `~/miniforge3/envs/xsgen` (pydantic 2.14, scipy 1.18 present; **pint and numba not installed**).
- Data: `xs_out/` (default) and `xs_1gev/` (`water`, `polyethylene`, `concrete_ordinary`, 113 edges).
  Format: `xsgen/README.md` §8 and §11; quick check: §14 and `tools/quick_check.py`.
- Step 0: copy this file to `features/neutron-sim.md` and add a todo entry in `features/todo.md`.
- Follow "Implementation order" below. Keep tool output small; run only `tests/neutron_sim`
  (not the whole suite; OpenMC tests are marked `openmc`).
- Commit locally only, with
  `git -c user.name="Gregory Bootsma" -c user.email="gregory.bootsma@uhn.ca" commit ...`,
  message ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never push.
- The recommendations under "Decisions to confirm" were accepted as written.

## Context

xsgen (steps 1–10 done) writes per-material HDF5 multigroup data (`xs_out/<name>.h5`:
ascending groups, `group_edges` eV, `sigma_t`, `sigma_tr`, `nu_scatter_matrix(_tc)` [from, to]
in 1/cm, P0 + transport correction, negative corrected diagonals allowed, multiplicity > 1
above 20 MeV). Design §9 item 4 / todo "Solver interface" is still open. `neutron-sim` is the
consumer: a 1D spherical multigroup transport code for layered shields. It must load a small
YAML, validate everything up front, and write (1) what leaves each layer in the same format as
the source (so a run can restart after any layer) and (2) per-layer group-averaged flux for later
activation work. Same repo/project (`xsgen` in pyproject), new package `neutron_sim`.

## Overview of the method (recommended)

- **Geometry:** isotropic point source at the centre; optional void cavity of radius
  `source.radius` (default 0); then the ordered layers outward; vacuum outside.
- **Transport:** discrete ordinates S_N in 1D sphere, Gauss–Legendre S16 default (`angular_order`),
  diamond difference in space and weighted-diamond angular redistribution (Morel–Montry
  starting-direction / α coefficients), negative-flux set-to-zero fixup (counted, reported).
- **Point source:** analytic first-collision split. Uncollided flux
  φᵤ,g(r) = S_g e^{−τ_g(r)}/(4πr²) (τ with Σ_tr, consistent with the TC model), cell-averaged
  first-collision source integrated exactly (∫ e^{−τ}dr per cell). S_N solves only the collided
  flux → no point singularity. Cavity: exact condition ψ(r₀, μ) = ψ(r₀, −μ) (a void chord returns
  with the mirrored direction); r₀ = 0 is the usual sphere centre.
- **Data:** `sigma_tr` + `nu_scatter_matrix_tc` (default, matches xsgen validation and the quick
  check); `transport_correction: false` switches to `sigma_t` + `nu_scatter_matrix` (bracket).
  Negative TC diagonals kept as is (they only lower the in-group source); multiplicity > 1
  handled naturally (fixed-source, no eigenvalue). Error at load if any Σ_tr ≤ 0.
- **Iteration:** groups high→low energy. Each downscatter-only group: within-group solve with
  GMRES (scipy `LinearOperator`, operator = one sweep) — robust for c → 1 in thermal water,
  where plain source iteration would need thousands of sweeps. Upscatter block (determined from
  the matrix itself: lowest group with any nonzero upper-triangle entry, not the
  `thermal_cutoff_eV` attribute) solved as one coupled GMRES system. Tolerance 1e-8 relative
  residual; report iterations per group.
- **Sweep kernel:** numba `@njit` (new dependency, conda-forge). Fallback if refused: pure
  numpy vectorised over groups (≈10× slower, still minutes).
- **Mesh:** per layer, cells = max(10, ⌈thickness · max_g Σ_tr,g / τ_max⌉), τ_max = 1 default
  (`max_cell_optical_thickness`), optional per-layer `cells` override. (Thermal water Σ_tr ≈ 35/cm
  → ~3500 cells per metre; cheap in 1D.)

## Decisions to confirm (recommendation first)

1. **Source geometry:** isotropic point source at the centre, optional void radius. (Alternatives
   — central volume source, incident beam on the inner surface — later if needed; a beam is just
   the restart case below.)
2. **"Fluence at an interface" and restart:** the written source spectrum is the **outward
   crossing** per group through the sphere at r_k, N⁺_g = 4πr_k²·J⁺_g (collided + uncollided),
   in the source's own units (per source neutron if the source sums to 1; n/s if given in n/s).
   Restart = point source with `radius: r_k` and the remaining layers, i.e. those neutrons are
   treated as moving radially outward at r_k. Approximation, stated in the report: ignores the
   angular spread (radial = most penetrating → conservative) and backscatter from outer layers
   into inner ones. The scalar fluence φ_g(r_k) [cm⁻² per source unit] is written alongside, not
   used for restart.
3. **Units:** pydantic-pint exists and is active (v0.7.0, Oct 2026; 7 releases, 4 in 2026) but is
   0.x and its natural form is one field `"30 cm"`. Your schema keeps `thickness` and `units` in
   separate fields, so I recommend **plain `pint`** (one shared `UnitRegistry`) with a pydantic
   `model_validator` (~30 lines): converts to cm / eV, errors on unknown or wrong-dimension
   units. Switch to pydantic-pint (pinned `<0.8`) if you prefer `"30 cm"` strings.
4. **Source spectrum input and rebinning:** exactly one of `energy_edges` (N+1, bins) or
   `energies` (N, discrete lines); `spectrum` (N) = intensity **per bin/line** (not per eV).
   Bins → groups by overlap fraction **in lethargy** (flat per unit lethargy inside a source bin;
   option `within_bin: energy`); lines → the group containing E. Any intensity outside the group
   range → error (no silent clipping). Restart files use the group edges, so they map exactly.
5. **Outputs** (`-o`, default `./sim_out/<yaml stem>/`):
   - `source_after_<k>_<layer>.yaml` — Source block (group edges in eV, N⁺_g, `radius` r_k) for each layer;
   - `results.h5` — group edges, layer radii, mesh, per-cell φ_g, layer-average φ_g [L×G],
     interface φ_g, N⁺_g, N⁻_g; attrs: input YAML, sha256 of each material file, settings, iterations;
   - `layer_flux.csv`, `interfaces.csv` (long format: layer, group, E_low, E_high, value);
   - `REPORT.md` — inputs, material files + their xsgen provenance, mesh, S_N, convergence per
     group, fixup counts, negative-TC-diagonal groups, **particle balance** (source + net
     (n,xn) production = absorption + leakage, relative error), per-layer table (transmission,
     total φ at interface, total average φ), restart approximation note.
   - Flux units: cm⁻² per source unit (fluence for a count source, flux density for n/s).
6. **Default S_N / τ_max / tolerance:** S16, 1.0, 1e-8 — checked by the convergence study below.

## simulation.yaml (pydantic: PascalCase models, snake_case fields, `extra="forbid"`)

```yaml
source:                     # or: source: source_after_1_concrete.yaml (restart file)
  energy_units: MeV
  energy_edges: [1, 2, 5, 14.1]      # or energies: [...]
  spectrum: [0.2, 0.3, 0.5]
  radius: 0                          # optional, with radius_units (default cm)
  radius_units: cm
geometry:
  - {name: water, thickness: 30, units: cm}
  - {name: concrete_ordinary, thickness: 1, units: m}
settings:                   # all optional
  angular_order: 16
  transport_correction: true
  max_cell_optical_thickness: 1.0
  tolerance: 1.0e-8
```
Models: `Simulation`, `Source`, `Layer`, `Settings`.

## Load-time validation (before any computation, all errors collected and listed together)

YAML schema/types; units convertible (length, energy); edges strictly increasing, lengths
match, spectrum ≥ 0 and sum > 0; each `<datadir>/<name>.h5` exists with required datasets and
`group_order == "ascending"`; identical `group_edges` across materials (rtol 1e-10); matrices
G×G, Σ_tr > 0; spectrum entirely inside [E_min, E_max] of the groups; thicknesses > 0.

## Files

- `neutron_sim/` — `__init__.py`, `__main__.py` (argparse CLI: `simulation.yaml`, `-d/--data-dir`
  default `xs_out`, `-o/--output`), `models.py`, `units.py`, `xsdata.py` (load + cross-checks),
  `rebin.py`, `quadrature.py` (GL + angular-difference coefficients), `mesh.py`, `sweep.py`
  (numba), `solver.py` (first collision, GMRES), `outputs.py` (YAML/HDF5/CSV/REPORT), `README.md`.
- `pyproject.toml`: packages `["xsgen*", "neutron_sim*"]`; deps `+ pint, scipy, numba`;
  `[project.scripts] neutron-sim = "neutron_sim.__main__:main"`.
- `examples/simulation.yaml`; `tests/neutron_sim/`.
- `features/neutron-sim.md` (this plan, per the todo convention) + todo entry; close the
  "Solver interface" open question in `features/todo.md` / design §9 once verified.
- Reuse: `tools/quick_check.py` `load_xs`, `asymptotic_kappa` for the comparison test.

## Implementation order

1. Models, units, rebinning, xs loading + validation, CLI skeleton (errors only) + tests.
2. Quadrature, mesh, numba sweep, first-collision source, within-group GMRES (1 group).
3. Multigroup + upscatter block; balance tally.
4. Outputs (restart YAML, HDF5, CSV, REPORT.md); `source: <file>` restart path.
5. Verification tests (below), README, example, features/todo updates.
6. Commit locally after your review (no push).

## Verification

- **Pure absorber** (synthetic 1-group HDF5, Σ_s = 0): φ(r) = S e^{−Σr}/(4πr²) at every
  interface to 1e-10; collided flux exactly 0.
- **One group, scattering, large sphere** (c = 0.5, 0.9, 0.99): absorption = S·(1 − leakage)
  to 1e-6; deep decay κ of r²φ matches (c/κ)·artanh(κ) = 1 within 0.5 %.
- **Cavity:** a void radius only shifts by 1/r² (absorber case) and the cavity condition
  conserves particles.
- **Mesh / S_N convergence:** water 30 cm + concrete 1 m: halving τ_max and S16→S32 change
  interface totals < 1 %.
- **Quick check:** thick concrete (3 m) and water/polyethylene spheres; local attenuation
  length from d ln(r²φ)/dr deep inside vs `asymptotic_kappa` on the same files (within a few %;
  marked slow).
- **Exact one-group Green's function:** point source, infinite medium, isotropic scattering
  with c = 0.3/0.9/0.99. Compute the exact r²φ(r) by numerically inverting its known Fourier
  transform, φ̂(k) = L(k)/(1 − c·L(k)) with L(k) = arctan(k)/k. Check against the tables in
  Ganapol, *Analytical Benchmarks for Nuclear Engineering Applications* (OECD/NEA 2008)
  (look up the exact table before relying on it). Target: < 0.5 % out to 20 mfp.
- **OpenMC multigroup mode on the same xsgen files:** code verification with real data.
  Use `transport_correction: false` (Σ_t + `nu_scatter_matrix`, isotropic P0, which OpenMC MG
  can represent). Spheres: water 30 cm; concrete 1 m; water + concrete. Central point
  source: 14 MeV, and a Watt spectrum. Compare the outward leakage per group at each
  interface and the layer-average flux. Pass: within max(2 %, 3σ) where MC σ < 2 %. Reuse the
  OpenMC setup in `xsgen/verification.py`. Marked `openmc`.
- **OpenMC continuous-energy, same spheres:** validates the whole chain (data + transport
  correction + S_N) below 20 MeV. Reported, with no hard threshold. This automates the
  quick check's missing "Check 3".
- **Restart:** full 3-layer run vs restart after layer 1: report difference (expected: restart
  ≥ full, a few %–tens of % depending on backscatter); test only the sign and that it runs.
- **Validation errors:** missing file, mismatched group edges, bad/incompatible units, spectrum
  outside groups, wrong lengths → clear messages, no computation.
- **Later, experimental validation (not in this plan):** SINBAD (OECD/NEA) OKTAVIAN spheres.
  These have a 14 MeV D-T source at the centre and measured leakage spectra, which map
  directly onto output (1). It needs SINBAD access, the benchmark's source spectrum and an
  iron material in xsgen.
- Run: `neutron-sim examples/simulation.yaml -d xs_1gev` end-to-end; `pytest tests/neutron_sim`.

## Progress

- 2026-12-15 — Step 0 and step 1 done (not committed yet): `neutron_sim/{units,models,rebin,xsdata,load,__main__}.py`,
  `examples/simulation.yaml`, `tests/neutron_sim/` (42 tests). `neutron-sim sim.yaml --check` validates only;
  without `--check` it exits 2 ("solver not implemented yet") until step 2. The top-level loader went into
  `load.py` (not listed under Files). `energy_units` and layer `units` are required (no default).
  A restart file is `{source: {...}, metadata: {...}}`; its path is resolved relative to the simulation YAML.
- Note for step 3: `xs_out` (20 MeV) matrices have round-off upscatter (~1e-17 of the row sum) up to
  ~15 MeV, and `xs_1gev` has `thermal_cutoff_eV = 2e7`. `MaterialXS.upscatter_groups` therefore
  uses a relative threshold (`UPSCATTER_RTOL = 1e-12`): real upscatter stops below ~13 eV in both sets.
- 2026-12-15 — Step 1 committed (5e33650). Step 2 done (not committed): `quadrature.py`, `mesh.py`,
  `sweep.py` (numba 0.68), `solver.py` (uncollided + first-collision source, within-group GMRES,
  one-group point source), `tests/neutron_sim/test_sim_transport_1g.py`. Findings and changes to
  the plan, for review:
  - **Mesh grading at the source.** The first-collision source goes as 1/r², and uniform τ = 0.25
    cells overestimate the collided flux at 0.5 mfp by ~20 % (exact Green's function). The first
    layer is now graded (Δr ≤ 0.1 r, first cell 0.1 h) until cells reach the uniform width h.
  - **GMRES in several passes with per-cell scaling.** The flux spans many decades, and an
    unscaled 2-norm residual of 1e-8 left the bulk under-converged (1 % particle loss, c = 0.9
    sphere). Pass 1 is unscaled. Later passes scale the unknowns cell by cell (failed cells are
    extrapolated at the asymptotic within-group decay κ(c)Σ). A solve is accepted only when every
    cell's own relative residual is < max(1e-6, 100·tol).
  - **No negative-flux fixup by default.** GMRES needs a linear sweep, and a fixup applied in a
    final sweep is inconsistent with the converged source: up to 1.5 % particle balance error
    (c = 0.3, τ_max = 1, S16). The reported solution is the linear diamond-difference one, which
    conserves particles exactly. Negative outgoing angular values are counted (`negative_psi`),
    and so are negative total-flux cells. `fixup=True` is still available in
    `solve_within_group`. With transport correction the *collided* flux is legitimately negative
    in groups with negative TC diagonals; only the total flux should be ≥ 0.
  - **Decay test.** Far from a point source φ ~ e^{−κr}/r, so ln(r φ) decays at κ (r²φ at κ − 1/r,
    a few % slower at 10–25 mfp). Tests use ln(r φ); the step 5 quick-check comparison must do the same.
  - **Exact Green's function** (Fourier inversion, Σ = 1): S64 with τ = 0.05 is within 0.5 % of
    the exact result for c = 0.9 and 0.99, r = 0.5–10 mfp. S16 is within 1 % (c = 0.99) and 2.5 % (c = 0.9;
    ray effect at 10 mfp). For c = 0.3 the ray effects of the concentrated first-collision source
    reach −3 % (S16, 10 mfp).
  - **For step 5:** with τ_max = 1 and S16, a pure-absorber-like group (water thermal with TC,
    c ≈ 0.12, Σ_tr = 35/cm), driven by the point source alone, shows diamond-difference
    oscillations, i.e. negative total flux at ≈ 1e-9 of the peak beyond ~10 mfp. In the
    multigroup problem the downscatter source is spread out, so check this in the convergence
    study (smaller τ_max, or a positive scheme, if needed).
- 2026-12-15 — **Decision (user): no negative-flux fixup by default** (linear diamond-difference
  solution, exact particle balance). **Step 4 must add a report check:** list every negative value
  in the interface and layer-average outputs with its size relative to that layer's (or
  interface's) largest group value. Above 1e-6 relative, warn and recommend a finer mesh for that
  layer (`max_cell_optical_thickness` or `cells`); below it, a one-line note that it is
  round-off-level noise. Output files keep the computed values (no clipping).
- 2026-12-15 — Step 2 committed (2f8a101). Step 3 done (not committed): `multigroup.py`
  (`solve_problem`), `solver.solve_coupled` (one GMRES routine for one group or a coupled block;
  `solve_within_group` is its one-group case), face scalar flux from the sweep, optional
  `sigma_a` for the balance split, CLI runs the solve and prints balance + interface crossings,
  `tests/neutron_sim/test_sim_multigroup.py`.
  - Upscatter block = groups 0..t, t = highest group receiving upscatter after removing
    round-off entries (< 1e-12 of the row): xs_1gev groups 0–49 (< 13 eV), xs_out 0–50.
  - Example (water 30 cm + concrete 1 m, S16, τ_max 1): xs_1gev 112 groups, 2084 cells, 7–10 s,
    balance 2.1e-7; xs_out 100 groups 38 s, balance 5.5e-7. No negative total flux.
    N+ = 0.306 after the water, 3.8e-4 leaves the concrete; N− = 0.17 at the water/concrete
    interface (backscatter from the concrete, relevant to the restart approximation).
- 2026-12-15 — Step 3 committed (6780970). Step 4 done (not committed): `outputs.py`
  (`source_after_<k>_<layer>.yaml`, `results.h5`, `layer_flux.csv`, `interfaces.csv`, `REPORT.md`),
  CLI writes them to `-o` (default `sim_out/<stem>/`), `tests/neutron_sim/test_sim_outputs.py`.
  - Restart files: `{source: {...}, metadata: {...}}`, spectrum = N+ per group at r_k in group
    edges (rebins exactly). Negative N+ entries can't be a source: set to 0 in the restart file only,
    listed in its metadata and in the report (the user decision "no clipping" covers the data files).
  - **Finding: under transport correction the partial currents N+/N− of a group with a negative
    TC diagonal can be negative.** The collided flux of such a group is a negative correction; only
    the scalar flux and the net crossing N+ − N− are meaningful. This does not change with the
    mesh (4-group test material: N− = −0.049 at τ_max 1 and 0.2). The negative-values check
    attributes these to "transport correction" (no finer-mesh advice). Real data
    (polyethylene 20 cm + concrete 50 cm + water 20 cm, 14.1 MeV line, xs_1gev): one such value,
    N− in the source group at the concrete/water interface, 4 % of that row.
  - Restart vs full run (sign as expected where TC artifacts are small): example water/concrete
    +6 %; polyethylene/concrete/water +2.3 % (after layer 1), +12.7 % (after layer 2). With the
    extreme synthetic TC the restart came out 14 % *lower*, so the sign test runs without TC.
    Open point for step 5: the restart source uses N+, which carries the TC partial-current
    artifact in groups with negative TC diagonals.
- 2026-12-15 — Step 4 committed (b08830a). Step 5 done (not committed): `neutron_sim/README.md`,
  `neutron_sim/verify_openmc.py`, `tools/sim_openmc_compare.py`,
  `tests/neutron_sim/test_sim_verification.py` (fast + `-m slow`), `tests/neutron_sim/test_sim_vs_openmc.py`
  (`-m openmc`, ~35 s). Also: material `air` added to `examples/materials.yaml` (PNNL-15870 dry air;
  ENDF/B-VIII.0 has N14/N15/Ar; the processed JENDL/HE lacks N14 and Ar — raw `n014n.jhe`,
  `ar0{36,38,40}n.jhe` exist, `scripts/process_jendl_he.py N14 Ar36 Ar38 Ar40`; air xs files not generated).
  - Void cavity: pure absorber gives the same N+ and an inverse-square shift of the flux (1e-12);
    a scattering shell sends a substantial return current through the cavity, balance < 1e-6.
  - Mesh/S_N convergence on real data (S16/S32 × τ_max 1/0.5): totals < 0.13 %, groups < 0.26 %;
    the defaults are adequate.
  - Deep attenuation vs `tools/quick_check.py`: concrete 200 MeV −2.9 %; water 2 MeV approaches
    κ = 0.1072/cm with depth (+13 % at 40–70 cm … +0.2 % at 200–230 cm). In these cases the slowest
    group is uncollided-limited, so the fit uses ln(r²φ).
  - Ganapol (NEA/DB/DOC(2008)1) has no point-source table (Benchmark 3.1 point source is a figure
    only). Its Table 3.1.1 (plane beam, c = 0.9) checks the Fourier kernel L/(1 − cL) that the exact
    point-source reference in `test_sim_transport_1g.py` inverts: agreement < 1e-5.
  - **OpenMC multi-group**, same xsgen files (P0, no TC; MGXS order flipped; scatter_matrix =
    ν-scatter, multiplicity = ν-scatter / scatter, convention checked on a 2-group infinite medium),
    water 30 cm / concrete 1 m / both, 14.1 MeV and Watt, 4e6 histories: all pass; totals within
    1.2 % (N+ after water −0.3 % to −0.8 %). Criterion: max(2 %, 3σ) on sums over groups and
    max(2 %, 4σ) per group (~200 group checks per case; σ from 20 batches) where σ_MC < 2 %. Sums
    are tallied in one energy bin: σ from summed group variances was 3× too small (one history
    scores in many groups).
  - **OpenMC continuous energy** (neutron-sim with TC, xs_out, 1e6 histories), report only:

    | case | N+ after layer 1 | N− | flux layer 1 | flux layer 2 |
    |---|---|---|---|---|
    | water 30 cm, 14.1 MeV | −5.0 % | | −0.8 % | |
    | concrete 1 m, 14.1 MeV | −2.4 % | | −1.3 % | |
    | water + concrete, 14.1 MeV | −6.9 % | −9.2 % | −1.2 % | −6.7 % |
    | water 30 cm, Watt | +46 % | | −2.2 % | |
    | water + concrete, Watt | +39 % | +34 % | −1.8 % | +57 % |

    Water/Watt without TC: N+ −67 %; S64 = S16. **The transport-corrected P0 data, not the
    S_N solution, dominate the error of currents through hydrogenous layers**: the diagonal
    correction treats all anisotropy as forward within-group scattering, which hydrogen (strong
    angle–energy correlation) does not follow. This also answers the step 4 open point: the
    restart source (N+) carries this error and the TC partial-current artifact, so restarts
    after hydrogenous layers are approximate. Fix: P_N (P3) scattering matrices in xsgen and an
    anisotropic-scattering source in the sweep (follow-up).
