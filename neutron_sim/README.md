# neutron-sim

Deterministic 1-D spherical shielding calculation on the xsgen group cross sections: a point
source (optionally inside a void cavity) at the centre of concentric material layers, solved with
multigroup discrete ordinates (S_N). Design and decisions: `features/neutron-sim.md`.

## Run

```bash
neutron-sim examples/simulation.yaml -d xs_1gev            # writes sim_out/simulation/
neutron-sim examples/simulation.yaml -d xs_1gev --check    # validate the inputs only
neutron-sim my.yaml -d xs_out -o results/my_run
```

`-d` is a folder of xsgen files `<material>.h5` (all with the same group structure); every layer
name must have a file there. Exit codes: 0 success, 1 input errors (all listed at once), 3 no
convergence.

## Input

```yaml
source:
  energy_units: MeV               # any pint energy unit
  energy_edges: [1, 2, 5, 14.1]   # bins, with spectrum = intensity per bin ...
  spectrum: [0.2, 0.3, 0.5]
  # energies: [14.1]              # ... or discrete lines (spectrum = intensity per line)
  within_bin: lethargy            # how a bin is split over groups: lethargy (default) | energy
  radius: 0                       # void cavity around the point source
  radius_units: cm
geometry:                         # centre outward; one layer per material
  - {name: water, thickness: 30, units: cm, cells: 200}   # cells optional (default: automatic)
  - {name: concrete_ordinary, thickness: 1, units: m}
settings:                         # all optional, defaults shown
  angular_order: 16               # even S_N order (Gauss-Legendre)
  transport_correction: true      # sigma_tr and the TC scattering matrix; false = P0 sigma_t
  max_cell_optical_thickness: 1.0 # in the most opaque group
  tolerance: 1.0e-8
```

`source:` can instead be the path of a restart file written by a previous run (below), relative
to the simulation YAML. The source must lie inside the data's energy range; source bins are
rebinned onto the data groups. Units of the results follow the source: a count gives fluence
(cm^-2), a rate (n/s) gives flux (cm^-2 s^-1).

## Method

- Gauss-Legendre S_N, diamond difference in space, Morel-Montry weighted diamond in angle;
  reflecting condition at the centre or the cavity surface, vacuum outside.
- First-collision split: the uncollided flux S e^-tau / (4 pi r^2) is analytic (exact cell averages),
  its first collisions are the S_N source.
- Mesh: cells of at most `max_cell_optical_thickness` mean free paths in the group with the largest
  sigma_t, graded geometrically near the point source.
- Within-group (and the thermal upscatter block, groups 0..t together): GMRES with one transport
  sweep per operator application; downscatter groups high to low energy. Convergence is checked cell
  by cell (relative residual), not only in the 2-norm, so the flux many decades below the source
  is converged.
- No negative-flux fixup: the outputs are the solution of the discrete equations, so the particle
  balance holds to the tolerance. Negative values are reported (REPORT.md and a warning) with their
  cause: mesh (diamond-difference noise in negligible groups, refine with `cells`) or transport
  correction (negative partial currents in groups with a negative TC diagonal, a property of the
  data, not an error).

## Outputs (`-o`, default `sim_out/<yaml stem>/`)

| File | Content |
|---|---|
| `REPORT.md` | inputs, data provenance (hashes), mesh, convergence, balance, per-layer table, negative values, restart note |
| `results.h5` | `mesh/`, `cell/` (flux per cell and group), `interface/` (flux, N+, N- per layer surface), `balance/`, `convergence/` |
| `layer_flux.csv` | volume-average flux per layer and group |
| `interfaces.csv` | N+ / N- (neutrons crossing outward / inward) and flux at each layer's outer radius, per group |
| `source_after_<k>_<layer>.yaml` | restart source: N+ at the outer radius of layer k |
| `inputs/` | copy of the simulation YAML, the restart source it names (if any), and `layer_materials.yaml` (definition, density, weight fractions of each layer's material) |

Figures: `python -m sim_vis output <run folder>` (see `sim_vis/README.md`).

All quantities are per source unit. A restart file used as `source:` with the remaining layers
restarts the outward-crossing neutrons from a point inside a void cavity of radius r_k. This is
conservative (radial is the most penetrating direction) and ignores backscatter from the outer
layers into the inner ones; the full run is the reference (examples: +2 % to +13 %).

## Verification (tests/neutron_sim, `pytest -m slow`, `pytest -m openmc`)

| Check | Result |
|---|---|
| One group, infinite medium, exact Green's function (Fourier inversion) | S64: < 0.5 % at 0.5-10 mfp for c = 0.9, 0.99; S16: < 1 % (c = 0.99), < 2.5 % (c = 0.9) |
| The Fourier kernel of that reference vs Ganapol (NEA/DB/DOC(2008)1, Table 3.1.1) | < 1e-5 |
| Asymptotic decay constant | within 0.5 % of the dispersion relation |
| Void cavity | pure absorber: N+ unchanged, flux shifts by the inverse square (1e-12); scatterer: net current through the cavity = source, balance < 1e-6 |
| Mesh and S_N refinement (S16/S32, tau 1/0.5, real data) | totals < 0.13 %, groups < 0.26 % |
| Deep attenuation vs `tools/quick_check.py` | concrete 200 MeV: -2.9 %; water 2 MeV: +0.2 % at 2 m |
| OpenMC multi-group, same data, P0 without TC (water 30 cm, concrete 1 m, both; 14.1 MeV and Watt) | all pass max(2 %, 3 sigma) on sums, max(2 %, 4 sigma) per group; totals within 1.2 % |
| OpenMC continuous energy (xs_out, < 20 MeV), neutron-sim with TC | layer flux -0.8 % to -6.7 % except one case; N+ / N- -2 % to -9 % (14.1 MeV), +34 % to +46 % (Watt); see below |

**Limitation found by the continuous-energy comparison: the transport-corrected P0 cross
sections.** The S_N solution of the multigroup problem is verified (the multi-group comparison);
the multigroup data are the larger error for currents through hydrogenous shields. After 30 cm
of water, N+ is -5 % (14.1 MeV line) and +46 % (Watt spectrum) vs continuous-energy Monte Carlo
(P0 without TC: -47 % and -67 %; S64 = S16). Diagonal transport correction treats all
anisotropy as forward within-group scattering, which hydrogen (strong angle-energy correlation)
does not follow. Volume-average fluxes are less affected (-0.8 % to -6.7 %), except in concrete behind
water with the Watt source (+57 %). Use the currents and the restart sources with this in mind;
higher-order (P_N) scattering matrices in xsgen and the solver are the fix (follow-up).

`tools/sim_openmc_compare.py --mode mg|ce` reruns the OpenMC comparisons.
