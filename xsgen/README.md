# xsgen — how the multigroup data are made

`xsgen` turns a list of materials into multigroup neutron cross sections and
scattering matrices for a 1D spherical shielding solver. This document explains
what it does and why: first an overview, then the physics and numerics in full
detail. Design decisions and their history are in
[../xs_material_database_design.md](../xs_material_database_design.md).

**Contents**

- Overview: [In one paragraph](#in-one-paragraph), [Pipeline](#pipeline), [Running it](#running-it), [What you get](#what-you-get), [How it was verified](#how-it-was-verified), [Main assumptions and limitations](#main-assumptions-and-limitations)
- Physics and numerics: [1 Materials](#1-materials-and-number-densities), [2 Nuclear data](#2-nuclear-data-and-providers), [3 Group collapse](#3-group-collapse), [4 Scattering matrices](#4-scattering-matrices), [5 Secondary distributions](#5-secondary-neutron-distributions-by-law), [6 Thermal](#6-thermal-scattering), [7 Incident-energy integration](#7-incident-energy-integration), [8 Derived quantities](#8-derived-quantities-and-transport-correction), [9 Self-checks](#9-self-checks), [10 Verification](#10-verification-against-monte-carlo), [11 Output reference](#11-output-file-reference), [12 Numerical parameters](#12-numerical-parameters), [13 Assumptions](#13-assumptions-a1a11-and-limitations)

---

# Overview

## In one paragraph

A deterministic transport solver needs, for each material and energy group *g*,
how often neutrons collide (Σ_t), how many disappear (Σ_a), and where scattered
neutrons go (the transfer matrix Σ_s(g→g′)). Evaluated nuclear data libraries
(ENDF/B-VIII.0) give these as continuous functions of energy, plus the energy and
angle distributions of emitted neutrons for every reaction. `xsgen` converts each
material's composition to atom densities, averages the cross sections over each
group with an assumed flux shape (default 1/E), and integrates the library's
secondary-neutron distributions to build the transfer matrices, including
slowing-down by elastic and inelastic scattering, (n,2n) multiplication and
thermal motion and chemical binding at low energy. The result is checked for
internal consistency on every run and was verified against OpenMC Monte Carlo.

## Pipeline

```
materials.yaml ──► atom densities N_i (per isotope; elements expanded to natural isotopes)
                                    │
data_sources.yaml ──► providers ──► pointwise σ(E), angle/energy distributions, S(α,β)
                                    │
             group structure + weighting w(E)
                                    │
           ┌────────────────────────┴────────────────────────┐
   group cross sections                              transfer matrices
   Σ_t, Σ_el, Σ_nonel, Σ_cap, Σ_a                    count, production (ν), P1 moment
           └────────────────────────┬────────────────────────┘
                   self-checks, transport correction
                                    │
              xs_out/<material>.h5  +  xs_out/REPORT.md
```

## Running it

```bash
python -m xsgen examples/materials.yaml --sources examples/data_sources.yaml --out xs_out/
```

| Option | Default | Meaning |
|---|---|---|
| `--groups N` / `--emin` / `--emax` | 100, provider range | log-uniform groups |
| `--group-edges FILE` | — | explicit edges (eV, ascending; example: `examples/group_edges_1gev.txt`) |
| `--weighting {1/E,flat,file}` / `--weighting-file` | 1/E | flux shape inside groups |
| `--points-per-group` | 20 | extra collapse points per group (§3) |
| `--materials A B` | all | subset |
| `--no-matrices` | off | cross sections only |
| `-j N` | all CPUs | parallel processes for transfer matrices |
| `--report NAME` | REPORT.md | run report file name |

The nuclear data library is only needed to **generate** data. The output files are
self-contained; the solver needs nothing else. The library location is set in
`data_sources.yaml` (`${NUCLEAR_DATA_DIR:-../../nuclear_data}/...` in the example, i.e. a
`nuclear_data` folder next to the repository by default):
paths accept `${VAR}`, `${VAR:-default}` and `~`, and relative paths are resolved
against the `data_sources.yaml` file, so the library can live on another disk or a
network share (`export NUCLEAR_DATA_DIR=/mnt/share/nuclear_data`).

## What you get

Per material, `<name>.h5` with groups in **ascending** energy (group 0 lowest) and
matrices indexed `M[from, to]`:

- `sigma_t`, `sigma_s`, `sigma_a`, `sigma_tr`, `mu_bar`, `sigma_elastic`,
  `sigma_nonelastic`, `sigma_capture` (1/cm)
- `scatter_matrix` (reaction count), `nu_scatter_matrix` (neutron production),
  `nu_scatter_matrix_tc` (production with transport correction on the diagonal)
- metadata: inputs and their SHA-256, library files, temperatures, weighting,
  assumptions, warnings

and one `REPORT.md` per run: what was used (inputs, every library file read with
its SHA-256, settings, assumptions), the checks per material (PASS/WARN/INFO/FAIL),
and Σ_t, Σ_s, Σ_a, μ̄, Σ_tr and mean free path at reference energies.

For S_N: use `sigma_t` with `nu_scatter_matrix`, or `sigma_tr` with
`nu_scatter_matrix_tc`. For diffusion: D_g = 1/(3 Σ_tr,g).

## How it was verified

- **Analytic tests** for every kinematic and distribution building block (two-body
  kinematics, μ̄ = 2/(3A), free-gas detailed balance and energy-transfer limits,
  CDFs of every law).
- **Library checks** against well-known thermal values (H capture 0.332 b,
  ¹⁰B absorption 3840 b, water Σ_a(0.0253 eV) = 0.0222/cm…).
- **OpenMC Monte Carlo** (route B) for H (free gas), water, O-16, C-12, iron and
  concrete: all group quantities agree within 0.2–1.5 %, and ≥ 99 % of significant
  matrix elements agree within 5 % or 3σ (§10).
- **Above 20 MeV** (JENDL/HE-2007): σ_t = σ_el + σ_nonel, every distribution uses an
  implemented law, kernels normalized, O-16 elastic μ̄ at 100 MeV forward-peaked,
  and water to 1 GeV keeps all matrix identities with neutrons from above 20 MeV
  landing below it (`tests/test_jendl_he.py`). No Monte Carlo reference above 20 MeV
  yet.
- **Regression**: golden values for the example materials (≤ 20 MeV with matrices
  for water; to 1 GeV with `drop`) in `tests/data/regression.json`.

## Main assumptions and limitations

- **Infinitely dilute**: no resonance self-shielding beyond the weighting spectrum.
  In thick iron the 1/E-weighted Σ_t is too high in resonance groups (e.g. near
  24 keV), so attenuation in steel is overstated. Refeeding a solver flux with
  `--weighting file` reduces this.
- **P0 matrix + transport correction**, not higher Legendre orders.
- **ENDF/B-VIII.0 up to 20 MeV**; 20 MeV–1 GeV (JENDL/HE) is the next step.
- Library inconsistencies are reproduced, not corrected (listed as warnings).
- Temperatures: nearest tabulated library temperature.

---

# Physics and numerics

Notation: E incident energy, E′ outgoing energy (lab), μ cosine of the scattering
angle, A the target-to-neutron mass ratio (AWR), groups g with edges
E_0 < E_1 < … < E_G, w(E) the weighting spectrum, N_i atom density of nuclide i
(atoms per barn·cm; 1 barn = 10⁻²⁴ cm², so N·σ[b] is in 1/cm).

## 1 Materials and number densities

A material is a composition (elements or nuclides, atom or weight fractions) or a
chemical formula, a density, a temperature (default 293.6 K) and optional
impurities in ppm by weight (`xsgen/materials.py`).

- **Weight fractions** w_k: atom fractions a_k are converted with
  w_k = a_k M_k / Σ_j a_j M_j (molar masses from OpenMC's atomic-mass data).
- **Impurities** (A5): impurity weight fractions are ppm × 10⁻⁶ and the main
  composition is scaled by (1 − Σ w_imp), so fractions sum to 1.
- **Elements → isotopes**: natural isotopic abundances; an element is kept as an
  element only if a provider has elemental data (none do for ENDF/B-VIII.0).
- **Atom densities**: N_i = ρ N_A w_i / M_i × 10⁻²⁴ with ρ in g/cm³.

## 2 Nuclear data and providers

A *provider* supplies pointwise data for an energy range [E_min, E_max); a
composite of providers covers the whole group structure, with gaps or overlaps
rejected and each library boundary forced onto a group edge (A8), so no group
mixes libraries. The current provider reads OpenMC HDF5 libraries
(`providers/openmc_hdf5.py`):

- cross sections lin-lin on each nuclide's native grid at the nearest tabulated
  temperature (A10; 293.6 K is tabulated for ENDF/B-VIII.0);
- redundant reactions (MT1, MT3, MT4, MT101…) built from their components;
- secondary-neutron distributions and S(α,β) tables as OpenMC objects.

**Thermal scattering laws (TSL).** For a bound nuclide (e.g. H in H₂O), below
the table's upper energy E_TSL (10 eV for H in H₂O, 4.9 eV for H in CH₂) the
free-atom elastic cross section is replaced by the bound elastic + inelastic
cross sections, and
σ_t = σ_TSL + (σ_MT1 − σ_MT2). ENDF/B-VIII.0 has no liquid-water oxygen table, so
oxygen in water is a free gas. A requested but missing table is an error unless
`allow_free_gas_fallback` (A9).

**Above 20 MeV: JENDL/HE-2007.** `examples/data_sources_1gev.yaml` adds a second
`openmc_hdf5` provider, `jendl_he`, for [20 MeV, 1 GeV) (ENDF/B-VIII.0 stays below
20 MeV; the switch is a hard, forced group edge, A8):

```bash
python -m xsgen examples/materials.yaml --sources examples/data_sources_1gev.yaml --emax 1e9 --out out_1gev
```

JENDL/HE-2007 (20 MeV–3 GeV, 105 nuclides) is published only as ENDF-6, so
`scripts/process_jendl_he.py` runs NJOY 2016 (reconr, broadr, acer, via
`openmc.data.IncidentNeutron.from_njoy`) at 293.6 K and writes OpenMC HDF5 plus a
`cross_sections.xml` (no separate ACE provider type is needed). The download must be
done in a browser (the JAEA server blocks scripted downloads; see the script header).
Two files need care, handled by the script:

- Co59 has a non-ASCII byte in its MF1 text (replaced by a space);
- H1 gives its MT5 neutrons (pion production, above ~270 MeV) in MT201 with ENDF
  LAW 7 (lab angle, then E′ per angle), which ACER cannot process and OpenMC cannot
  store in HDF5. The script strips MT201–210 before NJOY, rebuilds MT5 from MF3 on
  the NJOY grid, converts the LAW 7 table exactly to an equivalent lab-frame law 61
  table (P(E′) = ∫p(μ)f(E′|μ)dμ, p(μ|E′) = p(μ)f(E′|μ)/P(E′) on the file's nodes) and
  attaches it with yield σ₂₀₁/σ₅. Between 20 MeV and ~270 MeV hydrogen is pure elastic.

Above 20 MeV JENDL/HE puts all non-elastic channels in MT5 (MT4, MT101, MT102 are
~0 there), so Σ_a above 20 MeV is the small part of MT5 without neutrons and the
nonelastic cross section is essentially MT5.

**Missing nuclides** (`options.missing_nuclide_data`). JENDL/HE-2007 has no H2,
O17, O18, B or Eu. With `error` (default) the run stops before any computation and
lists every missing nuclide and the materials using it. With `drop` (used in
`data_sources_1gev.yaml`), only within the provider that lacks them:

- a natural element keeps its atom density, shared among the isotopes the provider
  has in renormalized natural proportions (H → H1, O → O16);
- an explicit nuclide (B10, B11) or an element with none of its isotopes (B, Eu) is
  dropped, which under-estimates attenuation above 20 MeV — negligible for ppm
  impurities, but B4C loses 80 % of its atoms there.

Every adjustment is logged, stored per provider in the HDF5 attribute
`composition_adjustments`, and listed in `REPORT.md` (check "Nuclide coverage": WARN).

## 3 Group collapse

Group constants preserve reaction rates for the assumed flux w(E):

$$\Sigma_g = \frac{\int_g \Sigma(E)\,w(E)\,dE}{\int_g w(E)\,dE}, \qquad \Sigma(E) = \sum_i N_i\,\sigma_i(E).$$

The integral is computed **exactly** for lin-lin data: on the union of all
nuclides' native grids, group edges, weighting breakpoints and library boundaries,
σ is linear in every interval, and each weighting has a closed form for
∫(linear σ)·w (`groups.py`):

- **1/E** (A1, default): with x = ΔE/E₁, L = ln(1+x),
  $\int_{E_1}^{E_2} \frac{\sigma(E)}{E}dE = \sigma_1 L + (\sigma_2-\sigma_1)\frac{x-L}{x}$
  (series for x − ln(1+x) at small x).
- **flat**: trapezoid (exact).
- **file** (tabulated φ, lin-lin): Simpson (exact for linear × linear).

Resolved resonances are therefore integrated without sampling error, which a fixed
fine grid would not do (narrow Fe, Na, Al, ⁵⁹Co, Eu resonances). Twenty
log-spaced points per group are added (`--points-per-group`) for the few
non-linear pieces (Bragg-edge 1/E tails of coherent elastic scattering).

## 4 Scattering matrices

Every reaction with an outgoing neutron contributes to the transfer matrix;
reactions without one form Σ_a. For reaction r of nuclide i with yield ν_r(E)
and secondary distribution p_r(E → E′, μ):

$$\nu\Sigma_{r,\ell}(g\to g') = \frac{\int_g w\,N_i\,\sigma_r\,\nu_r \int_{g'}\!\int_{-1}^{1} P_\ell(\mu_{lab})\,p_r(E\to E',\mu)\,d\mu\,dE'\,dE}{\int_g w\,dE}.$$

Three quantities are accumulated per nuclide:

| Quantity | Definition | Output |
|---|---|---|
| count | ℓ = 0, ν_r → 1 | `scatter_matrix`, `sigma_s` (row sums) |
| production | ℓ = 0 | `nu_scatter_matrix` |
| P1 moment | ℓ = 1, summed over g′ | Σ_s1,g (transport correction) |

The engine (`transfer/`) evaluates, at an incident energy E, a **kernel**: the
probability p₀(E → g′) of landing in each group (normalized to 1), the mean lab
cosine μ̄₁(E) and the mean outgoing energy Ē′(E). §5–6 describe kernels, §7 the
integration over E. Neutrons emitted below the lowest edge are put in group 0;
above the top edge, in the top group.

**Kinematics (CM → lab).** A neutron emitted in the centre-of-mass frame with
energy E′_c and cosine μ from a target of mass A has

$$E'_{lab} = E'_c + \frac{E + 2\mu (A+1)\sqrt{E E'_c}}{(A+1)^2}, \qquad
\mu_{lab} = \mu\sqrt{\frac{E'_c}{E'_{lab}}} + \frac{1}{A+1}\sqrt{\frac{E}{E'_{lab}}}.$$

E′_lab is **linear in μ**, so for fixed E′_c the probability of landing in a
group is an exact difference of the angular CDF at the μ values where E′_lab
equals the group edges (`kernels.cm_bin`). Only edges inside the node's band
[E′_lab(−1), E′_lab(+1)] are evaluated. μ̄₁ is the angular average of μ_lab by
Gauss–Legendre quadrature split at the angular table's breakpoints.

For elastic scattering off a target at rest, E′_c = E A²/(A+1)², which gives
E′_lab = E (A² + 2Aμ + 1)/(A+1)² ∈ [αE, E] with α = ((A−1)/(A+1))², and for
isotropic CM scattering μ̄_lab = 2/(3A).

## 5 Secondary-neutron distributions by law

The laws present in the example materials were inventoried first
(`tools/law_inventory.py`). Only those are implemented; anything else is an error
naming nuclide, MT and law. Incident-energy interpolation follows **OpenMC's
sampling**, so deterministic and Monte Carlo results describe the same physics.

| Law (ACE) | Where (ENDF/B-VIII.0) | Treatment |
|---|---|---|
| elastic (two-body) | all nuclides, MT2 | angular table at E mixed linearly between tabulated energies (as OpenMC samples table i or i+1 with probability r); two-body CM binning |
| 3 level inelastic | MT51–90 | E′_c = (A/(A+1))²·(E − E_threshold) (the library's mass ratio, e.g. 0.9649 for ⁵⁶Fe); two-body CM binning with the level's angular distribution |
| 4 continuous tabular | ¹⁵¹Eu | lab frame: exact CDF differences of the outgoing table; angle uncorrelated (μ̄₁ = table mean) |
| 9 evaporation | O, C, Na isotopes | p(E′) ∝ E′ e^(−E′/θ(E)) on [0, E − U], analytic CDF; lab or CM |
| 44 Kalbach–Mann | O, C, Si, Ca, … | tabular E′ with p(μ) = a/(2 sinh a)[cosh aμ + r sinh aμ], analytic CDF; r, a interpolated per OpenMC (histogram or linear in E′) |
| 61 correlated | Fe, Co, Si, Eu-153 | tabular E′, one angular table per tabulated E′; the table of the CDF-nearer point is used (as OpenMC); lab tables vectorized |
| 66 N-body phase space | ²H (n,2n) | p(E′_c) ∝ √E′_c (E_max − E′_c)^(3n/2−4), a Beta(3/2, 3n/2−3) law (analytic CDF), isotropic in CM, E_max = (A_p−1)/A_p · (A E/(A+1) + Q) |

**Unit-base interpolation** (laws 4, 44, 61): between tabulated incident energies
E_i < E < E_{i+1} (fraction r), OpenMC samples table i or i+1 with probability
1−r, r and linearly maps its outgoing range onto
[E₁, E_K] = (1−r)[E_{i,1}, E_{i,K}] + r[E_{i+1,1}, E_{i+1,K}]. xsgen uses the same
mixture of the two mapped tables.

**Continuum in the CM frame**: outgoing CM energies are integrated with 4-point
Gauss–Legendre nodes on every interval between table points and group edges; each
node is binned exactly in angle as above.

**Multiplicity**: ν_r(E) is the product yield (2 for (n,2n), tabulated for MT5).
MT5 yields can be < 1 (e.g. ⁴⁰Ca), so a production row can be smaller than the
count row. MT5 events count fully in Σ_s; the solver's neutron balance is
unaffected because it uses Σ_t and the production matrix.

**Above 20 MeV (JENDL/HE-2007).** `tools/law_inventory.py` with
`examples/data_sources_1gev.yaml` finds only laws the engine already has: elastic,
3 (level data from the base evaluation, zero cross section above 20 MeV), 4 and 9
(C, O isotopes), 61 in CM (MT16–91, 16 nuclides) and 61 in the lab (MT5, all
nuclides; H1's LAW 7 is converted to this form during processing). An unlisted law
is still an error. Neutrons emitted below 20 MeV by a reaction above 20 MeV are
binned into the lower groups like any other outgoing energy: the transfer rows of
groups above 20 MeV cover all groups.

**Fission** is rejected (no fissile materials in scope).

## 6 Thermal scattering

Below a few eV the target's thermal motion and chemical binding matter, and
neutrons can gain energy (upscatter).

**Regimes** for elastic scattering of nuclide i:

| Energy | Treatment |
|---|---|
| E < E_TSL (bound nuclide) | S(α,β) table: incoherent inelastic + elastic |
| E_TSL ≤ E < 400 kT (≈ 10.1 eV at 293.6 K) | free-gas kernel |
| E ≥ 400 kT | target at rest (§4) |

**Free gas** (`transfer/thermal.py`). For a Maxwellian gas of mass A at
temperature T and constant σ (OpenMC's default treatment), the scattering law is

$$S(\alpha,\beta) = \frac{1}{\sqrt{4\pi\alpha}}\exp\left(-\frac{(\alpha+\beta)^2}{4\alpha}\right),
\quad \alpha = \frac{E + E' - 2\mu\sqrt{E E'}}{A\,kT},\quad \beta = \frac{E'-E}{kT},$$

with $d^2\sigma/dE'd\mu \propto \sqrt{E'/E}\,S(\alpha,\beta)$. At fixed E′, α is
linear in μ, and substituting u = √α removes the 1/√α singularity:

$$P(E\to E') \propto \int_{u_-}^{u_+} \exp\!\left(-\frac{(u^2+\beta)^2}{4u^2}\right)du,
\qquad u_\mp = \frac{|\sqrt E \mp \sqrt{E'}|}{\sqrt{A kT}}.$$

The u-integral is done by 16-point Gauss–Legendre on 8 pieces split around the
peak u = √|β|, and the E′ integral on 400 points uniform in √E′ (plus group edges)
over the kinematically reachable range (target speeds up to 6√(kT/A)). The kernel
is normalized numerically. The cross section itself is the library's
Doppler-broadened MT2. Verified properties: detailed balance
e^(−E/kT) P(E→E′) = e^(−E′/kT) P(E′→E), and the mean energy change
2A(2kT − E)/(A+1)² in the limits E ≪ kT and E ≫ kT.

**S(α,β) tables** (OpenMC's processed form; sampling mirrored from OpenMC 0.16
`secondary_thermal.cpp`):

- *Incoherent inelastic*: the outgoing-energy table of the **nearer** tabulated
  incident energy E_l is used, adjusted to the actual E: points
  E′ < E_l/2 are scaled by (2E/E_l − 1), the rest shifted by (E − E_l) (a
  piecewise-linear map applied to the lin-lin table, so the binning stays exact).
  Each outgoing point has equiprobable discrete cosines, interpolated linearly in
  the CDF across each E′ bin, so μ̄₁ is the mass-weighted mean of adjacent points.
- *Incoherent elastic* (H in CH₂, ZrH): E′ = E, p(μ) ∝ e^(cμ), c = 2EW (W the
  Debye–Waller integral), μ̄ = coth c − 1/c.
- *Coherent elastic* (graphite, Be): E′ = E; Bragg edge E_k contributes μ = 1 −
  2E_k/E with probability proportional to its structure factor.

Upscatter is only allowed in groups below the thermal cutoff (the larger of
E_TSL and 400 kT); this is checked.

## 7 Incident-energy integration

The cross section varies rapidly (resonances), while the kernel varies smoothly.
For each component (a reaction's neutron product, or an elastic regime):

1. σ·w and σ·ν·w are integrated **exactly** per interval of the component's native
   lin-lin grid (plus edges, weighting breakpoints and refinement points), as in §3.
2. The kernel is evaluated at **incident nodes**: the group edges, 4 log-spaced
   points per group and the distribution's own tabulated incident energies.
3. Nodes are **refined adaptively**: each interval is bisected while the kernel at
   its midpoint differs from linear interpolation by more than 5·10⁻³ (L1 over
   outgoing groups plus |Δμ̄₁|), up to 10 levels. This matters where a narrow
   kinematic band crosses a group edge as E changes (elastic and level inelastic on
   heavy nuclides). Without it, iron matrix elements were off by up to 54 %
   against Monte Carlo.
4. Each σ interval's integral is distributed to its two neighbouring nodes with
   linear (hat) weights at the interval midpoint, never across a group edge, and
   the matrix row is the weighted sum of node kernels.

Because the hat weights sum to the interval integrals and every kernel is
normalized, row sums equal the collapsed cross sections to round-off.

Per-nuclide results are cached within a run (shared by all materials using the
nuclide, keyed by the weighting's data) and computed in parallel over nuclides.

## 8 Derived quantities and transport correction

- σ_a is collapsed **directly** from all non-redundant reactions without an
  outgoing neutron (equal to MT101 below 20 MeV to 10⁻⁶). Subtracting two large
  numbers would cost accuracy where absorption is small (thermal water: Σ_s/Σ_a ≈ 160).
- Σ_s = Σ_t − Σ_a. The scatter-matrix row sums must equal it to 10⁻⁴ (in practice
  ≤ 5·10⁻⁵: non-lin-lin TSL cross sections and the step at E_TSL are integrated on
  slightly different grids); the residual is removed by scaling the row.
- νΣ_s,g = Σ_g′ νΣ_s(g→g′); μ̄_g = Σ_s1,g / νΣ_s,g.
- **Cap above 20 MeV:** with several secondary neutrons per collision, Σ_s1 can
  exceed Σ_t (σ_tr < 0 in concrete above ~500 MeV). Above `TC_CAP_EMIN_EV` = 20 MeV
  the correction is min(Σ_s1,g, νΣ_s(g→g)): only in-group scattering is treated as
  "not scattered". Attributes `transport_correction_cap_eV`, `tc_capped_groups`.
  Not applied below 20 MeV, where hydrogen's scatters mostly leave the group and the
  full correction is the validated one. Quick check: concrete λ 111 vs NCRP 117 g/cm².
- **Transport correction** (A4): Σ_tr,g = Σ_t,g − Σ_s1,g, and
  `nu_scatter_matrix_tc` = `nu_scatter_matrix` with Σ_s1,g subtracted from the
  diagonal. A P0 matrix alone treats scattering as isotropic and overstates
  attenuation of forward-peaked fast neutrons; the correction removes the
  forward-scattered fraction from both removal and in-group scattering. With
  ~7 groups/decade only 15–30 % of scatters in hydrogenous media stay in-group, so
  the corrected diagonal is often negative. This is standard and allowed; groups
  are listed in `negative_tc_diagonal_groups`.
- If a nuclide has no elastic angular data, isotropic CM is used
  (μ̄ = 2/(3A)) and listed in `mu_bar_fallback_nuclides` (none in ENDF/B-VIII.0
  for the example materials).

## 9 Self-checks

Run for every material; "error" stops the run.

| Check | Action |
|---|---|
| every kernel normalized to 10⁻⁶ and non-negative | error |
| row sums = Σ_t − Σ_a within 10⁻⁴ before renormalization | error |
| no upscatter from groups above the thermal cutoff (10⁻⁶) | error |
| no negative cross sections or (uncorrected) matrix elements | error |
| energy balance ν·Ē′ ≤ E + Q (2 % of E) | warning |
| outgoing E′ above the incident E (outside the thermal range) | moved to the incident group, warning (> 10⁻⁹ of a kernel) |

The energy-balance check fails for **library** reasons, which xsgen reproduces as
OpenMC does: just above threshold, ENDF/B-VIII.0 tabulates MT91 outgoing energies
far above E + Q for ⁵⁴,⁵⁶,⁵⁸Fe and ⁵⁹Co (and ¹⁵³Eu, ¹⁸O MT17). Their cross sections
are tiny there. Outgoing energies above E occur in JENDL/HE H1 MT5 (converted
from LAW 7): at its 279 MeV threshold the table reaches 350 MeV (15 % of the
kernel above E); that probability is moved to the incident group, which keeps
counts and production and avoids upscatter. All checks and warnings appear in `REPORT.md`.

## 10 Verification against Monte Carlo

`xsgen/verification.py`, `tools/mgxs_compare.py`, `tests/test_vs_openmc.py`
(`pytest -m openmc`). OpenMC runs an infinite medium (reflective box) with a
point source of 50 % 14 MeV and 50 % Watt fission spectrum, tallying group
cross sections (tracklength), scatter/nu-scatter with a P1 Legendre filter and
group-to-group matrices (analog), and a fine flux spectrum. xsgen is then run with
that flux as weighting (`file`), so both sides use the same intra-group spectrum.
The fine flux is tallied on the nuclides' **native energy grids**: with only 20
bins per group the flux dips at O-16 resonances (self-shielding in the pure
medium) were unresolved and σ_a differed by 8.5 %.

Results with 10⁶ histories per case (100 groups, ENDF/B-VIII.0):

| Case | Worst group difference (Σ_t, Σ_a, Σ_s, νΣ_s, Σ_s1) | Matrix elements within 5 % or 3σ |
|---|---|---|
| H-1 free gas | 1.2 % | 99.9 % |
| water (H in H₂O) | 1.3 % | 100 % |
| O-16 (+0.1 % ¹⁰B) | 1.0 % | 99.3 % |
| C-12 (+0.1 % ¹⁰B) | 0.6 % | 100 % |
| iron (natural) | 0.8 % | 99.4 % |
| ordinary concrete | 1.5 % | ≥ 97 % (test threshold) |

Pass criteria: groups with MC relative error < 2 %, |A − B| ≤ max(3 %, 3σ)
(Σ_s1 relative to νΣ_s); matrix elements carrying ≥ 5 % of their row with MC error
< 5 %: ≥ 97 % within 5 % or 3σ.

## 11 Output file reference

Datasets (all 1/cm unless noted; G groups, ascending):

| Dataset | Shape | Meaning |
|---|---|---|
| `group_edges` | G+1 | eV |
| `sigma_t` | G | total |
| `sigma_elastic` | G | MT2, or bound elastic + inelastic below E_TSL |
| `sigma_nonelastic` | G | σ_t − σ_elastic, free-atom (not the stored MT3: processed JENDL/HE Si28 has an MT3 that is wrong between 20 and 22 MeV) |
| `sigma_capture` | G | (n,γ), MT102 |
| `sigma_s` | G | reactions with an outgoing neutron (row sums of `scatter_matrix`) |
| `sigma_a` | G | reactions without an outgoing neutron |
| `sigma_tr` | G | Σ_t − Σ_s1; above 20 MeV Σ_t − min(Σ_s1, νΣ_s(g→g)) (§8) |
| `mu_bar` | G | Σ_s1/νΣ_s (dimensionless) |
| `scatter_matrix` | G×G | reaction count, [from, to] |
| `nu_scatter_matrix` | G×G | neutron production, [from, to] |
| `nu_scatter_matrix_tc` | G×G | production with transport-corrected diagonal |
| `nuclide_densities/<provider>/{nuclides, density}` | — | N_i in atoms/(b·cm) |

Attributes include `material_definition` (JSON), `weight_fractions`, `tsl`,
`weighting`, `group_structure`, `group_order = "ascending"`,
`matrix_index_convention`, `scattering_order = "P0"`,
`scattering_correction = "transport_corrected"`, `thermal_cutoff_eV`,
`negative_tc_diagonal_groups`, `mu_bar_fallback_nuclides`,
`row_sum_max_relative_deviation`, `transfer_warnings`, `library_boundaries_eV`,
`missing_nuclide_data` (policy), `composition_adjustments` (JSON {provider: notes}),
`providers` (paths, temperatures used, data files read), `assumptions`,
`provenance` and `input_sha256`.

Reading in Python:

```python
import h5py
with h5py.File("xs_out/water.h5") as f:
    edges, st = f["group_edges"][()], f["sigma_t"][()]
    S = f["nu_scatter_matrix_tc"][()]       # S[g, gp]: from g to gp
```

## 12 Numerical parameters

| Parameter | Value | Where |
|---|---|---|
| refinement points per group (collapse) | 20 | `--points-per-group` |
| initial kernel nodes per group | 4 (+ edges, table energies) | `transfer/matrix.py` `NODES_PER_GROUP` |
| adaptive node tolerance / max bisections | 5·10⁻³ / 10 | `NODE_TOLERANCE`, `MAX_REFINEMENTS` |
| free-gas cutoff | 400 kT | `transfer/thermal.py` `FREE_GAS_CUTOFF_KT` |
| free-gas outgoing points | 400 in √E′ | `free_gas_kernel` |
| CM continuum quadrature | 4-point GL per segment | `EnergyDist.nodes` |
| μ quadrature for μ̄₁ | 32-point GL, or 4 (2 if > 16 segments) per angular segment | `kernels._mu_quadrature` |
| row-sum tolerance | 10⁻⁴ | `generate.ROW_SUM_RTOL` |
| energy-balance tolerance | 2 % of E | `ENERGY_BALANCE_TOL` |

Runtime for the five example materials (100 groups, 8-core laptop): about 1.5 min.

## 13 Assumptions A1–A12 and limitations

| # | Assumption | How to change |
|---|---|---|
| A1 | weighting 1/E | `--weighting flat/file` |
| A2 | 100 log-uniform groups | `--groups`, `--group-edges` |
| A3 | P0 matrices from library distributions; free gas < 400 kT; S(α,β) < E_TSL | P1+ matrices (future) |
| A4 | transport correction from the same kernels' P1 moment, capped at the in-group production above 20 MeV; negative diagonals allowed | `TC_CAP_EMIN_EV` |
| A5 | impurities in ppm by weight, main composition rescaled | `materials.py` |
| A6 | σ_a = reactions without outgoing neutrons | — |
| A7 | secondary neutrons only as in the evaluated library | other library/model |
| A8 | hard switch at provider boundaries, which are group edges | blending option |
| A9 | free gas unless a TSL is assigned; missing TSL is an error unless allowed | `allow_free_gas_fallback` |
| A10 | nearest tabulated temperature | interpolation option |
| A11 | exact collapse on native grids; infinitely dilute (no self-shielding) | Bondarenko factors / flux recollapse |
| A12 | a nuclide missing from a needed provider stops the run; with `drop`, natural elements are renormalized and the rest dropped within that provider's range (recorded) | `missing_nuclide_data` |

Further limitations: no fission; S(α,β) only where assigned (oxygen in water is
free gas); above 20 MeV only the 105 JENDL/HE-2007 nuclides (no H2, O17, O18,
B, Eu; see A12) and their data as evaluated (no in-house cascade model); library data are used as evaluated, including the energy-balance issues above.

## 14 Quick check (design §14)

`tools/quick_check.py` reads an xsgen output folder (no nuclear data, no solver) and
reports attenuation lengths:

- **Check 1:** `concrete_ordinary`, sources at 200 MeV and 1 GeV (`--energies`; a source
  above the top edge uses the top group, noted in the report), compared with NCRP 144
  λ = 117 g/cm² (`--ref`); ratio and error factor exp[ρx(1/λ_v1 − 1/λ_ref)] at 1, 2, 3 m
  (= reference / v1 fluence; < 1 means v1 overestimates the deep fluence).
- **Check 2:** `water`, `polyethylene` (`--low-materials`), 2 MeV source (`--low-energy`),
  compared with the fission-spectrum removal cross section where known (water
  0.103 cm²/g; add others with `--low-ref '{"polyethylene": 0.12}'`). Indicative only.
- Check 3 (Monte Carlo multi-shell comparison) is not automated.

Method: the deep-penetration mode of the infinite medium with the P0 transport-corrected
data (`sigma_tr`, `nu_scatter_matrix_tc`), as a 1D transport solver would reach it far
from the source: κ solves s(κ) = 0, s = dominant eigenvalue of
Sᵀ − diag(κ / artanh(κ/Σ_tr,g)) over the groups at or below the source group (monotone in
κ, bisection; negative transport-corrected diagonals allowed). If no root exists below
min Σ_tr the result is uncollided-limited (κ = min Σ_tr, flagged). Two brackets are
reported in the `method` column (`--methods`): `p0`, the same mode with σ_t and the
uncorrected `nu_scatter_matrix` (all collisions isotropic: λ too short), and `sa`,
straight-ahead over the groups ≥ 20 MeV, κ = −(dominant eigenvalue of Sᵀ − diag σ_t)
(no angular spreading: λ too long). `tc` is skipped with a reason where σ_tr ≤ 0: at
high energy νΣ_s exceeds σ_t (several neutrons per collision), and σ_t − μ̄·νΣ_s goes
negative (uncapped correction, concrete above ~500 MeV; xsgen now caps it above
20 MeV, §8, so `tc` stays valid). The equilibrium
spectrum does not change with depth, so fluence and dose lengths are the same. The
report also gives the mean energy and > 20 MeV fraction of that spectrum.

```bash
python tools/quick_check.py xs_1gev/ --md xs_1gev/QUICK_CHECK.md --csv xs_1gev/quick_check.csv
```

Files must contain transfer matrices (not `--no-matrices`). Check 1 is only meaningful
with data to 1 GeV (`examples/data_sources_1gev.yaml`).
