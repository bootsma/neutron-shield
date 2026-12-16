# Neutron Cross-Section Generator — Material Database Design

> Hand-off document for implementation. Scope: the **material database** and **cross-section generation** layer (`xsgen`). The downstream flux solver is described only for context.

---

## 1. Big Picture

We are building a simple 1D neutron shielding calculation for **spherical shells of different materials**, covering neutron energies from **~1e-5 eV to 1 GeV**. The system computes:

- Neutron flux/fluence at the **outer surface of each layer**
- **Average neutron flux within each layer**
- (Future) **Activation** calculations using the in-layer flux spectra

Pipeline:

```
materials.yaml ─┐
                ├─► xsgen (this project) ─► xs_out/<material>.h5 ─► 1D multigroup flux solver ─► flux per layer
data_sources.yaml┘                                                        (separate project)
```

`xsgen` responsibility: read material definitions + data-source config + energy range, and write **one cross-section file per material** containing multigroup data the solver needs.

### Non-goals (for v1)
- No transport solving in this package.
- No activation/depletion calculation (but keep data needed for it: fine thermal groups, impurities, TSL, metadata).
- No transport of secondary charged particles or photons. Secondary **neutrons** from every neutron-emitting reaction are kept in the transfer matrix (§7.4), but only as far as the evaluated libraries describe them (no in-house intranuclear-cascade model).

---

## 2. Design Principles

1. **Material definitions are independent of the data source.** A material never knows whether data comes from ENDF/B-VIII, JENDL/HE, TENDL, etc.
2. **Providers are split by data source, not by reaction type.** Reaction (total, elastic, capture…) is a parameter.
3. **Canonical names everywhere, translated at the provider boundary** (reactions, thermal-scattering tables).
4. **Fail loudly.** Unknown symbols, TSL names, provider types, energy-coverage gaps, or bad fractions raise errors. Any fallback (e.g. free gas instead of S(α,β)) is logged and recorded in output metadata.
5. **Traceability.** Every output file records inputs, provider/library metadata, and a hash of the input files.
6. **Store inputs as given; normalize/convert in code, in one place.**

---

## 3. Materials File (`materials.yaml`)

Human-maintained, so **YAML** (comments allowed for provenance). JSON accepted with the same schema.

### Schema

```yaml
materials:
  <material_name>:                       # dict key = unique material name
    density: {value: <float>, units: g/cm3}   # required, > 0; units g/cm3 or kg/m3
    fraction_type: weight | atom         # required with composition; no default
    temperature: 293.6                   # K, optional, default 293.6
    composition:                         # key -> fraction (exactly one of composition / formula)
      <Element or Nuclide>: <float>
    impurities:                          # optional; ppm BY WEIGHT; for activation
      <Element or Nuclide>: <float>
    formula: "H2O"                       # alternative to composition; elements only, parentheses allowed
                                         # ("Ca(OH)2"); atom basis, fraction_type omitted or "atom"
    thermal_scattering:                  # optional; default = free gas
      - {tsl: <canonical TSL name>, applies_to: <Element/Nuclide>, note: "..."}
    source: "PNNL-15870 Rev1 ..."        # optional free text provenance
```

### Example

```yaml
materials:
  water:
    density: {value: 1.0, units: g/cm3}
    fraction_type: weight
    temperature: 293.6
    composition: {H: 0.111894, O: 0.888106}
    thermal_scattering:
      - {tsl: H_in_H2O, applies_to: H}
    source: "Stoichiometric H2O"

  borated_poly_enriched:
    density: {value: 1.04, units: g/cm3}
    fraction_type: weight
    composition:
      H: 0.1369
      C: 0.8131
      B10: 0.0480      # ~96 wt% enriched boron
      B11: 0.0020
    thermal_scattering:
      - {tsl: H_in_CH2, applies_to: H}

  concrete_ordinary:
    density: {value: 2.30, units: g/cm3}
    fraction_type: weight
    composition: {H: 0.0100, O: 0.5320, Si: 0.3370, Ca: 0.0440, Al: 0.0340, Na: 0.0290, Fe: 0.0140}
    impurities: {Eu: 1.0, Co: 10.0}     # ppm by weight — PLACEHOLDERS
    thermal_scattering:
      - {tsl: H_in_H2O, applies_to: H, note: "bound-water approximation"}
    source: "PNNL-15870 Rev1, Concrete Ordinary; impurities assumed"
```

### Key conventions

- **Keys are element symbols (`Fe`) or GNDS nuclide names (`H1`, `B10`, `Fe56`, `Am242_m1`).** Z/A are derived in code (e.g. `openmc.data.ATOMIC_NUMBER`, `periodictable`), never stored.
- **Element key** → expanded to natural isotopic abundance (`openmc.data.NATURAL_ABUNDANCE`) *unless* the provider holds elemental data for that element.
- **Nuclide key** → used exactly as given; weight-fraction conversion uses the nuclide's own atomic mass.
- **`fraction_type`**:
  - `weight`: mass fractions.
  - `atom`: atom/mole fractions (need not sum to 1; normalized).
- **Impurities** are ppm by weight. Rule (implemented in one function, see §10 A5):
  1. Convert the main `composition` to weight fractions (if `fraction_type: atom`) and normalize to 1.
  2. Convert impurities to weight fractions: $w_k = \text{ppm}_k \times 10^{-6}$.
  3. Scale main fractions by $(1 - \sum_k w_k)$, then add impurities. Final total = 1; density unchanged.
  4. If an impurity element is already in `composition`, its impurity amount is **added** to it (log an info message). Element/nuclide clash rules still apply.
- **YAML gotchas**: quote `"No"` (nobelium) or use `ruamel.yaml` (YAML 1.2); write floats as `1.0e6`; always `safe_load`.

### Validation rules (on load; use `pydantic` or `__post_init__`)

| Check | Action |
|---|---|
| Unknown element/nuclide symbol | Error |
| Same element given as both element and nuclide (`B` and `B10`) | Error |
| Fraction ≤ 0 | Error |
| Sum of fractions deviates from 1 by > tolerance (weight type) | Warn (normalize) — tolerance configurable, e.g. 1e-3 |
| Density ≤ 0 or unknown units | Error |
| `composition` and `formula` both present (or neither) | Error |
| `enrichment` key (dropped from v1: use nuclide keys in `composition`) | Error |
| Unknown field, duplicate YAML key, or element without natural isotopes (e.g. Tc) | Error |
| Unknown TSL name | Error |
| TSL `applies_to` element/nuclide not in material | Error |

### Conversions (single function: `Material.atom_densities()`)

Weight → atom fraction:

$$a_i = \frac{w_i/A_i}{\sum_j w_j/A_j}$$

Atom density (atoms/b·cm, using $N_A \times 10^{-24}$):

$$N_i = \frac{\rho\, w_i\, N_A}{A_i}\times10^{-24} \qquad\text{or}\qquad N_i = a_i\,\frac{\rho\,N_A}{\sum_j a_j A_j}\times10^{-24}$$

Every provider receives only $N_i$ (per nuclide or per supported element).

---

## 4. Thermal Scattering (S(α,β))

- Optional; **default free gas**. Required for good thermal spectra (matters for activation and capture gammas).
- Stored as **canonical names** from a fixed `Enum` (`TSL`), based on ENDF/B-VIII naming.
- A `TSL_REGISTRY` records which nuclides each table binds; each provider has its own translation map.

```python
class TSL(str, Enum):
    H_IN_H2O = "H_in_H2O"; O_IN_H2O = "O_in_H2O"; H_IN_CH2 = "H_in_CH2"
    D_IN_D2O = "D_in_D2O"; GRAPHITE = "Graphite"; BE_METAL = "Be"
    H_IN_ZRH = "H_in_ZrH"; ZR_IN_ZRH = "Zr_in_ZrH"

TSL_REGISTRY = {TSL.H_IN_H2O: TSLInfo(binds=("H1",), description="H in light water"), ...}
OPENMC_TSL  = {TSL.H_IN_H2O: "c_H_in_H2O", TSL.H_IN_CH2: "c_H_in_CH2", TSL.GRAPHITE: "c_Graphite", ...}
```

- If a provider lacks a requested TSL → error by default; optional `allow_free_gas_fallback` flag logs a warning and records it in output metadata.
- Provider selects nearest tabulated temperature and logs it.
- **Note:** `periodictable`/Sears data are **bound-atom** values; ENDF-based data are **free-atom** unless S(α,β) applied. Providers must label which convention they use.
- Concrete has no standard TSL; use `H_in_H2O` on H as a documented approximation.

---

## 5. Data Sources File (`data_sources.yaml`)

```yaml
providers:
  - name: endf8
    type: openmc_hdf5                 # registered key -> provider class
    energy_range: [1.0e-5, 2.0e7]     # eV, [emin, emax)
    params:
      cross_sections_xml: /data/endfb-viii.0-hdf5/cross_sections.xml
      temperature_interp: nearest
  - name: jendl_he
    type: openmc_hdf5                 # JENDL/HE-2007 processed by scripts/process_jendl_he.py
    energy_range: [2.0e7, 1.0e9]
    params:
      cross_sections_xml: /data/jendl-he2007-hdf5/cross_sections.xml

options:
  allow_free_gas_fallback: false
  boundary_blend: none                # v1: only "none" (hard switch at boundary) supported
  missing_nuclide_data: error         # or drop: renormalize natural elements / drop the rest in that provider's range
```

- `type` is a **registered short name**, not a Python import path (only registered classes can be constructed).
- Composite coverage must span the requested energy range with **no gaps** and **no overlaps** (both are errors in v1). Ranges are half-open `[emin, emax)` so adjacent providers share a boundary value without overlapping.
- At a library boundary (e.g. 20 MeV) the switch is hard; the discontinuity is logged and recorded in output metadata.

### Recommended libraries
| Range | Library | Access |
|---|---|---|
| 1e-5 eV – 20 MeV | ENDF/B-VIII.0 (+ TSL) | OpenMC HDF5 |
| 20 MeV – 200 MeV | TENDL / LA150 | OpenMC HDF5 / ACE |
| 20 MeV – 1 GeV (to 3 GeV) | JENDL/HE-2007 | ENDF-6 only → NJOY (`IncidentNeutron.from_njoy`) → OpenMC HDF5 (`scripts/process_jendl_he.py`) |

---

## 6. Provider Architecture

```python
class Reaction(str, Enum):
    TOTAL = "total"          # MT1
    ELASTIC = "elastic"      # MT2
    NONELASTIC = "nonelastic"# MT3
    INELASTIC = "inelastic"  # MT4
    CAPTURE = "capture"      # MT102 (n,gamma)
    ABSORPTION = "absorption"# MT101 (disappearance) — NOT the same as capture

class CrossSectionProvider(ABC):
    def __init__(self, name, energy_range, **params): ...
    @abstractmethod
    def has(self, key: str) -> bool: ...                 # nuclide or element
    @abstractmethod
    def supported_reactions(self) -> set[Reaction]: ...
    @abstractmethod
    def micro(self, key, reaction, energy, temperature=293.6, tsl=None) -> np.ndarray: ...  # barns
    def metadata(self) -> dict: ...                      # library, version, files

    # Transfer data for §7.4 (optional; default raises NotImplementedError → error, or 2/(3A) fallback for mu_bar only)
    def mu_bar(self, key, energy) -> np.ndarray: ...                     # elastic mean lab cosine
    def neutron_reactions(self, key) -> list[int]: ...                   # MTs with an outgoing neutron
    def neutron_emission(self, key, mt) -> "EmissionData": ...           # yield ν(E), distributions + frame, Q, AWR
    def thermal_data(self, key, tsl, temperature) -> "ThermalData": ...  # S(α,β) or free-gas parameters

@register("openmc_hdf5")  class OpenMCHDF5Provider(CrossSectionProvider): ...
# (no ACE provider: high-energy libraries are processed to OpenMC HDF5, §11 step 8)
# later: periodictable (thermal sanity checks), NCrystal

class CompositeProvider:
    # routes each energy point to the provider covering it; check_coverage(emin, emax)
```

- **Lazy load + cache** nuclide data (`functools.lru_cache`).
- Each provider maps `Reaction` → MT numbers internally.
- Above ~20 MeV, high-energy files lump most channels into MT5; providers report MT3 (nonelastic) and the MT5 neutron products, not MT101.
- Elemental vs isotopic: `Material.atom_densities(provider)` asks `provider.has()` whether to expand an element.

---

## 7. `xsgen` CLI and Output

```bash
python -m xsgen materials.yaml --sources data_sources.yaml \
    --emin 1e-5 --emax 1e9 --groups 100 --out xs_out/ [--materials water concrete_ordinary]
```

Produces `xs_out/<material_name>.h5` (HDF5 via `h5py`):

| Dataset | Shape | Units | Meaning |
|---|---|---|---|
| `group_edges` | G+1 | eV | Group boundaries (ascending; group index 0 = lowest energy) |
| `sigma_t` | G | 1/cm | Total macroscopic (uncorrected) |
| `sigma_tr` | G | 1/cm | Transport-corrected total: Σ_t − Σ_s1, capped at the in-group production above 20 MeV (see §7.2) |
| `mu_bar` | G | — | Production-weighted mean lab cosine: Σ_s1,g / νΣ_s,g (`units` = "1") |
| `sigma_s` | G | 1/cm | Reaction-count scattering out of group: elastic + every neutron-emitting reaction (= row sum of `scatter_matrix`) |
| `sigma_a` | G | 1/cm | Σ_t − Σ_s: reactions with **no** outgoing neutron (capture, (n,p), (n,α)…; ≈ MT101 below 20 MeV) |
| `scatter_matrix` | G×G | 1/cm | P0 reaction-count transfer Σ_s(g→g′), all neutron-emitting reactions |
| `nu_scatter_matrix` | G×G | 1/cm | P0 neutron **production** matrix: each reaction weighted by its neutron yield ν(E); row sums may exceed `sigma_s` |
| `nu_scatter_matrix_tc` | G×G | 1/cm | `nu_scatter_matrix` with transport correction on the diagonal: νΣ_s(g→g) − Σ_s1,g (may be negative, §7.2) |
| `sigma_elastic` | G | 1/cm | MT2, or bound thermal scattering (elastic + inelastic) where a TSL applies; `sigma_t` = `sigma_elastic` + `sigma_nonelastic` |
| `sigma_capture` | G | 1/cm | (n,γ) MT102, for capture-gamma/activation |
| `sigma_nonelastic` | G | 1/cm | MT3 |
| `nuclide_densities` | table | atoms/b·cm | Expanded N_i used, per provider energy range |

Matrix index convention: `M[g, g′]` = transfer **from** group g **to** group g′, with the same ascending group order as `group_edges` (attribute `group_order = "ascending"`).

`sigma_a` is well defined here because every neutron-emitting reaction is in the matrix. The solver uses Σ_t (or Σ_tr) for collisions and `nu_scatter_matrix` (or `nu_scatter_matrix_tc`) for the scattering source. The production matrix does **not** conserve particles ((n,2n) etc.); this is fine for a subcritical fixed-source problem.

Attributes: material name, density, temperature (requested + used), TSL used (or "free gas"), weighting spectrum, group structure, scattering order (`P0`) and correction (`transport_corrected`), library boundaries, provider metadata, input-file SHA-256, code version, timestamp.

### 7.1 Group collapse and the weighting spectrum

The solver needs one cross section per energy group. The correct group value preserves the **reaction rate**, which depends on the flux shape inside the group:

$$\Sigma_g = \frac{\int_g \Sigma(E)\,\phi(E)\,dE}{\int_g \phi(E)\,dE}$$

φ(E) is what the solver is trying to find, so we substitute an assumed shape $w(E)$, the **weighting spectrum**. A wrong $w(E)$ biases group constants most in wide groups and groups containing resonances (where the real flux dips, i.e. self-shielding). Absorbers (¹⁰B, activation impurities) are the most sensitive.

- Integrate on the **union of the nuclides' native energy grids** (plus group edges and library boundaries) using the library's lin-lin interpolation, so resolved resonances are captured exactly rather than sampled. A fixed fine log grid would alias narrow resonances (Fe, Na, Al, Co-59 at 132 eV, Eu). Each weighting supplies a closed-form integral of (linear σ) × w per grid interval, so the collapse is exact for lin-lin data. `--points-per-group` (default 20) adds log-spaced points to bound the error for the few non-linear pieces (coherent-elastic Bragg tails).
- Weighting options (config key `weighting`):
  | Value | Shape | v1? |
  |---|---|---|
  | `1/E` (**default**) | φ ∝ 1/E; realistic in the epithermal slowing-down region | Yes |
  | `flat` | constant; for testing | Yes |
  | `file` | user-supplied tabulated φ(E), two columns (E [eV], φ), lin-lin (e.g. solver output for recollapse) | Yes |
  | `maxwell_1/E_source` | Maxwellian → 1/E → source shape (NJOY-style composite) | Later |
- Planned improvement: run the solver, feed each layer's flux back via `file`, recollapse.
- **Self-shielding is not modeled** beyond what the weighting provides; fine groups mitigate this. Infinitely-dilute group values overstate the total cross section in iron's resonance region (e.g. the 24 keV window), i.e. overstate attenuation in steel.

### 7.2 Scattering order and transport correction

v1 produces a **P0** (isotropic-in-lab) production matrix. Above ~1 MeV real scattering is strongly forward-peaked, so a pure P0 matrix **overestimates attenuation**. To compensate, v1 applies a **transport correction** using the first (P1) moment of the same transfer kernel:

$$\Sigma_{s1,g} = \sum_{g'} \nu\Sigma_{s1}(g\to g'), \qquad \Sigma_{tr,g} = \Sigma_{t,g} - \Sigma_{s1,g}$$

with the diagonal of `nu_scatter_matrix_tc` reduced by the same Σ_s1,g. The P1 moment is accumulated in the transfer engine (§7.4) by weighting each outgoing (E′, μ_lab) contribution with μ_lab, so it uses the **library angular distributions** for every reaction (elastic dominates; most inelastic/continuum emission is near-isotropic).

For elastic scattering the lab cosine for CM cosine μ_cm and target mass ratio A is

$$\mu_{lab} = \frac{1 + A\mu_{cm}}{\sqrt{A^2 + 2A\mu_{cm} + 1}}$$

(the isotropic-CM approximation badly underestimates forward peaking at high energy and can make attenuation lengths in concrete far too short).

**Fallback:** if a nuclide has no elastic angular data, use isotropic CM (μ̄_lab = 2/(3A)), log a warning, and list the nuclide in `mu_bar_fallback_nuclides`. Missing distributions for any **other** neutron-emitting reaction are an error.

**Negative diagonals:** with ~7 groups/decade, hydrogenous materials have μ̄ ≈ 2/3 but only ~15–30 % of scatters stay in-group, so the corrected diagonal goes negative. This is standard and allowed; the affected groups are listed in attribute `negative_tc_diagonal_groups`.

**Cap above 20 MeV:** above 20 MeV a collision can emit several forward-going neutrons, mostly into lower groups, and μ̄·νΣ_s approaches or exceeds Σ_t (Σ_tr → 0 or < 0 in concrete above ~500 MeV). Subtracting that from the source group's diagonal is wrong bookkeeping: only neutrons that stay in the group can be treated as "not scattered". Above `transport_correction_cap_eV` = 20 MeV the correction is therefore $\min(\Sigma_{s1,g},\ \nu\Sigma_s(g\to g))$; the capped groups are listed in `tc_capped_groups`. Below 20 MeV the full correction is kept (capping there would undo most of the correction for hydrogen, whose scatters mostly leave the group). Measured with the quick check (§14): concrete λ = 111 g/cm² vs NCRP 117. A P_L treatment (§13) remains the rigorous alternative.

Both corrected and uncorrected quantities are written so the solver can choose (diffusion: $D_g = 1/(3\Sigma_{tr,g})$; S_N: use `sigma_tr` + `nu_scatter_matrix_tc`).

### 7.3 Group structure

- Default: **100 log-uniform groups** from `--emin` to `--emax`. Over 1e-5 eV – 1 GeV (14 decades) that is ~7 groups/decade, giving ~30 groups below 0.5 eV, adequate for thermal flux and later activation.
- Custom edges can be read from a file (`--group-edges edges.txt`) to refine resonance regions or match a standard structure.
- **Library boundaries are always group edges.** If a provider boundary (e.g. 20 MeV) is not already an edge, the nearest edge is moved onto it (logged), so no group mixes two libraries.

### 7.4 Transfer matrices (route A: deterministic, from library distributions)

Every neutron-emitting reaction goes into the matrix; only reactions with no outgoing neutron contribute to `sigma_a`. Implemented in the `transfer/` package and verified against OpenMC MGXS (§7.5).

For reaction r of nuclide i, with outgoing-neutron distribution $p_r(E\to E',\mu)$ and yield $\nu_r(E)$:

$$\nu\Sigma_{r,\ell}(g\to g') = \frac{\int_g w(E)\,N_i\,\sigma_r(E)\,\nu_r(E)\int_{g'}\!\int_{-1}^{1} P_\ell(\mu_{lab})\,p_r(E\to E',\mu)\,d\mu\,dE'\,dE}{\int_g w(E)\,dE}, \qquad \ell = 0, 1$$

The reaction-count matrix is the same with ν_r = 1. ℓ = 0 gives the matrices; ℓ = 1 gives Σ_s1 for the transport correction.

- **Incident-energy integral:** σ_r·ν_r·w is integrated exactly on the reaction's native lin-lin grid (plus group edges, weighting breakpoints, refinement points). The kernel p_r(E→g′) is smooth in E, so it is evaluated at incident nodes (group edges, 4 log points per group, the distribution's own incident energies) and interpolated linearly between nodes, never across a group edge. Distributions are interpolated between their incident energies the way OpenMC samples them (angular tables mixed linearly; laws 4/44/61 with unit-base scaling; thermal inelastic uses the nearer incident energy), so route A and route B describe the same physics.
- **Outgoing integral:** E_lab is linear in μ_cm for fixed CM energy, so group masses are exact angular-CDF differences for two-body reactions and for each CM-energy node of a continuum (Gauss–Legendre in E′_cm, split at group edges). Lab-frame tabular spectra use exact CDF differences. The P1 moment only enters through Σ_s1,g, so each kernel returns the mean lab cosine (quadrature over μ_cm).
- Outgoing energy below `emin` goes into the lowest group (logged); above the incident group is only allowed in the thermal region.

| Regime | Reactions | Library data (OpenMC / ACE law) | Method |
|---|---|---|---|
| Elastic above thermal cutoff | MT2 | f(μ_cm, E) | Two-body kinematics, target at rest: $E' = E\,\frac{A^2+2A\mu_{cm}+1}{(A+1)^2}$; quadrature over μ_cm |
| Discrete inelastic | MT51–90 | Level (law 3) + angular dist. | Two-body kinematics with Q-value |
| Continuum / multi-particle | MT91, 16, 17, 22, 28, …, 5 | Tabular (4), Maxwell/evaporation/Watt (7, 9, 11), Kalbach-Mann (44), correlated (61), N-body (66) | Lab frame: CDF binning. CM frame: quadrature → lab |
| Thermal, unbound nuclide | MT2 below cutoff | AWR, temperature | Analytic free-gas kernel (target motion at T, includes upscatter) |
| Thermal, TSL-bound nuclide | S(α,β) table | `openmc.data.ThermalScattering`: coherent elastic (Bragg edges, no energy change), incoherent elastic, incoherent inelastic (continuous or discrete-equiprobable) | Direct binning of the tabulated distributions (includes upscatter) |
| Fission | MT18–21, 38 | — | Error in v1 (no fissile materials expected) |

- **Thermal cutoff:** the TSL table's upper energy (H_in_H2O 10 eV, H_in_CH2 4.9 eV) for bound nuclides, free gas from there to 400 kT (≈10.1 eV at 293.6 K, `FREE_GAS_CUTOFF_KT` in `transfer/thermal.py`), target at rest above.
- **Total consistency with TSL:** below the TSL cutoff, σ_t = σ_TSL(E) + (σ_MT1 − σ_MT2); the tabulated MT1 is free-atom.
- **Supported laws are explicit.** An unsupported law raises an error naming nuclide, MT, and law. Before implementing laws, `tools/law_inventory.py` lists (nuclide, MT, law, frame) for every nuclide in `examples/materials.yaml` for each provider; only laws that appear are implemented.
- **Inventory result (ENDF/B-VIII.0, example materials, 27 nuclides, 625 neutron distributions):** elastic two-body (CM); law 3 level inelastic (MT51–89, 472 distributions); law 4 continuous tabular, lab (Eu151 only); law 9 evaporation, CM (O18) and lab (C12, Na23, O17); law 44 Kalbach-Mann, CM (13 nuclides); law 61 correlated, CM (Fe, Co59, Eu153) and lab (Si); law 66 N-body, CM (H2 (n,2n)). No fission. TSL: `IncoherentElasticAE` (H_in_CH2) and continuous `IncoherentInelasticAE`. Laws 5, 7, 11, 12, 67 are not needed. ENDF/B-VIII.0 has **no liquid-water O table** (only `c_O_in_D2O`, `c_O_in_H2O_solid`); water O is free gas.
- **Above 20 MeV** the same engine processes the high-energy library (JENDL/HE MT5 neutron products, law 61 in the lab; CM law 61 and laws 4/9 for MT16–91), so secondary neutrons above 20 MeV are included as far as the evaluation describes them.

Built-in self-checks (run on every material):
- Every kernel is normalized to 1e-6 and non-negative at every node (error).
- Scatter-matrix row sums equal σ_t − σ_a, where σ_a is collapsed independently from the reactions without an outgoing neutron, to 1e-4 relative (error). The residual (≤ ~5e-5, from non-lin-lin thermal cross sections and the step at the TSL upper energy integrated on different grids) is then removed by row renormalization; the largest deviation is written as `row_sum_max_relative_deviation`.
- No upscatter from groups entirely above the thermal cutoff (error).
- Energy balance ν·Ē′ ≤ E + Q (2 % of E tolerance) is a **warning** listed in `transfer_warnings`: it fails for evaluation reasons, e.g. Fe54/56/58 and Co59 MT91 just above threshold tabulate outgoing energies far above E + Q, and O18 MT17. The engine reproduces the library (and OpenMC's sampling) rather than correcting it.
- MT5 neutron yields can be < 1 (e.g. Ca40, Fe56 below 20 MeV), so a `nu_scatter_matrix` row can be smaller than the `scatter_matrix` row. MT5 events count fully in `sigma_s`; the solver balance is unaffected because it uses Σ_t and the production matrix.

### 7.5 Verification against OpenMC MGXS (route B as reference)

Route A is verified against short OpenMC Monte Carlo runs that tally the same quantities directly. These are tests, not part of the production pipeline: `xsgen/verification.py`, `tools/mgxs_compare.py` (report, CSV per group), `tests/test_vs_openmc.py` (`pytest -m openmc`).

- **Like-for-like weighting:** an infinite-medium MC run produces its own flux spectrum, not w(E). Each run tallies a fine flux spectrum and route A is re-collapsed with it (`weighting: file`). The fine flux is tallied on 20 log bins per group **plus every point of the nuclides' native energy grids**: with only log bins, the flux dips at resonances (self-shielding in a pure medium) are unresolved and O16 σ_a disagreed by 8.5 % at 1.6–2.1 MeV; on the native grid it agrees to 1 %.
- **Setup:** infinite homogeneous medium (reflective box), fixed point source 50 % 14 MeV + 50 % Watt fission spectrum, library ≤ 20 MeV, 100 groups. Tallies (no `openmc.mgxs`, so the estimators are explicit): tracklength flux/total/absorption/scatter; analog scatter and nu-scatter with a P1 Legendre filter (row sums, Σ_s1); analog group-to-group P0 matrices; fine flux.
- **Test cases** (pure moderators get 0.1 % ¹⁰B so histories end at thermal energies):
  | Case | Exercises |
  |---|---|
  | `h1_free_gas`, `water` (H_in_H2O) | Free-gas and S(α,β) kernels, upscatter, elastic kinematics |
  | `o16`, `c12` | Elastic angular data, discrete levels, laws 9/44 |
  | `fe` (natural) | Discrete + continuum (law 61) inelastic, (n,2n) multiplicity |
  | `concrete_ordinary` | Full assembly, TSL approximation, impurities |
- **Pass criteria:** compared where the MC relative standard error is < 2 %: σ_t, σ_a, σ_s, νΣ_s row sums within 3 % or 3σ; Σ_s1 within 3 % of νΣ_s or 3σ. P0 matrix elements carrying ≥ 5 % of their row with MC error < 5 %: ≥ 97 % within 5 % or 3σ.
- **Result (1M histories per case, ENDF/B-VIII.0):** all six cases pass; worst group differences 0.2–1.5 %; ≥ 99 % of matrix elements within 5 %/3σ. Three engine issues were found this way and fixed: (1) kernels interpolated linearly between too few incident nodes smeared narrow kinematic bands crossing group edges (Fe elastic/levels, up to 54 % element errors) → adaptive bisection of incident intervals (`NODE_TOLERANCE`); (2) OpenMC adjusts the thermal-inelastic outgoing energies of the nearer tabulated incident energy E_l to the actual E (scale E′ < E_l/2 by 2E/E_l − 1, shift the rest by E − E_l) → mirrored in `IncoherentInelasticKernel`; (3) per-nuclide matrices were cached under the weighting's description rather than its data → `Weighting.cache_key()`.

---

## 8. Suggested Package Layout

```
xsgen/
  __init__.py
  __main__.py          # CLI (argparse)
  materials.py         # Material model, loading, validation, atom_densities()
  tsl.py               # TSL enum, registry
  reactions.py         # Reaction enum
  providers/
    base.py            # ABC, registry/@register, build_provider
    composite.py
    openmc_hdf5.py
  groups.py            # union grids, collapse, weighting
  transfer/            # §7.4 route A
    kinematics.py      # two-body elastic/level kinematics, CM→lab
    laws.py            # outgoing-energy laws (3, 4, 7, 9, 11, 44, 61, 66 as needed)
    thermal.py         # free-gas and S(α,β) kernels
    matrix.py          # assemble P0/P1 reaction-count and production matrices, self-checks
  output.py            # HDF5 writer + metadata
tools/
  law_inventory.py     # which (nuclide, MT, law, frame) the example materials need
tests/
  test_materials.py    # conversions, validation errors
  test_tsl.py
  test_composite.py    # coverage gaps/overlaps, routing
  test_collapse.py     # constant sigma -> constant group value, etc.
  test_kinematics.py   # analytic cases: H1 elastic uniform E′ in [0,E], μ̄_lab = 2/(3A), level thresholds
  test_transfer.py     # row-sum normalization, no spurious upscatter, energy balance
  test_vs_openmc.py    # §7.5 route-B comparison (@pytest.mark.openmc)
  test_regression.py   # water at 0.0253 eV vs reference values
examples/
  materials.yaml
  data_sources.yaml
benchmarks/
  openmc_mgxs_reference.py  # §7.5 reference runs (writes reference HDF5 used by test_vs_openmc)
  quick_check.py            # §14 attenuation-length + sanity checks
```

Dependencies: `numpy`, `h5py`, `pydantic`, `ruamel.yaml` (or `PyYAML`), `openmc` (for `openmc.data`). Optional: `periodictable`, `NCrystal`.

---

## 9. Known Limitations / Decisions to Confirm with Physicist

The build proceeds on the v1 assumptions in §10. These items are open for the physicist to confirm or override; each maps to a config option or a single function, so changes are small.

1. **Transfer kernel (decided: route A, §7.4).** All neutron-emitting reactions, with energy/angle from library distributions; free-gas or S(α,β) thermal kernel. Verified against OpenMC MGXS (§7.5).
2. **Secondary neutrons only as good as the library.** Above 20 MeV they come from the high-energy evaluation's MT5 neutron products; no in-house cascade model. Deep-penetration fluence at 100 MeV–1 GeV is therefore limited by JENDL/HE data quality. Decided: `options.missing_nuclide_data` — `error` (default) stops the run; `drop` renormalizes natural elements over the isotopes the high-energy library has and drops the rest above 20 MeV, recorded in the output. (Co59 is in JENDL/HE; Eu is not.)
3. **Transport correction is P1-level only.** A single transport-corrected P0 matrix is an approximation for very forward-peaked scattering. The engine already computes the P1 moment; writing full P1+ Legendre matrices is a small extension if the solver can use them. Negative corrected diagonals are allowed (§7.2) — confirm the solver tolerates them.
4. **Solver interface**: solver uses Σ_t/Σ_tr with `nu_scatter_matrix(_tc)`, and must accept a non-conserving production matrix. Confirm group order (ascending, index 0 = lowest energy) and `M[from, to]` indexing match the solver. **Confirmed by neutron-sim** (`neutron_sim/`, `features/neutron-sim.md`): ascending groups, `M[from, to]`, negative TC diagonals and the non-conserving production matrix are handled. Its OpenMC comparison shows item 3 matters: diagonal TC is off by up to +46 % in currents through 30 cm water (Watt source).
5. **Weighting spectrum** (1/E default) and **group structure** (100 log-uniform).
6. **Library boundary at 20 MeV**: hard switch, logged.
7. **Impurity values** in concrete/steel (Eu, Co, etc.) are placeholders; use measured values when available.
8. **Validation**: results must be compared against Monte Carlo (PHITS/MCNP/FLUKA) or NCRP 144 attenuation lengths before use for safety decisions. Simple exponential attenuation with Σ_t is not acceptable for neutrons.

---

## 10. v1 Assumptions (build to these)

Each assumption must be implemented as a **config option or isolated function** and recorded in the output file attributes.

| # | Assumption | Where | How to change later |
|---|---|---|---|
| A1 | Weighting spectrum = 1/E | `groups.py`, config `weighting` | `flat`, `file`, later composite |
| A2 | 100 log-uniform groups | CLI `--groups`, `--group-edges` | Custom edges file |
| A3 | P0 production matrix from library distributions for all neutron-emitting reactions; free-gas / S(α,β) thermal kernel below cutoff | `transfer/` | P1+ matrices |
| A4 | Transport correction from the P1 moment of the same kernel; elastic 2/(3A) fallback (logged); negative diagonals allowed | `transfer/matrix.py` | P1+ matrices |
| A5 | Impurities: ppm by weight, main composition scaled by (1 − Σw_imp) | `materials.py` | Single function |
| A6 | `sigma_a` = Σ_t − Σ_s (reactions with no outgoing neutron) | `output.py` | — |
| A7 | Secondary neutrons only as described by the evaluated library (MT5 above 20 MeV); no cascade model | `transfer/` | Add model/other library |
| A8 | Provider ranges: gaps and overlaps are errors; hard switch at boundaries; boundaries are group edges | `providers/composite.py`, `groups.py` | Add blending option |
| A9 | Free gas unless TSL specified; missing TSL = error unless `allow_free_gas_fallback` | `tsl.py`, providers | Config flag |
| A10 | Temperature 293.6 K default; nearest tabulated temperature used and logged | providers | Interpolation option |
| A11 | Group collapse on the union of native energy grids (no fixed fine grid); infinitely dilute (no self-shielding) | `groups.py` | Bondarenko factors |

## 11. Implementation Order

1. `materials.py` + validation + `atom_densities()` with unit tests (no nuclear data needed).
2. `reactions.py`, `tsl.py`.
3. Provider base, registry, `OpenMCHDF5Provider`, `CompositeProvider` with coverage checks.
4. Group collapse + HDF5 writer → end-to-end cross sections (no matrices yet) for ≤20 MeV.
5. `tools/law_inventory.py` → fix the list of laws to implement.
6. Transfer engine (§7.4), in this order, each with analytic unit tests: elastic (target at rest) + P1 → discrete inelastic → continuum laws + multiplicity → free-gas kernel → S(α,β) kernel.
7. OpenMC MGXS reference runs and `test_vs_openmc.py` (§7.5) for the ≤20 MeV cases.
8. ✅ JENDL/HE-2007 → extend cross sections and transfer matrices to 1 GeV. Done without an ACE provider: the ENDF-6 files are processed by NJOY to OpenMC HDF5 (`scripts/process_jendl_he.py`; H1's LAW 7 MT201 neutrons converted to lab law 61 on MT5) and read by a second `openmc_hdf5` provider (`examples/data_sources_1gev.yaml`). The law inventory above 20 MeV needs no new laws (elastic, 3, 4, 9, 61 CM/lab). Missing nuclides (H2, O17, O18, B, Eu) follow `options.missing_nuclide_data` (error | drop, recorded in output and REPORT.md).
9. ✅ Regression tests and example files: golden values `tests/data/regression.json` (`tools/update_regression.py`, `tests/test_regression.py`), JENDL/HE tests (`tests/test_jendl_he.py`), `missing_nuclide_data` tests, `examples/group_edges_1gev.txt`.
10. ✅ Quick-check benchmark script (§14): `tools/quick_check.py`, reads only xsgen HDF5 output; the solver run of Check 1 is replaced by the deep-penetration (asymptotic) transport mode of the P0 transport-corrected data (see §14); first result: the uncapped transport correction failed above ~100 MeV; capped at the in-group production above 20 MeV (§7.2), concrete λ = 111 g/cm² vs NCRP 117 (§14).

## 12. Acceptance Criteria

- Running the CLI on `examples/` produces one valid HDF5 per material with all datasets and metadata.
- Invalid inputs (bad symbol, duplicate element/nuclide, unknown TSL/provider, coverage gap) raise clear errors.
- Weight↔atom conversion and N_i match hand calculations for water and B₄C.
- Water thermal (0.0253 eV) cross sections agree with OpenMC-computed reference within tolerance.
- `sigma_s` equals row sums of `scatter_matrix`; `sigma_a` = `sigma_t` − `sigma_s` ≥ 0; `sigma_tr` = `sigma_t` − `mu_bar`·(row sums of `nu_scatter_matrix`) below 20 MeV and `sigma_t` − min(that correction, in-group production) above (§7.2); all cross sections and all elements of the uncorrected matrices non-negative (only the diagonal of `nu_scatter_matrix_tc` may be negative).
- Transfer self-checks (§7.4) pass for every example material.
- Route-B comparison (§7.5) passes for H1/water, O16, C12, Fe, and `concrete_ordinary` ≤ 20 MeV.
- Collapse test: a constant σ(E) gives the same constant group values for any weighting.
- Impurity test: adding 10 ppm Co to a material gives Co weight fraction 1.0e-5 and total fraction 1.
- Every v1 assumption (§10) appears in the output file attributes.
- μ̄ test: for H-1 at low energy, $\bar\mu_{lab}$ ≈ 2/3; for heavy nuclides at thermal energy, ≈ 0; for O-16 at 100 MeV, clearly > 2/(3A) (forward-peaked).
- The quick-check script (§14) runs and reports an attenuation length.

---

## 13. Roadmap (after v1)

Secondary neutrons are handled in v1 by route A (§7.4). Remaining planned improvements:

| Item | Notes |
|---|---|
| P1+ Legendre matrices | Engine already integrates over μ_lab; add higher moments if the solver supports them |
| Self-shielding (Bondarenko factors) | Mainly iron/steel resonance region |
| Flux recollapse loop | Feed each layer's solver flux back via `weighting: file` |
| `openmc_mgxs` as an optional production route | Already built as the §7.5 reference; could be exposed as a `transfer_method` option |
| NJOY2016 GROUPR | Alternative deterministic reference if needed |

---

## 14. Quick-Check Benchmark (run before trusting any results)

Goal: measure how far v1 is from reality on a case with a known answer. Script: `tools/quick_check.py` (usage and method: `xsgen/README.md` §14).

**As implemented (no solver needed):** Checks 1 and 2 use the asymptotic attenuation length that a 1D transport solver with these data would reach deep in an infinite homogeneous medium: the discrete spatial mode $\phi_g(x,\mu)=\psi_g(\mu)e^{-\kappa x}$ with isotropic transport-corrected scattering ($\Sigma_g$ = `sigma_tr`, $S$ = `nu_scatter_matrix_tc`), i.e. the root $\kappa$ of $s(\kappa)=0$, $s$ = dominant eigenvalue of $S^T - \mathrm{diag}(\kappa/\operatorname{artanh}(\kappa/\Sigma_g))$, using only the groups at or below the source group. This is the limit of steps 2–4 of Check 1 (fit beyond ~100 cm); fluence and dose lengths are equal in this mode, so no ICRP 116 coefficients are needed. A run of the real solver on the same case (steps 2–4 as written) remains useful to check the solver itself and the build-up region. Brackets reported with it: isotropic P0 without correction (λ too short) and straight-ahead above 20 MeV (λ too long). Note the error factor as defined below equals reference/v1 fluence (< 1: v1 overestimates the deep fluence).

**First result (2026-12-11, `concrete_ordinary`, `examples/data_sources_1gev.yaml`, `examples/group_edges_1gev.txt`, 112 groups):**

| source | P0 transport-corrected (v1) | P0 uncorrected | straight-ahead ≥ 20 MeV |
|---|---|---|---|
| 100 MeV | 210 g/cm² (1.8×) | 51 | 98 |
| 200 MeV | 358 g/cm² (3.1×, uncollided-limited) | 69 | 111 |
| 500 MeV | 5900 g/cm² (uncollided-limited) | 72 | 111 |
| 1 GeV | undefined: σ_tr < 0 in groups 110–111 | 72 | 111 |

The library data are consistent with NCRP 144 (straight-ahead 111 vs 117 g/cm²), but the P0 transport correction fails above ~100 MeV: with several neutrons per collision, μ̄·νΣ_s approaches or exceeds σ_t, σ_tr → 0 or < 0, and the deep fluence is overestimated by orders of magnitude at 2–3 m (error factor 0.07 at 2 m for 200 MeV). High-energy groups need a different angular treatment (P1+ matrices, §13, or a correction limited to elastic scattering) before v1 can be trusted above ~100 MeV.

**After capping the correction at the in-group production above 20 MeV (§7.2), same data:** v1 λ = 98 g/cm² at 100 MeV (0.84×) and 111 g/cm² at 200 MeV, 500 MeV and 1 GeV (0.95×; error factor 1.12 / 1.25 / 1.40 at 1 / 2 / 3 m, i.e. v1 underestimates the deep fluence by up to 40 % at 3 m). Above 20 MeV the capped diagonal is zero, so the deep mode equals the straight-ahead result of the in-group part. Water with a 2 MeV source on the same 112-group structure: 9.33 cm vs 9.71 cm from the removal cross section (0.96×; 0.81× on 100 log-uniform groups to 20 MeV, so Check 2 is sensitive to the group structure).

### Check 1 — High-energy attenuation length in concrete (main check)

Reference: NCRP Report 144 equilibrium attenuation length for high-energy neutrons in ordinary concrete, **λ ≈ 117 g/cm²** (≈ 51 cm at 2.3 g/cm³).

1. Generate xs for `concrete_ordinary` with v1.
2. In the 1D solver, model a thick concrete sphere/slab (e.g. 0–400 cm) with a monoenergetic source in the top groups (e.g. 200 MeV, then 1 GeV).
3. Tally total fluence (and dose using ICRP 116 coefficients) vs depth.
4. Fit $\phi(x) \propto e^{-\rho x/\lambda}$ over the deep region (skip the first ~100 cm where the spectrum is still building up). For a sphere, fit $r^2\phi(r)$.
5. Compare λ_v1 to 117 g/cm². Report ratio and the implied error at 1, 2, 3 m:
   $$\text{error factor}(x) = \exp\!\left[\rho x\left(\frac{1}{\lambda_{v1}} - \frac{1}{117}\right)\right]$$

Secondary neutrons are now included from the library, so λ_v1 should be much closer to 117 g/cm². Remaining differences point to the P0 + transport-correction approximation, high-energy library data quality/coverage (A7), or the hard 20 MeV switch.

### Check 2 — Low-energy sanity check

Source ~2 MeV (fission-like) in polyethylene or water (0–50 cm). Compare fluence vs depth against an OpenMC run of the same geometry (or published removal-cross-section values). Implemented: asymptotic λ for a 2 MeV source vs the fission-spectrum removal cross section (water 0.103 cm⁻¹ built in, others via `--low-ref`) — indicative only; the OpenMC comparison is not automated. Expect agreement within ~10–30%; larger differences point to a bug rather than physics simplification.

### Check 3 — Proper benchmark (when time allows)

Same spherical multi-shell geometry and source in **OpenMC** (≤ library range) or **PHITS/FLUKA** (full 1 GeV with cascade). Compare, per layer and per energy band (thermal, epithermal, fast, > 20 MeV):
- outward fluence at each layer surface
- average flux in each layer

This gives the error map that sets priorities for the §13 roadmap.

### Reporting
The script writes a short table/CSV: case, λ or fluence ratio (v1/reference), and error factor at each depth (`--md`, `--csv`; the Markdown lists the files' `input_sha256`). Keep results under version control alongside the xs files' input hash.
