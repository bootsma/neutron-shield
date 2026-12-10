# Feature: batch kernel evaluation over incident energies (optional GPU)

**Status:** proposed, not started · **Area:** `xsgen/transfer/` · **Related:** [xsgen/README.md §7](../xsgen/README.md#7-incident-energy-integration)

## Goal

Make transfer-matrix generation faster by evaluating each secondary-neutron kernel
for many incident energies in one array operation instead of one Python call per
energy. Once the arrays are large, optionally run the same code on a GPU through a
NumPy-compatible array module (CuPy).

## Why

Transfer matrices dominate the runtime. Current numbers (100 groups, ENDF/B-VIII.0,
8-core laptop, parallel over nuclides):

| Run | Wall time |
|---|---|
| 5 example materials | ~1.5 min (≈ 14 CPU-min) |
| `concrete_ordinary` alone | ~90 s |
| Single nuclides, one process: Fe56 / Al27 / Ca40 | 24 s / 15 s / 11 s |

Per-call kernel costs: elastic and level inelastic ≈ 0.3 ms, law 44/61 continuum
4–13 ms (Fe56 MT91 ≈ 13 ms), free gas ≈ 1 ms. A nuclide needs thousands of calls
(adaptive incident nodes, §7 of the README), each on small arrays (hundreds to a few
thousand numbers). Python and NumPy call overhead are a large share of this.

More groups (finer structures, 20 MeV–1 GeV in step 8) will multiply the cost.

## Current structure (what changes)

- `matrix.refine_nodes(kernel, nodes)` calls `kernel(E)` once per node and once per
  bisection midpoint, level by level.
- Kernels (`kernels.py`, `thermal.py`) take a scalar `E` and return
  `Kernel(p0[G], mu1, ebar)`.
- `kernels.cm_bin` is already vectorized over CM emission nodes at one E, and only
  evaluates edges inside each node's lab band.

## Proposed design

1. **Batched kernel interface.** Each kernel gets `evaluate(E: array[n]) ->
   (p0[n, G], mu1[n], ebar[n])`; the scalar `__call__` stays as a thin wrapper (keeps
   the analytic tests valid).
2. **Batch the refinement.** `refine_nodes` evaluates all initial nodes in one call,
   then all midpoints of one bisection level in one call (≤ 11 batched calls per
   component instead of thousands of scalar calls).
3. **Vectorize per law**, in order of payoff:
   - two-body (elastic, level inelastic): E′_c, μ edge crossings and angular CDFs as
     (n, edges) arrays. Angular tables differ per E (mixing of tables i and i+1):
     group energies by bracketing table pair, or stack tables (as `StackedTabularMu`
     does for law 61);
   - continuum (laws 4/9/44/61/66): the CM-node expansion becomes (n_E × n_nodes);
     scaled-interpolation tables differ per E, so pad to a common node count;
   - free gas: already array-heavy per E; add the E dimension (n_E × n_E′ × n_u);
   - thermal S(α,β): the per-E outgoing-energy map is piecewise linear, vectorizes easily.
4. **Array-module switch (optional, after 1–3).** Route the hot loops through
   `xp = cupy if available else numpy`, e.g.

   ```python
   try:
       import cupy as cp
       xp = cp if cp.cuda.is_available() else np
   except ImportError:
       xp = np
   ```

   plus a CLI flag (`--device cpu|gpu|auto`) so results never change silently. Keep
   the data loading, collapse and checks on NumPy; move only kernel arrays.

## GPU considerations

- The kernels need **float64** (group probabilities must sum to 1 within 10⁻⁶, CDF
  differences of nearly equal numbers). The available GPU (RTX 3070 Laptop, 8 GB)
  runs float64 at 1/64 of float32 throughput, so gains are limited to large batched
  arrays and must be measured, not assumed.
- With per-energy calls (today), GPU launch and transfer latency would make it
  slower. Batching (steps 1–3) is the prerequisite and a CPU speed-up on its own.
- Workers are forked processes today; CUDA contexts do not survive `fork`. A GPU
  path needs either a single process or the `spawn` start method.
- `scipy.special.betainc` (N-body law) needs `cupyx.scipy.special` or a CPU fallback.

## Acceptance criteria

- Identical physics: all 194 default tests and the 6 OpenMC comparisons
  (`pytest -m openmc`) pass unchanged; matrices agree with the current
  implementation to ≤ 10⁻⁹ relative (same nodes) or within the adaptive tolerance.
- Measured speed-up reported for the five example materials and for Fe56 alone
  (target: ≥ 3× on CPU from batching).
- If the GPU path is added: opt-in flag, falls back to CPU when CuPy/CUDA is missing,
  the device used is recorded in `REPORT.md`, CPU and GPU results agree to 10⁻¹⁰.

## Risks / open points

- Memory: (n_E × n_nodes × n_edges) arrays for continuum laws; chunk the energy batch.
- Code complexity in `kernels.py`; keep the scalar path as the reference
  implementation for tests.
- Adaptive refinement order changes slightly when midpoints are evaluated per level;
  results must stay within tolerance, not bit-identical.
