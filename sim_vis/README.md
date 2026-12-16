# sim_vis

matplotlib figures of neutron-sim inputs and results. Needs matplotlib (in the xsgen conda env;
for pip: `pip install -e ".[vis]"`).

```bash
# Inputs, before running: geometry (layers, thickness, density, weight fractions) + source spectrum
python -m sim_vis input examples/simulation.yaml -d xs_1gev        # -> examples/simulation_input.png

# All figures of a run (from its results.h5 and inputs/ copy) -> sim_out/simulation/figures/
python -m sim_vis output sim_out/simulation
```

After `pip install -e .` the command is `sim-vis` instead of `python -m sim_vis`. Options:
`-o` (output file / folder), `--format pdf|svg|png`, `--dpi`, `--show` (open windows),
`--decades N` (range of the log flux axes, default 10).

| Figure | Content |
|---|---|
| `input.png` | radius bar with the layers, legend with thickness, density and weight fractions (elements ≥ 1 %); source spectrum (bins per unit lethargy, or lines) |
| `spectra_after_layers.png` | source and N+ (neutrons crossing outward) after every layer; fluence at every layer's outer surface |
| `layer_flux.png` | volume-average flux spectrum in each layer; total average flux per layer |

Spectra are per unit lethargy (group value / ln(E_high / E_low)), so on the log energy axis the
area under a curve is proportional to the neutrons in that range. All values are per source unit;
non-positive values (negligible negative groups, see the run's REPORT.md) are not drawn on log axes.

Material compositions come from the run's `inputs/layer_materials.yaml`; for a bare simulation
YAML they are read from the xsgen files in `-d` (default `xs_out`).
