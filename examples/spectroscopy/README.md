# Two-layer CO₂ retrieval from line parameters

The recipe selects an AtmosphericAbsorption.jl line-by-line model. Each layer supplies pressure (hPa), temperature (K), dry-air column (molecules cm⁻²) and prior CO₂ dry mole fraction. The two illustrative HITRAN-format records describe synthetic lines near 1613 nm. The example retrieves a single multiplier on the two CO₂ columns plus a linear reflectance continuum.

From the package root, run the bundled sounding and inspect its fitted coordinates.

```julia
using IMAPDOAS
run = read_run("examples/spectroscopy/run.toml")
fit = only(only(retrieve(run.recipe, only(prepare(run)))).fits)
collect(zip(fit.names, fit.state))
```

The injected CO₂ multiplier is 1.04. To write a Level-2 file run `julia --project=. bin/imap-doas run examples/spectroscopy/run.toml`. The optional `prepare.jl` script regenerates the small input HDF5 from the synthetic line list.

## Measure components separately

Run `julia -t1 --project=. examples/spectroscopy/benchmark_components.jl` from the package root. It checks the detector convolution against its three known weights and the fitted scale against 1.04, then prints median CPU time and Julia heap allocation per call in both working precisions. It measures input preparation, prior assembly, detector convolution, a prepared forward evaluation and retrieval. Convolution is part of the forward evaluation, which is also part of retrieval. The example uses 161 wavelength samples and 51 detectors. Use a native OCO run to measure operational throughput.
