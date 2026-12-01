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
