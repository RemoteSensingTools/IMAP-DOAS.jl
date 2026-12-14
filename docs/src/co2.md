# Recover a known CO₂ column

Start with a spectrum whose answer is known. The [synthetic observation](../../examples/spectroscopy/two_layers.h5) has two atmospheric layers. Both CO₂ abundances were multiplied by 1.04. The retrieval starts with a prior of 1.00 ± 0.40 and estimates one shared multiplier, a continuum level and a slope.

## Run the fit

After [installation](index.md), run these commands from the checkout root. Skip the second command if you already ran it during installation.

```sh
julia --project=. bin/imap-doas inspect examples/spectroscopy/recipe.toml
julia --project=. bin/imap-doas run examples/spectroscopy/run.toml
```

The [recipe](../../examples/spectroscopy/recipe.toml) names the fitted parameter `co2_scale`. The [run file](../../examples/spectroscopy/run.toml) retains the spectra. Start Julia with `julia --project=.` and read the first sounding.

```julia
using IMAPDOAS
file = "examples/spectroscopy/result.nc"
fit = read_fit(IMAPDOAS.RetrievalIO.CDF5(), file, 1, "co2")
@assert fit.accepted
i = only(findall(==("co2_scale"), fit.names))
@show fit.state[i] fit.posterior_sigma[i]
```

Expect **1.04000 ± 0.00027**. This unitless ratio scales the entire reference profile. It cannot tell you which layer changed. The formal 1σ uncertainty reflects the specified noise and prior.

![Two synthetic absorption lines with measured minus fitted radiance below 2 × 10⁻⁹](assets/co2.png)

## Interpret the residual

The observation was generated without added noise. The residual, observation minus model, stays below 2 × 10⁻⁹ in magnitude. A tiny reduced χ² is expected here. This experiment checks that the retrieval recovers the injected value. It cannot establish the accuracy of real spectroscopy or calibration.

To see what changes when the layers can vary independently, run the [profile comparison](profiles.md). To follow the calculation from optical depth to detector samples, [construct this fit in Julia](model.md).
