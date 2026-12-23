# IMAP-DOAS.jl

How much CO₂ lies along the light path? Can a small amount of fluorescence explain why a solar absorption line looks shallower than expected? IMAP-DOAS fits gas abundances and emission to spectra on CPUs and NVIDIA GPUs.

![Fitted OCO-2 spectrum and the measured minus modeled radiance](assets/w758.png)

This [measured spectrum](fluorescence.md) comes from OCO-2. The fit follows the absorption lines closely. The residual below it shows the much smaller differences that remain at each wavelength.

## Install and run

With Julia 1.12, run these commands in a terminal. Julia installs the dependencies. All three tutorials use the CPU and include their inputs.

```sh
git clone https://github.com/RemoteSensingTools/IMAP-DOAS.jl.git
cd IMAP-DOAS.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. bin/imap-doas run examples/spectroscopy/run.toml
julia --project=. examples/spectroscopy/check_fit.jl
```

The [reader](../../examples/spectroscopy/check_fit.jl) checks `examples/spectroscopy/result.nc` and prints **1.04 ± 0.00027**. The first fit recovers 4 % more CO₂ than the reference profile. [Read the result](co2.md) in Julia or [plot it in MATLAB](matlab.md).

Runs preserve existing files. If you have already run an example, reuse its output or move it aside before rerunning.

## Choose a scientific question

| Question | What to check |
|---|---|
| [Can I recover a known CO₂ column?](co2.md) | Compare the retrieved scale with the input and inspect the residual. |
| [How much fluorescence does OCO-2 see?](fluorescence.md) | Convert the fit to radiance and apply the quality flags. |
| [Can I separate two overlapping gases?](two-gases.md) | Interpret error correlations and the averaging kernel. |

A [recipe](recipes.md) defines the physical model, spectral windows and priors. A run file selects the observations, precision, backend and output. Paths in each file are relative to that file. To change the model interactively, [build the same fit in Julia](model.md).

## Use your own observations

- Follow the [retrieval guide](retrieval.md) for the forward model, state vector and uncertainty calculation.
- Read [known limits and biases](limits.md) before you interpret fluorescence or reflector pressure.
- See [recipes](recipes.md) to choose a window, parameter or solar source.
- Use the [native OCO example](../../examples/oco2/native/README.md) to process L1B radiances with matched meteorology.
- Fit the two [GOSAT polarizations](../../examples/gosat/README.md) or a [TCCON direct-sun spectrum](../../examples/tccon/README.md) from Park Falls.
- Compare a column multiplier, correlated pressure layers and reduced EOFs in the [profile guide](profiles.md).
- Trace a parameter’s center and uncertainty in the [prior guide](priors.md).
- Use the [Julia API](api.md) to prepare in-memory spectra or integrate a retrieval into an existing workflow.

## Reproduce the figures

From the checkout root, after running the CO₂ example above, use Julia and Python with Matplotlib, NumPy and netCDF4. Install tomli for Python versions before 3.11.

```sh
julia --project=. bin/imap-doas run examples/oco2/run.toml
julia --project=. examples/spectroscopy/two_gases.jl gases.toml
python docs/figures.py gases.toml
```

The [plotting script](../figures.py) writes the figures in `docs/src/assets`. The spectral plots use only active channels and reconstruct the observation as the fitted radiance plus the stored residual.
