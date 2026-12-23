# IMAP-DOAS.jl

IMAP-DOAS retrieves gas abundances and solar-induced fluorescence from measured spectra. It fits a model of atmospheric absorption, light emission and the instrument response, then reports uncertainties and how much information the spectrum provides. The same Julia model runs on CPUs and NVIDIA GPUs.

**[Read the manual](https://remotesensingtools.github.io/IMAP-DOAS.jl/)** · [Try a known CO₂ column](docs/src/co2.md) · [Fit measured OCO-2 spectra](docs/src/fluorescence.md) · [Separate overlapping gases](docs/src/two-gases.md)

![Measured OCO-2 radiance and fit above the measurement minus fit residual](docs/src/assets/w758.png)

The first [bundled OCO-2 sounding](examples/oco2/README.md) gives an apparent fluorescence of **0.914 ± 0.202 mW m⁻² sr⁻¹ nm⁻¹** in one linear polarization, near 758.7 nm (labelled 757 nm). The lower panel shows what the fit misses at each detector pixel.

## Run your first retrieval

With Julia 1.12, clone this repository and let Julia install the dependencies. No additional data or GPU is needed for the tutorials.

```sh
git clone https://github.com/RemoteSensingTools/IMAP-DOAS.jl.git
cd IMAP-DOAS.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. bin/imap-doas run examples/spectroscopy/run.toml
julia --project=. examples/spectroscopy/check_fit.jl
```

The [reader](examples/spectroscopy/check_fit.jl) prints **CO₂ scale = 1.04 ± 0.00027** and the output path. The synthetic observation has 4 % more CO₂ than the reference profile. [Inspect the residual and uncertainty](docs/src/co2.md) or [plot the result in MATLAB](docs/src/matlab.md).

Runs protect existing output. To repeat a fit, move the previous product aside or choose a new output path.

The [science recipe](examples/spectroscopy/recipe.toml) defines what to fit. The [run file](examples/spectroscopy/run.toml) selects observations, output and compute settings. To see the priors before a run, use `julia --project=. bin/imap-doas inspect examples/spectroscopy/recipe.toml`.

## Work with your own spectra

For [native OCO](examples/oco2/native/README.md) or [CUDA](examples/cuda/Project.toml), instantiate the corresponding example environment to install its optional dependencies.

| I want to… | Start here |
|---|---|
| Inspect a fit in MATLAB | [MATLAB walkthrough](docs/src/matlab.md) |
| Process native OCO L1B and meteorology | [Three-band OCO run](examples/oco2/native/README.md) |
| Run the historical OCO preprocessor and compare with official IDP | [Four-window recipe and timings](examples/oco2/legacy/four_window.md) · [Full-orbit validation](examples/oco2/legacy/ratio_validation.md) |
| Reproduce a mechanistic SIF or gas retrieval | [OCO-2 golden spectra](examples/oco2/README.md) |
| Detect potassium emission and fit its intrinsic width | [OCO D1 detection recipe](examples/oco2/potassium_detection.toml) · [Washington fire and spike controls](docs/oco-sif-validation.md#fire-products) |
| Compare column, layered, and EOF gas-profile fits | [Runnable comparison](examples/spectroscopy/compare_profiles.jl) · [Profile priors and comparison metrics](docs/src/profiles.md) |
| Fit a ground-based direct-Sun spectrum | [TCCON Park Falls example](examples/tccon/README.md) |
| Fit calibrated GOSAT P and S polarization spectra | [Five measured ACOS A-band soundings](examples/gosat/README.md) |
| Define a new window or use an in-memory observation | [TOML recipes](docs/src/recipes.md) · [Spectral data interface](docs/scene.md) |
| Write compact columnar products (netCDF, Zarr) and archive them | [Products: declared schema, readers, archive workflow](docs/src/products.md) |
| Interpret the model, residuals and uncertainties | [Known limits and biases](docs/src/limits.md) · [Retrieval guide](docs/src/retrieval.md) · [Red-window validation](docs/red-window-study.md) |

## Develop the model

[Build a fit in Julia](docs/src/model.md) with typed windows, states and spectroscopy. The [source map](docs/source-map.md) follows one sounding through the model. The [contributor guide](AGENTS.md) explains how to verify a change.

If you previously used sibling checkouts, an existing `Manifest.toml` may still point to those directories. To switch to automatic installation, move that manifest aside in the affected environment and run `Pkg.instantiate()` there again.

The [implementation plan](docs/implementation-plan.md) tracks historical preprocessor and mission-product parity. Before changing code, read [how to check a change](AGENTS.md#how-to-check-a-change). `Pkg.test()` runs the default suite and `Pkg.test(test_args=["extended"])` adds the Float32 repeats of the large retrieval families.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software. Record the Git commit and recipe with your results.

The code is available under the [MIT License](LICENSE). Copyright © 2026 California Institute of Technology. The software license does not grant rights to third-party data. See the [OCO-2 sample provenance](examples/oco2/README.md) and [preparation script](examples/oco2/prepare_golden.jl) for the measured inputs. The [CO₂ line list](examples/spectroscopy/co2_example.par) is synthetic.
