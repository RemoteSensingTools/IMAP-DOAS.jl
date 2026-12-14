# IMAP-DOAS.jl

IMAP-DOAS fits gas absorption and solar-induced fluorescence to measured spectra on CPUs and NVIDIA GPUs. A TOML recipe defines the science, and a run file selects observations and execution settings. The Julia package name is `IMAPDOAS`.

Build a model in Julia by composing typed windows, states and spectroscopy, or load the same model from TOML. The [executable quickstart](docs/src/index.md) fits a CO₂ column both ways.

**[Get started](docs/src/index.md)** with a bundled two-layer CO₂ retrieval. The [source map](docs/source-map.md) follows one sounding through the model. The [contributor guide](AGENTS.md) explains how to verify a change.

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
| Interpret the model, residuals and uncertainties | [Retrieval guide](docs/src/retrieval.md) · [Red-window validation](docs/red-window-study.md) |

## Set up a checkout

With Julia 1.12, clone this repository and let Julia install the dependencies.

```sh
git clone https://github.com/RemoteSensingTools/IMAP-DOAS.jl.git
cd IMAP-DOAS.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. bin/imap-doas inspect examples/spectroscopy/recipe.toml
```

The last command inspects the bundled recipe. Run the [quickstart](docs/src/index.md) to recover the injected CO₂ multiplier of 1.04. For [native OCO](examples/oco2/native/README.md) or [CUDA](examples/cuda/Project.toml), instantiate the corresponding example environment to install its optional dependencies.

If you previously used sibling checkouts, an existing `Manifest.toml` may still point to those directories. To switch to automatic installation, move that manifest aside in the affected environment and run `Pkg.instantiate()` there again.

The [implementation plan](docs/implementation-plan.md) tracks historical preprocessor and mission-product parity. Before changing code, read [how to check a change](AGENTS.md#how-to-check-a-change). `Pkg.test()` runs the default suite and `Pkg.test(test_args=["extended"])` adds the Float32 repeats of the large retrieval families.
