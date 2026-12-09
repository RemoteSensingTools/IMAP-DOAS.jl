# IMAP-DOAS.jl

IMAP-DOAS fits gas absorption and solar-induced fluorescence to measured spectra on CPUs and NVIDIA GPUs. A TOML recipe defines the science, and a run file selects observations and execution settings. The Julia package name is `IMAPDOAS`.

Build a model in Julia by composing typed windows, states and spectroscopy, or load the same model from TOML. The [executable quickstart](docs/src/index.md) fits a CO₂ column both ways.

**[Get started](docs/src/index.md)** with a bundled two-layer CO₂ retrieval. The [source map](docs/source-map.md) follows one sounding through the model. The [contributor guide](AGENTS.md) explains how to verify a change.

| I want to… | Start here |
|---|---|
| Inspect a fit in MATLAB | [MATLAB walkthrough](docs/src/matlab.md) |
| Process native OCO L1B and meteorology | [Three-band OCO run](examples/oco2/native/README.md) |
| Run the historical OCO preprocessor and compare with official IDP | [Four-window recipe and timings](examples/oco2/legacy/four_window.md) · [Full-orbit validation](examples/oco2/legacy/ratio_validation.md) |
| Reproduce a mechanistic SIF or gas retrieval | [OCO-2 golden spectra](examples/oco2/README.md) · [MethaneSAT gas columns](examples/methanesat/README.md) |
| Detect potassium emission and fit its intrinsic width | [OCO D1 detection recipe](examples/oco2/potassium_detection.toml) · [Washington fire and spike controls](docs/oco-sif-validation.md#fire-products) |
| Compare column, layered, and EOF gas-profile fits | [Runnable comparison](examples/spectroscopy/compare_profiles.jl) · [Profile priors and comparison metrics](docs/src/profiles.md) |
| Fit a ground-based direct-Sun spectrum | [TCCON Park Falls example](examples/tccon/README.md) |
| Fit calibrated GOSAT P and S polarization spectra | [Five measured ACOS A-band soundings](examples/gosat/README.md) |
| Define a new window or use an in-memory observation | [TOML recipes](docs/src/recipes.md) · [Spectral data interface](docs/scene.md) |
| Write compact columnar products (netCDF, Zarr) and archive them | [Products: declared schema, readers, archive workflow](docs/src/products.md) |
| Interpret the model, residuals and uncertainties | [Retrieval guide](docs/src/retrieval.md) · [Red-window validation](docs/red-window-study.md) |

The [manual](docs/src/index.md) includes an executable quickstart and the Julia API. The [implementation plan](docs/implementation-plan.md) tracks historical preprocessor and mission-product parity. Before changing code, read [how to check a change](AGENTS.md#how-to-check-a-change): `Pkg.test()` runs the default suite and `Pkg.test(test_args=["extended"])` adds the Float32 repeats of the large retrieval families.
