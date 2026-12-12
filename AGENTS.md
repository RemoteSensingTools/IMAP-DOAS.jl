# Contributing to IMAP-DOAS.jl

This guide is for changing the code. To run a retrieval, start with the [executable quickstart](docs/src/index.md). Julia imports the package as `IMAPDOAS`. A **science recipe** describes what to fit (windows, gases, emission and priors). A **run TOML** selects the observations, output file, precision and backend. Paths are relative to the TOML file that contains them.

## Follow one sounding through the code

1. `read_run` parses the run and science TOMLs. Each state declares its coordinate, bounds, prior and sequence policy.
2. `prepare` obtains the detector response, physical backgrounds and base priors. For example, the CO₂ scale multiplies a layer profile in dry-air mole fraction. Each prepared window records the recipe's `prepared_fingerprint`.
3. `retrieve` fits one scene and groups windows that share a state. `retrieve_batch` carries accepted shift posteriors between adjacent frames on the same footprint. It starts from an empty history. `retrieve_batch(run, scenes)` continues the run's `continue_from` checkpoint. Every entry first checks the fingerprint, because the scene owns its windows and priors while the recipe supplies the solver. Each fit returns its own modeled spectrum, residual, state and covariance.
4. `run_retrieval` performs these steps and writes HDF5. `explain_prior` reads the finished product by native sounding ID or one-based output index.

## Set up a development checkout

Use Julia 1.12 from the package root. This development checkout expects `AtmosphericAbsorption.jl` and `OptimalEstimationRetrievals` (checkout directory `OptimalEstimation`) in sibling directories. `Project.toml` requires AtmosphericAbsorption 0.2.1 and OptimalEstimationRetrievals 0.1.1 or later compatible releases: the batched solver, its affine offset, active bounds and line-search trial designs, and the solar and ABSCO preparation routines all come from those versions, so the code carries no fallback for older checkouts. Native OCO runs and the full test environment also use the sibling `InstrumentOperator.jl` checkout.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. bin/imap-doas inspect examples/spectroscopy/recipe.toml
```

Run the [quickstart](docs/src/index.md) before changing code. It should report a converged CO₂ multiplier close to the injected **1.04**. For OCO, start with the [native radiance-space SIF example](examples/oco2/native/README.md) or the [four-window IDP comparison](examples/oco2/legacy/four_window.md).

## Where a change belongs

The [source map](docs/source-map.md) follows one sounding through the forward model and inversion.

| To change | Start here |
|---|---|
| TOML or typed model choices | [Recipe parser](src/io/read_recipe.jl), [state kinds](src/model/state_kinds.jl), [states](src/model/state.jl), [windows](src/model/window.jl), [model assembly](src/model/assembly.jl) |
| L1B fields, Met joins, calibration, or native units | [OCO reader](ext/oco/reader.jl), [native window preparation](ext/oco/windows.jl) |
| Array dimensions, units, or input bindings | [Scene contract](docs/scene.md), [window preparation](src/model/prepare_window.jl), [providers](src/model/providers.jl) |
| Spectroscopy and vertical optical depth | [Cross sections](src/spectroscopy/cross_sections.jl), [window optics](src/spectroscopy/window_optics.jl) |
| Radiance, continuum, SIF, or derivatives | [Fine-grid radiance](src/forward_model/radiance.jl), [detector integration](src/forward_model/window_design.jl), [radiance derivatives](src/jacobians/radiance_derivatives.jl) |
| Prior center, uncertainty, or physical source | [Prior rules](src/model/priors.jl), [fixed physical inputs](src/model/physical_priors.jl), [prior audit](src/io/prior_audit.jl) |
| Inverse problem or product fields | [Retrieval](src/retrieval/retrieve.jl), [solver calls](src/retrieval/solve.jl), [fit products](src/retrieval/fit_result.jl), [product writers](src/io/writers). The numerical MAP solver belongs in OptimalEstimationRetrievals.jl. |

For a change to priors, run the bundled case first. Check the state’s units, base center, effective center and initial value before investigating the numerical solver. Run the focused checks from the package root. They exercise physical inputs, sequence history and the HDF5 audit.

```sh
julia --project=. -e 'using Test, IMAPDOAS, HDF5, LinearAlgebra; for f in ("priors", "physical_priors", "sequence_priors", "prior_audit"); include("test/$f.jl"); end'
```

To check convergence from a displaced starting point, run the two independent synthetic experiments. The first fits apparent SIF, H₂O and wavelength shift near 758 nm. The second fits two direct-sun CO₂ layers and then removes sensitivity to the upper layer.

```sh
julia --project=. -e 'include("test/truth_recovery.jl"); include("test/direct_sun_recovery.jl"); @testset "Known truth" begin check_truth_recovery(CPU()); check_direct_sun_recovery(CPU()); end'
```

For a new physical option, parse it once into a Julia type, dispatch where the physics changes and exercise it through a real recipe. Keep units and the order of operations visible. The [retrieval guide](docs/src/retrieval.md) explains the conventions to preserve.

## How to check a change

Run `taplo check` from the repository root when editing a package, recipe or run TOML. CI runs the same syntax and duplicate-key checks. To format an edited file, use `taplo fmt path/to/file.toml`. This preserves the order of windows and states in the source. Generated Julia manifests are excluded. [Taplo CLI releases](https://github.com/tamasfe/taplo/releases)

Run `julia --project=. -e 'using Pkg; Pkg.test()'` for the CPU suite, Aqua, JET, doctests, offline native-reader tests, the spectroscopy and measured-ILS provider checks and scientific replays. The default suite runs Float64 and one Float32 representative of each large retrieval family. Add the remaining Float32 repeats (analytic and retrieved Jacobians, profile modes, wavelength calibration, solar stretch, and the typed column, layer and EOF comparisons) with `Pkg.test(test_args=["extended"])`; `test/test_groups.jl` defines the groups. Run the extended group before a release or after a change to Float32 arithmetic on the host. For an L40S, instantiate `examples/cuda` and run `julia --project=examples/cuda test/cuda_fp32.jl`. The broader `test/cuda.jl` suite also exercises Float64 on hardware suited to that precision. Use the [OCO golden case](examples/oco2/README.md) when changing SIF or shift history, and the [MethaneSAT reference](examples/methanesat/README.md) when changing gas columns or averaging kernels. Compare detector masks and sounding IDs before comparing fitted values.

GitHub Actions ([CI.yml](.github/workflows/CI.yml)) runs the CPU suite, the RetrievalIO tests and the manual build on Julia 1.12 for every pull request and push to `main`. It checks out AtmosphericAbsorption.jl, OptimalEstimationRetrievals.jl and InstrumentOperator.jl beside this repository at the commits pinned in the workflow; move a pin together with the `[compat]` bound it serves. Tests of measured inputs that are not distributed (MethaneSAT scenes, the OCO granule of `IMAP_OCO_L1B`/`IMAP_OCO_MET`, the ABSCO table of `IMAPDOAS_O2_ABSCO`) are reported as skipped. The CUDA suites are not run in CI: run them on a GPU before merging a change to device code.

To run only the spectroscopy and measured-ILS provider checks, run

```sh
JULIA_LOAD_PATH="@:${PWD}/../InstrumentOperator.jl:@stdlib" julia --project=. test/providers.jl
```

To isolate speed or allocation regressions, start with the bundled CPU benchmark. It checks the detector convolution and the two-layer CO₂ fit against known values before timing each component in Float32 and Float64. Native instrument and solver timings belong in a separate measured-sounding run.

```sh
julia -t1 --project=. examples/spectroscopy/benchmark_components.jl
```

For inference checks, use concrete input arrays in both working precisions. Convert file
fields at the observation boundary. Keep the state layout, priors, detector basis and solver
inputs typed through the inner calculation. A useful native check is

```sh
julia --project=test examples/oco2/native/check_inference.jl examples/spectroscopy/run.toml
```

Use the same command with a small CPU OCO run TOML to exercise its measured ILS,
gas tables and state types. For each new numerical path, check concrete Float32
and Float64 calls with JET and the public result with `@inferred`. Add `--driver` before
the TOML to print strict findings for the file-backed entry points. A prepared
scene fixes group membership from the shared state IDs. Check the element types
of its groups and products as well as their containers.

Exercise the public retrieval on the batch returned by `prepare`. Include a
ready slot and a rejected L1 measurement. For walking priors, check the next
accepted frame after a gap. Resolve optional file fields when binding the
reader. Preserve the array types supplied by custom spectroscopy providers.
For a solver refactor, compare status, detector mask and posterior on a
known-truth fit and a failed fit. The [performance guide](docs/src/performance.md)
covers CUDA profiling and the orbit benchmarks.

## Working with spectroscopy files

For operational processing, start with the [persistent solar and gas tables](docs/src/operational-spectra.md). The local setup checkout holds the recipe and source hashes. Raw observations, tables and benchmark products live under `~/data`.

For a measured-data run, point the recipe at local inputs. AtmosphericAbsorption.jl
fetches the Toon list directly from JPL into Julia scratch space and checks its
SHA-256. The solar-resolution comparison also accepts the original JPL files
from a local directory. Keep input files and generated spectra in a working
directory outside the package checkout. Record the source and hashes with
the run. The bundled CO₂ quickstart uses two synthetic lines.

For OCO absorption tables, the [fine ABSCO replay](examples/oco2/legacy/fine_absco_replay.md)
shows how to stage Float64 wavelength-band slices, preserve native wavenumbers
and distinguish table sampling from the forward model's integration spacing.

## Build the manual

From the repository root, build the manual and run its CO₂ quickstart and documentation checks with one command.

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make.jl")'
```

To browse the site locally, run `python -m http.server --directory docs/build/1 8000` and open `http://localhost:8000`.

## Change a profile and compare fits

`display(model)` prints the optical path, continuum placement and order,
likelihood, linear terms, nonlinear states, pressure intervals, priors and
covariance blocks. The [profile guide](docs/src/profiles.md) uses the same
two-layer measurement to compare a column multiplier, two correlated layer
scales and a retained EOF. Run it with
`julia --project=. examples/spectroscopy/compare_profiles.jl`.
`compare_models` matches detectors and reports RMS in calibrated radiance
noise units. Use `profile_diagnostics` for posterior VMRs on the common
pressure grid. The [transport guide](docs/src/transport.md) describes how
another RT model supplies layer-resolved radiance before instrument sampling.

Profile covariance on CPU or GPU requires the local OptimalEstimationRetrievals
`solve_batch(...; nonlinear_prior_root=...)` implementation as well as the
affine-term support described above.

For gas-screening changes, start with `examples/oco2/legacy/four_window_recipe.toml`.
It names the fixed-pixel fits, gas subcolumns, three column ratios and cloud
decision. `test/column_ratios.jl` checks covariance propagation and the cloud
thresholds. Use `examples/oco2/native/profile_pipeline.jl` to time a native
run with the same recipe on CPU or NVIDIA.

## Review major changes

Delegate implementation to Sol 6.2 and use a separate Sol 6.2 reviewer before
adopting a new physical model, solver change or operational recipe. Give the
reviewer the units, reference calculation and measured inputs so they can
challenge the result independently. For Julia changes, review dispatch on
concrete CPU and GPU calls, type inference, allocation in hot loops and device
synchronization. Check conclusions about speed with warmed end-to-end timings
and conclusions about accuracy on the same soundings and detector pixels.
