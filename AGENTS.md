# Contributing to IMAP-DOAS.jl

This guide is for changing the code. To run a retrieval, start with the [executable quickstart](docs/src/index.md). Julia imports the package as `IMAPDOAS`. A **science recipe** describes what to fit (windows, gases, emission and priors). A **run TOML** selects the observations, output file, precision and backend. Paths are relative to the TOML file that contains them.

## Follow one sounding through the code

1. `read_run` parses the run and science TOMLs. Each state declares its coordinate, bounds, prior and sequence policy.
2. `prepare` obtains the detector response, physical backgrounds and base priors. For example, the CO₂ scale multiplies a layer profile in dry-air mole fraction. Each prepared window records the recipe's `prepared_fingerprint`.
3. `retrieve` fits one scene and groups windows that share a state. `retrieve_batch` carries accepted shift posteriors between adjacent frames on the same footprint. It starts from an empty history. `retrieve_batch(run, scenes)` continues the run's `continue_from` checkpoint. Every entry first checks the fingerprint, because the scene owns its windows and priors while the recipe supplies the solver. Each fit returns its own modeled spectrum, residual, state and covariance.
4. `run_retrieval` performs these steps, writes the columnar product (netCDF CDF-5 by default) and returns its path. `explain_prior(format, path, …)` reads the finished product by native sounding ID or one-based output index.

## Set up a development checkout

Use Julia 1.12 from the package root. This development checkout expects `AtmosphericAbsorption.jl` and `OptimalEstimationRetrievals` (checkout directory `OptimalEstimation`) in sibling directories. `Project.toml` requires AtmosphericAbsorption 0.2.2 and OptimalEstimationRetrievals 0.1.1 or later compatible releases: the batched solver, its affine offset, active bounds and line-search trial designs, and the solar and ABSCO preparation routines and the reusable spectral stencil batches all come from those versions, so the code carries no fallback for older checkouts. Native OCO runs and the full test environment also use the sibling `InstrumentOperator.jl` checkout.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. bin/imap-doas inspect examples/spectroscopy/recipe.toml
```

Run the [quickstart](docs/src/index.md) before changing code. It should report a converged CO₂ multiplier close to the injected **1.04**. For OCO, start with the [native radiance-space SIF example](examples/oco2/native/README.md) or the [four-window IDP comparison](examples/oco2/legacy/four_window.md).

## Where a change belongs

The [source map](docs/source-map.md) is the one location table: it lists every source file in the step of a sounding's path (TOML → typed model → preparation → solver → forward model → Jacobian → products → writers) where it works, a table of where to start for common changes, and where each model choice is dispatched.

For a change to priors, run the bundled case first. Check the state’s units, base center, effective center and initial value before investigating the numerical solver. Run the focused checks from the package root. They exercise physical inputs, sequence history and the prior audit read back from the product.

```sh
julia --project=. -e 'using Pkg; Pkg.test(test_args=["priors.jl", "physical_priors.jl", "sequence_priors.jl", "recipe_snapshot.jl"])'
```

To check convergence from a displaced starting point, run the two independent synthetic experiments. The first fits apparent SIF, H₂O and wavelength shift near 758 nm. The second fits two direct-sun CO₂ layers and then removes sensitivity to the upper layer.

```sh
julia --project=. -e 'using Pkg; Pkg.test(test_args=["truth_recovery.jl", "direct_sun.jl"])'
```

For a new physical option, parse it once into a Julia type, dispatch where the physics changes and exercise it through a real recipe. Keep units and the order of operations visible. The [retrieval guide](docs/src/retrieval.md) explains the conventions to preserve.

## Conventions

1. **Where code goes.** One module, `IMAPDOAS`, with eight topic directories under `src/` (`model`, `io`, `spectroscopy`, `forward_model`, `jacobians`, `retrieval`, `diagnostics`, `numerics`) and `src/constants.jl`. Optional dependencies live in package extensions under `ext/` (CUDA, InstrumentOperator with the native OCO reader). Put a new file in the directory of the step it serves, include it in [IMAPDOAS.jl](src/IMAPDOAS.jl) after the types it uses, start it with a comment saying what it holds, and add it to the [source map](docs/source-map.md) table; [source_references.jl](test/source_references.jl) checks the last two.
2. **Choices are types.** A physical or numerical choice is a type, and behaviour differs by method, not by a Symbol, String, Bool flag or `isa` branch. A label from a TOML or product file becomes a type once, at the file boundary, through `choice(TABLE, label, path)`; build `TABLE` with `label_table(name, values)` from the type's `*_name` method so each label is written once. The source map lists the remaining exceptions and why each remains.
3. **No numbers in function bodies.** Science thresholds live in TOML under `src/parameters/` with a typed parameter struct that documents each value (`PotassiumScreenParameters`). Physical constants, unit conversions, instrument facts and numerical tolerances are named in [constants.jl](src/constants.jl) with one line of justification. Values copied from the archived OCO code are `ARCHIVE_*` and are never merged with the modern constant of the same quantity, even when they differ only in the last digits (`ARCHIVE_AVOGADRO_PER_MOL`).
4. **Units in names.** Fields, keys and constants carry their unit (`_nm`, `_pm`, `_hpa`, `_m_s`, `_kg_mol`). Wavelengths are vacuum nm. A scene's radiance and noise are in fit units: physical radiance = fit value × `radiance_scale_photons` (1 when the scene has none). Only the native OCO reader divides L1B radiance by its scale (photons s⁻¹ m⁻² sr⁻¹ µm⁻¹); scene files store fit values and their scale. Linear coefficients, the SIF amplitude included, stay in fit units until a product multiplies them back (`sif_mw_m2_sr_nm` in [fit_space.jl](src/retrieval/fit_space.jl) converts SIF to mW m⁻² sr⁻¹ nm⁻¹ with the factor `photon_to_mw_m2_sr_nm` of [constants.jl](src/constants.jl)). An energy radiance is in the polarization the scene radiance represents (OCO L1B: one linear polarization; the total intensity of unpolarized SIF is twice this); state that wherever a product or guide gives SIF or the K I line in mW.
5. **Precision.** Preparation runs in Float64 on the host. Device kernels are type-stable in the run precision (Float32 on GPUs): wavelength grids are centred on `center_nm` before conversion to that precision. The radiance kernel (`radiance_basis!`) takes its inputs as the NamedTuple groups that `kernel_groups` builds once per design; other kernels take plain arrays. Index arrays keep Julia's `Int` on the device (the grid lengths of stacked soundings, `calibration_indices`); the state rows and slots of the kernel (`StateRow`, `StateSlot`) and the footprint convolution use `Int32`. Check new numerical paths with `@inferred` and JET in both precisions.
6. **Prepared windows.** `read_window` ([prepare_window.jl](src/model/prepare_window.jl)) returns a NamedTuple whose field names say what they hold, with units (`window`, `response`, `center_nm`, `detector_offset_nm`, `absorption_wavelength_nm`, `telluric_doppler_factor`, `solar_to_instrument_doppler_factor`, `incident_airmass`, `pressure_hpa`, `dry_air_column_molec_cm2`, …); its docstring lists them. Every wavelength array except `detector_nm` is an offset from `center_nm`. `solar_to_instrument_doppler_factor` is the product `D_t · D_s` of the telluric factor and the scene's `solar_doppler_factor`, not `D_s` alone. A factor maps rest to observed wavelength, `λ_obs = factor · λ_rest` (above one is a redshift), with `D_t = 1 − v/c` for the spacecraft line-of-sight velocity positive toward the target and `D_s = 1 + v/c` for the Sun–target velocity positive in recession (`doppler_factor` in [physical_priors.jl](src/model/physical_priors.jl)); on centred wavelengths a rest-frame wavelength is `(observed + offset_nm) / factor` with `telluric_offset_nm` or `solar_offset_nm`. The radiance kernel's input groups (`kernel_groups`) and the transport context use the same names. Tests and examples build the same NamedTuple; change both together.
7. **Linear coefficients.** Their names (`<window>.P0 … P<degree>`, `<window>.sif`, `<window>.potassium_area`) come from `continuum_term_name`, `sif_term_name` and `potassium_area_term_name` in [group_design.jl](src/forward_model/group_design.jl); readers and writers call them instead of spelling the strings. Each term has a `LinearTerm` type there whose `linear_term_label` and `linear_term_unit` give its product kind and unit; a new kind of linear term adds a subtype with those two methods.
8. **A new nonlinear state kind** is a struct in [state_kinds.jl](src/model/state_kinds.jl) with `state_defaults` (unit, lower bound, step), `detector_wavelength_role` (required: `FixedDetectorWavelength()` unless it moves the detector wavelengths), `moves_solar_wavelength` (required: `false` unless it scales the solar wavelengths), `moves_absorption_wavelength` (required: `false` unless it scales the wavelength at which the gas optical depths are sampled) and, if needed, `default_state_prior` and `carries_first_guess`; its `kind_label` ([recipe_labels.jl](src/io/recipe_labels.jl)), and for a kind a recipe selects directly, its type in `STATE_KINDS` there, a `recipe_state_kind` method if it has parameters and its own keys in `KIND_SPECIFIC_STATE_KEYS`; checks in `validate_state_options` ([state.jl](src/model/state.jl)) or a `check_kind_bounds` method and `state_description` ([inspect.jl](src/io/inspect.jl)); its effect on the forward model as a `RadianceTerm` with `depth_term` or `radiance_term` in [state_terms.jl](src/forward_model/state_terms.jl) (an optical-depth term also needs `add_optical_depth` in [optical_depth.jl](src/forward_model/optical_depth.jl), and a gas multiplier its `scale` there and `apply_profile_coordinate!` in [gas_columns.jl](src/retrieval/gas_columns.jl) for the column product); its analytic derivative as `radiance_derivative` in [radiance_derivatives.jl](src/jacobians/radiance_derivatives.jl) (without one, fits use finite differences); and a row in the state table of [recipes.md](docs/src/recipes.md).

   A kind that **moves wavelengths** (`Shift`, `WavelengthCalibration`, the solar wavelength states `SolarWavelengthState`, `ResidualAtmosphericVelocity`, `PotassiumWidth`) touches more places, because the radiance kernel reads each wavelength transform from its own input rather than looping over states. All of them: its input to `radiance_basis!`, either a `row(Kind)` entry of the `rows` group of `kernel_groups` ([window_design.jl](src/forward_model/window_design.jl)) or, for detector calibration terms, the `calibration` group that `nonscattering_design` builds there from the `WavelengthCalibration` states (a new solar wavelength kind joins the `SolarWavelengthState` union instead, read through `solar_wavelength_kind`); the unpacking of that group in `radiance_basis!` and the NamedTuple it passes to the derivatives ([radiance.jl](src/forward_model/radiance.jl)); its transform on `StateRow`/`NoStateRow` in [state_rows.jl](src/forward_model/state_rows.jl) (`shift_nm`, `stretched_solar_wavelength`, `sampled_absorption_wavelength`; the K I width's `lorentz_width` is in [potassium_line.jl](src/forward_model/potassium_line.jl)); its `radiance_term`, and `calibration_slot` for a calibration term ([state_terms.jl](src/forward_model/state_terms.jl)); its wavelength derivative in [radiance_derivatives.jl](src/jacobians/radiance_derivatives.jl) (`wavelength_derivative` and its callers); in [state_kinds.jl](src/model/state_kinds.jl) its `detector_wavelength_role` and, for a detector calibration term, `calibration_term_bounds` (the spectral support in [solar.jl](src/spectroscopy/solar.jl)) and `reshapes_detector_grid` (whether `read_window` checks that the calibrated grid stays monotonic and the solar table's support is padded and checked: `calibrates_detector_grid`, `moves_solar_support`), and `add_calibration!` ([quick_potassium.jl](src/retrieval/quick_potassium.jl)); for a solar wavelength kind, `solar_scale_limits` in [solar.jl](src/spectroscopy/solar.jl), and for one that moves the gas lines, an `absorption_scale_limits` method in state_kinds.jl (read by the gas support `absorption_spectral_support` in solar.jl); the one-per-window and distinct-order checks in `validate_window_states` ([recipe.jl](src/model/recipe.jl)); and the state kinds that `supports_absco_subcolumns` accepts ([layer_optical_depth.jl](src/spectroscopy/layer_optical_depth.jl)).
9. **Copies and constructors.** Derive a changed `Window`, `State`, `Recipe` or `Run` with `with_fields(x; field=value)`. Programmatic models use the keyword constructors `RetrievalModel(components; …)` and `Run(model; …)`.
10. **Tests.** One lean test per principle, on the smallest case that shows it. New code adds a test only for a new principle or a pinned bug (name the bug in the test); the [test README](test/README.md) maps each principle to its file. Never loosen a kept check. Shared scenes, recipes and checks are plain functions in [fixtures.jl](test/fixtures.jl); every test file runs in its own module, and a file that uses them includes it.
11. **Refactors keep the numbers.** A change that should not alter results is checked bitwise: fitted state, covariance, modeled spectrum and Jacobians on CPU before and after, and a product compared variable by variable including attributes. On a GPU compare `cuda_footprint` products: cuSPARSE (`cuda`) products differ between repeated runs (see the [performance guide](docs/src/performance.md)). The comparison scripts are in [test/tools](test/tools); each says in its header how to run it. Every test run checks the CPU numbers against a recorded reference ([frozen_numbers.jl](test/frozen_numbers.jl)); [benchmarks/regression](benchmarks/regression) compares full-orbit GPU products and throughput with recorded ones. The [regression guide](docs/src/regression.md) says how to run each tier and how to record a deliberate change.
12. **Extension without lock-in.** A new physical component (transport model, spectroscopy provider, instrument response, solar source, state kind) is a new type with methods next to the existing ones, exercised by a real recipe. Prefer a second small implementation that proves the interface over a speculative abstraction layer.
13. **A new compute backend** is a subtype of `ComputeBackend` ([backends.jl](src/numerics/backends.jl)) with a label in `BACKENDS` ([recipe_labels.jl](src/io/recipe_labels.jl)). It must define four methods that have no default: `to_backend` ([backend_arrays.jl](src/numerics/backend_arrays.jl); the device-array methods go in the package extension that loads the device library, as in [IMAPDOASCUDAExt.jl](ext/IMAPDOASCUDAExt.jl)), `model_backend` for its array type (the KernelAbstractions backend), `absorption_architecture` ([spectroscopy_sources.jl](src/io/spectroscopy_sources.jl)) and `default_sounding_batch_size` ([run_options.jl](src/io/run_options.jl)). These generic methods default to the host path, and a device overrides them as `NVIDIA` does: `counted_response!` ([instrument_response.jl](src/forward_model/instrument_response.jl), no count), `backend_provenance!` and `detector_convolution_counts` ([run_metadata.jl](src/io/run_metadata.jl), nothing recorded), `uses_batch_solver` ([solve.jl](src/retrieval/solve.jl), the CPU rule; `NVIDIA` uses the batched solver throughout), and `shares_responses` (true) and `default_preparation_workers` (one per thread) in [IMAPDOASInstrumentOperatorExt.jl](ext/IMAPDOASInstrumentOperatorExt.jl). These default to the device path, with a `CPU` method for the host: `backend_response` ([instrument_response.jl](src/forward_model/instrument_response.jl); the default copies the response with `to_backend`, and for a `CachedNativeResponse` copies its matrix, where the CPU uses the operator prepared once) and `cached_native_response` ([windows.jl](ext/oco/windows.jl); the default keeps the matrix for the device to copy, the CPU prepares the operator). CPU-only opt-ins: `use_float32_layer_depth(::CPU, Float32, …)` ([layer_optical_depth.jl](src/spectroscopy/layer_optical_depth.jl) default false, native method in [windows.jl](ext/oco/windows.jl)) and `backend_response`/`design_response(::CPU, ::MeasuredResponse, …)` (the compact convolution and the editable response, [IMAPDOASInstrumentOperatorExt.jl](ext/IMAPDOASInstrumentOperatorExt.jl)). Device-only opt-ins, off by default: `defers_layer_sums` ([batched_layer_optics.jl](src/spectroscopy/batched_layer_optics.jl)) and `supports_absco_subcolumns` ([layer_optical_depth.jl](src/spectroscopy/layer_optical_depth.jl)). `preparation_slots` gives every preparation worker its own `PreparationScratch`, whatever the backend.

## How to check a change

Run `taplo check` from the repository root when editing a package, recipe or run TOML. CI runs the same syntax and duplicate-key checks. To format an edited file, use `taplo fmt path/to/file.toml`. This preserves the order of windows and states in the source. Generated Julia manifests are excluded. [Taplo CLI releases](https://github.com/tamasfe/taplo/releases)

Run `julia --project=. -e 'using Pkg; Pkg.test()'` for the CPU suite, Aqua, JET, doctests, offline native-reader tests, the spectroscopy and measured-ILS provider checks and scientific replays. The default suite runs Float64 and, in Float32, one CPU retrieval of each large family: the rich window (analytic fit and Jacobian, with calibration and solar stretch), the K screen and the quick K screen, stacked soundings, both SIF fit spaces, a profile prior, the effective reflector, and native OCO runs with sequence priors and their columnar products. Add the remaining Float32 repeats (analytic Jacobians of every case and at the retrieved state, the stacked Jacobian, streaming, inference and first guess, profile modes, the wavelength-calibration, solar-stretch and surface-emission fits, the measured ILS and native streaming, typed column, layer and EOF comparisons) and recipe variants (further K placements, linear-interpolant Jacobians, the external-scheme fits) with `Pkg.test(test_args=["extended"])`; `test/test_groups.jl` defines the groups. `Pkg.test` runs the test files in parallel, one worker per CPU thread that fits in memory; `test_args=["--jobs=1"]` runs them serially, and a file name such as `"priors.jl"` runs only that file. Run the extended group before a release or after a change to Float32 arithmetic on the host. For an L40S, instantiate `examples/cuda` and run `julia --project=examples/cuda test/cuda_fp32.jl`. The broader `test/cuda.jl` suite also exercises Float64 on hardware suited to that precision. Use the [OCO golden case](examples/oco2/README.md) when changing SIF or shift history. Compare detector masks and sounding IDs before comparing fitted values.

GitHub Actions ([CI.yml](.github/workflows/CI.yml)) runs the CPU suite, the RetrievalIO tests and the manual build on Julia 1.12 for every pull request and push to `main`; the suite's workers compile at `-O1`, and pushes to `main` also run the extended group at `-O2`. It checks out AtmosphericAbsorption.jl, OptimalEstimationRetrievals.jl and InstrumentOperator.jl beside this repository at the commits pinned in the workflow; move a pin together with the `[compat]` bound it serves. Tests of measured inputs that are not distributed (the OCO granule of `IMAP_OCO_L1B`/`IMAP_OCO_MET`, the ABSCO table of `IMAPDOAS_O2_ABSCO`) are reported as skipped. The CUDA suites are not run in CI: run them on a GPU before merging a change to device code.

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
