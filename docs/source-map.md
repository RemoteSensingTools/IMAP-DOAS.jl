# Follow one sounding through the code

An IMAP-DOAS fit starts with a typed model and an observation. Preparation puts the observation on the model's grids. The forward calculation predicts what the detectors measure. The inversion returns the fitted state and its covariance. Start with the [quickstart](src/index.md) to run a two-layer example.

| To read or change | Start here |
| --- | --- |
| Physical choices and typed constructors | [State kinds](../src/model/state_kinds.jl), [states](../src/model/state.jl), [windows](../src/model/window.jl), [window options](../src/model/window_options.jl), [model assembly](../src/model/assembly.jl) |
| Named technical constants and default science parameters | [Constants](../src/constants.jl), [potassium diagnostic defaults](../src/parameters/potassium.toml) |
| TOML parsing and the labels a recipe accepts | [Recipe parser](../src/io/read_recipe.jl), [run parser](../src/io/read_run.jl), [recipe labels](../src/io/recipe_labels.jl), [TOML field checks](../src/io/toml_fields.jl) |
| TOML, prepared scenes, and native OCO L1B/Met | [Input and output](../src/io), [OCO file reader](../ext/oco/reader.jl), [native window preparation](../ext/oco/windows.jl) |
| Array dimensions, units, or input bindings of a scene | [Scene contract](scene.md), [window preparation](../src/model/prepare_window.jl), [scene fields](../src/model/scene_fields.jl), [providers](../src/model/providers.jl) |
| Prior center, uncertainty, or physical source | [Prior rules](../src/model/priors.jl), [fixed physical inputs](../src/model/physical_priors.jl), [prior audit](../src/io/prior_audit.jl) |
| Solar spectra and gas cross sections | [Spectroscopy](../src/spectroscopy), [file-backed sources](../src/io/spectroscopy_sources.jl) |
| Generic interpolation and polynomial bases | [Numerical utilities](../src/numerics) |
| Model spectrum and detector integration | [Fine-grid radiance](../src/forward_model/radiance.jl), [window design](../src/forward_model/window_design.jl), [GPU footprint quadrature](../ext/footprint_response.jl) |
| Derivatives with respect to the fitted state | [Fine-grid derivatives](../src/jacobians/radiance_derivatives.jl), [detector Jacobian](../src/jacobians/detector_jacobian.jl) |
| Likelihood, fitted state, and fit acceptance | [Fit space](../src/retrieval/fit_space.jl), [retrieval](../src/retrieval/retrieve.jl), [solver calls](../src/retrieval/solve.jl), [batched fitting](../src/retrieval/batched_fit.jl). The numerical MAP solver belongs in OptimalEstimationRetrievals.jl. |
| Continuum, column ratios, and model comparisons | [Diagnostics](../src/diagnostics) |
| Residual screen for K I fire emission and per-sounding derived products | [Quick potassium screen](../src/retrieval/quick_potassium.jl), [sounding products](../src/diagnostics/sounding_products.jl) |
| Product layout, metadata, and writing | [Product writers](../src/io/writers), [run orchestration](../src/io/run.jl) |

## One sounding, file by file

This table is the map of the source: every file appears once, in the step of a sounding's path from the TOML files to the product where it does its work. [IMAPDOAS.jl](../src/IMAPDOAS.jl) includes the files in dependency order; each file starts with a comment saying what it holds. Science defaults live in [potassium.toml](../src/parameters/potassium.toml); named constants in [constants.jl](../src/constants.jl).

| Step | Entry points, in call order | Files |
| --- | --- | --- |
| 1. Read the run and science TOML | `read_run` → `oco_input`, `read_recipe` → `build_recipe` → `RetrievalModel` | [read_run.jl](../src/io/read_run.jl), [read_recipe.jl](../src/io/read_recipe.jl), [toml_fields.jl](../src/io/toml_fields.jl), [recipe_labels.jl](../src/io/recipe_labels.jl), [potassium_defaults.jl](../src/model/potassium_defaults.jl), [quick_potassium_parameters.jl](../src/retrieval/quick_potassium_parameters.jl), [cli.jl](../src/io/cli.jl), [inspect.jl](../src/io/inspect.jl) |
| 2. Typed model the TOML becomes | `Recipe`, `Window`, `State`, state kinds and policies; `Run(model; …)`, `with_fields` | [assembly.jl](../src/model/assembly.jl), [recipe.jl](../src/model/recipe.jl), [window.jl](../src/model/window.jl), [window_options.jl](../src/model/window_options.jl), [state.jl](../src/model/state.jl), [state_kinds.jl](../src/model/state_kinds.jl), [priors.jl](../src/model/priors.jl), [profiles.jl](../src/model/profiles.jl), [spectral_shapes.jl](../src/model/spectral_shapes.jl), [providers.jl](../src/model/providers.jl), [oco_geometry.jl](../src/model/oco_geometry.jl), [run_options.jl](../src/io/run_options.jl), [product_types.jl](../src/io/writers/product_types.jl), [optics_policies.jl](../src/spectroscopy/optics_policies.jl), [transport.jl](../src/forward_model/transport.jl), [methods.jl](../src/jacobians/methods.jl), [backends.jl](../src/numerics/backends.jl), [interpolation.jl](../src/numerics/interpolation.jl), [polynomials.jl](../src/numerics/polynomials.jl), [acceptance.jl](../src/retrieval/acceptance.jl), [first_guess.jl](../src/retrieval/first_guess.jl), [column_ratios.jl](../src/diagnostics/column_ratios.jl), [constants.jl](../src/constants.jl) |
| 3. Native OCO observations (InstrumentOperator extension) | `visit_native_scenes` → `native_detector`, `native_window` | [IMAPDOASInstrumentOperatorExt.jl](../ext/IMAPDOASInstrumentOperatorExt.jl), [reader.jl](../ext/oco/reader.jl), [windows.jl](../ext/oco/windows.jl) |
| 4. Prepare one sounding | `prepare` → `read_sounding_windows` → `read_window` → `prepare_window_optics`, `solar_table`, `resolve_state_prior` | [prepared_scenes.jl](../src/io/prepared_scenes.jl), [prepare_sounding.jl](../src/model/prepare_sounding.jl), [prepare_window.jl](../src/model/prepare_window.jl), [scene_fields.jl](../src/model/scene_fields.jl), [scene.jl](../src/model/scene.jl), [physical_priors.jl](../src/model/physical_priors.jl), [spectroscopy_sources.jl](../src/io/spectroscopy_sources.jl), [solar.jl](../src/spectroscopy/solar.jl), [optical_depth_interface.jl](../src/spectroscopy/optical_depth_interface.jl), [cross_sections.jl](../src/spectroscopy/cross_sections.jl), [table_support.jl](../src/spectroscopy/table_support.jl), [layer_optical_depth.jl](../src/spectroscopy/layer_optical_depth.jl), [window_optics.jl](../src/spectroscopy/window_optics.jl), [batched_layer_optics.jl](../src/spectroscopy/batched_layer_optics.jl) |
| 5. Group windows and call the solver | `retrieve`, `retrieve_batch` → `group_inputs` → `fit_group` → `batch_fit` → `batch_solve` (OptimalEstimationRetrievals `solve_batch`) | [retrieve.jl](../src/retrieval/retrieve.jl), [batched_fit.jl](../src/retrieval/batched_fit.jl), [screened_fit.jl](../src/retrieval/screened_fit.jl), [solver_inputs.jl](../src/retrieval/solver_inputs.jl), [sequence_priors.jl](../src/retrieval/sequence_priors.jl), [solve.jl](../src/retrieval/solve.jl) |
| 6. Forward model at each trial state | `group_design` → `window_design` → `window_basis!` → `optical_layers!`, `radiance_basis!` (`emitted`, `emission_basis!`, `line_basis!`) → `convolve_response!` | [group_design.jl](../src/forward_model/group_design.jl), [window_design.jl](../src/forward_model/window_design.jl), [state_terms.jl](../src/forward_model/state_terms.jl), [optical_depth.jl](../src/forward_model/optical_depth.jl), [wavelength_frames.jl](../src/forward_model/wavelength_frames.jl), [radiance.jl](../src/forward_model/radiance.jl), [potassium_line.jl](../src/forward_model/potassium_line.jl), [instrument_response.jl](../src/forward_model/instrument_response.jl), [bracket.jl](../src/numerics/bracket.jl), [backend_arrays.jl](../src/numerics/backend_arrays.jl), [IMAPDOASCUDAExt.jl](../ext/IMAPDOASCUDAExt.jl), [footprint_response.jl](../ext/footprint_response.jl) |
| 7. Jacobian of the nonlinear states | `group_nonlinear_jacobian` → `group_jacobian` → `radiance_derivative` | [selection.jl](../src/jacobians/selection.jl), [detector_jacobian.jl](../src/jacobians/detector_jacobian.jl), [radiance_derivatives.jl](../src/jacobians/radiance_derivatives.jl) |
| 8. Fit results and derived products | `result`, `accepted_fit`, `sif_product`, `gas_column_product`, `potassium_product`, `potassium_screen`, `detect_potassium_emission`, `screen_product`, `continuum_model` | [fit_result.jl](../src/retrieval/fit_result.jl), [fit_space.jl](../src/retrieval/fit_space.jl), [gas_columns.jl](../src/retrieval/gas_columns.jl), [potassium_product.jl](../src/retrieval/potassium_product.jl), [potassium_detection.jl](../src/retrieval/potassium_detection.jl), [quick_potassium.jl](../src/retrieval/quick_potassium.jl), [quick_potassium_template.jl](../src/retrieval/quick_potassium_template.jl), [sounding_products.jl](../src/diagnostics/sounding_products.jl), [continuum.jl](../src/diagnostics/continuum.jl), [comparison.jl](../src/diagnostics/comparison.jl) |
| 9. Write the product | `run_retrieval` → `write_retrieval` → `write_sounding` (sounding HDF5) or the columnar sink; `explain_prior`, `continuum_model` read it back | [run.jl](../src/io/run.jl), [run_metadata.jl](../src/io/run_metadata.jl), [software_provenance.jl](../src/io/software_provenance.jl), [prior_audit.jl](../src/io/prior_audit.jl), [sequence_checkpoint.jl](../src/io/sequence_checkpoint.jl), [continuum.jl](../src/io/continuum.jl), [sounding_hdf5.jl](../src/io/writers/sounding_hdf5.jl), [products.jl](../src/io/writers/products.jl), [constants.jl](../src/io/writers/constants.jl), [description.jl](../src/io/writers/description.jl), [columns.jl](../src/io/writers/columns.jl), [l1b.jl](../src/io/writers/l1b.jl), [assembly.jl](../src/io/writers/assembly.jl), [extraction.jl](../src/io/writers/extraction.jl), [readers.jl](../src/io/writers/readers.jl), [catalog.jl](../src/io/writers/catalog.jl) |

## Prepare vertical optical depths

A [window](src/recipes.md) defines a spectral interval, an optical path, and its fitted parameters. State IDs shared by different windows tie those parameters together in a joint fit. A run supplies observations and a compute backend. The [scene contract](scene.md) specifies the observation fields and their units.

The native OCO reader matches spectra and meteorology by sounding ID and exposes observed windows through the same field access used for prepared or in-memory scenes. Follow [window preparation](../src/model/prepare_window.jl) to see where the instrument response, grids, and priors enter.

[Cross-section evaluation](../src/spectroscopy/cross_sections.jl) asks AtmosphericAbsorption for cross sections at each layer pressure, temperature, and broadener abundance. It maps the provider's increasing wavenumber axis back to increasing vacuum wavelength. For each layer and species, cross section times molecular column gives the dimensionless vertical optical depth. [Window optics](../src/spectroscopy/window_optics.jl) prepares the layers used in each window. Fixed absorbers contribute to the background, and fitted gas states multiply the depths of their assigned layers or profile modes. The incident and viewing air masses enter later.

## Predict detector radiance

Read the fine-grid kernel in [radiance.jl](../src/forward_model/radiance.jl) with the [forward equation](src/retrieval.md) alongside it.

1. Apply detector calibration, then evaluate absorption and irradiance at their respective terrestrial and solar rest wavelengths. Centering wavelength grids before converting to Float32 preserves small wavelength corrections.
2. Multiply solar irradiance by Beer–Lambert transmission along the incident and viewing legs. A direct-sun window sets the viewing leg to zero. Apparent SIF adds radiance at the sensor. Surface SIF first traverses the viewing leg.
3. Integrate the fine-grid spectrum with the instrument line shape. Apply a detector-space continuum after that integration. The historical OCO likelihood takes the logarithm **after** convolving the reflected beam and adding the relative SIF offset.

### Check one wavelength by hand

Take a unit solar irradiance, a unit continuum, and a flat unit emission shape. Two layers of one gas contribute vertical depths 0.03 and 0.07 at the sampled terrestrial wavelength. The incident air mass is 2 and the viewing air mass is 1.

| Quantity | Arithmetic at this wavelength | Where it enters |
| --- | --- | --- |
| Vertical optical depth | `τ = 0.03 + 0.07 = 0.10` | `optical_layers!` applies the gas state to the prepared layer sum |
| Reflected radiance | `exp(-0.10 * (2 + 1)) ≈ 0.7408` | `radiance_basis!` writes the constant-continuum column |
| SIF per unit amplitude | `1` for apparent SIF or `exp(-0.10 * 1) ≈ 0.9048` for surface SIF | The SIF column multiplies the spectral shape by its viewing-path transmission |
| Reflected derivative per unit gas scale at unity | `-(2 + 1) * 0.10 * 0.7408 ≈ -0.2222` | `optical_depth_derivative` applies the chain rule to the reflected beam |

For a surface SIF amplitude of 0.02 in these radiance units, this fine-grid sample contributes `0.7408 + 0.02 * 0.9048 ≈ 0.7589` before convolution. In the actual fit, `window_basis!` integrates each basis column over a channel's instrument response so the solver can fit its amplitude.

The same calculation through the public model uses a flat spectrum and an identity detector response. Changing the gas scale in `simulate` changes both optical paths.

```@example two_layers
using IMAPDOAS, LinearAlgebra

λ = collect(range(760.0, 761.0; length=9))
n = length(λ)
gas = State(:gas, GasScale(); species="O2")
band = Window(:red; range_nm=extrema(λ), continuum_degree=0, emission=SurfaceSIF(), states=(:gas,))
observation = Dict("wavelength_nm"=>λ, "detector_nm"=>λ, "response"=>Matrix(1.0I,n,n),
    "radiance"=>ones(n), "noise_sigma"=>ones(n), "solar"=>ones(n),
    "incident_airmass"=>2.0, "viewing_airmass"=>1.0, "pressure_hpa"=>[300.,800.],
    "optical_depth/O2"=>hcat(fill(0.03,n), fill(0.07,n)))
scene = prepare(RetrievalModel((band,gas)), Dict("red"=>observation))

sif = 0.02
predicted = simulate(scene, [1.0,sif], [1.0])
by_hand = exp(-3 * 0.10) + sif * exp(-1 * 0.10)
@assert all(y -> isapprox(y, by_hand), predicted)
(; detector_radiance=first(predicted), by_hand)
```

The original OCO C++ implementation placed these operations in `CRefSpec::computeF_x_i` in `CRefSpec_OCO2.cpp`. Its `computeJacobian` evaluates gas weighting functions on the fine grid and integrates them with the same instrument line shape. The Julia implementation exposes those steps as reusable typed components. AtmosphericAbsorption provides the spectroscopy, InstrumentOperator provides measured instrument responses, and OptimalEstimationRetrievals handles the inversion.

## Differentiate and solve

At fixed nonlinear states, the detector model is affine in the linear coefficients. The Jacobian differentiates that model at fixed linear coefficients. For example, at fixed wavelengths and air masses, the derivative of the reflected beam with respect to a gas scale is the beam times minus the total air mass times the gas's vertical depth per unit scale. Calibration derivatives also include the wavelength dependence of both solar irradiance and optical depth.

The [fine-grid derivative methods](../src/jacobians/radiance_derivatives.jl) share the forward pass's interpolation brackets and values. The [detector Jacobian](../src/jacobians/detector_jacobian.jl) integrates those derivatives and applies the product or chain rule for the selected fit space. For the historical log offset, that chain rule divides the derivative of the convolved beam plus offset by the same beam-plus-offset value. [Method selection](../src/jacobians/selection.jl) resolves whether all components support analytic differentiation before the solver starts.

## Extend a component

Follow the types first. Window and state policies are resolved during preparation, so the fine-grid kernels dispatch on concrete choices. KernelAbstractions supplies the CPU and CUDA launch and indexing macros. The scalar radiance and derivative methods are ordinary Julia. A batch stacks soundings along a trailing dimension and reuses the response and buffers where they are shared. See [CPU and GPU execution](src/performance.md) for the data layout and the consequences of changing arithmetic order.

To add a state, start with its physical units, prior coordinate, and derivative. Read [state terms](../src/forward_model/state_terms.jl) for how the state maps into the forward and Jacobian kernels. To replace the non-scattering transport itself, follow the [transport interface](src/transport.md). File formats and provenance belong at the I/O boundary.

## Where each choice is made

The decisions in the table below are selected by the type of a component, not by a flag or a label. Each has one generic function whose methods sit next to each other, so reading that function shows every option. Labels (TOML strings, product attributes) are converted at the file boundary only.

The remaining exceptions are listed here so that none is mistaken for the pattern to copy. Argument validation (`x isa T || throw(...)`) and error handling are not exceptions. Convert one of these when you change the code around it.

- Outcome labels that are data, not choices: the Symbol status of a fit (`:converged`, …) and of the fitted potassium screen (`:candidate`, `:spike_ambiguous`, `:insufficient_support`, `:fit_failed`, `:not_detected`) in [potassium_detection.jl](../src/retrieval/potassium_detection.jl) and [screened_fit.jl](../src/retrieval/screened_fit.jl). They are public results (tests and products compare them), and the code ranks and compares them rather than dispatching on them.
- The scene tag `oco_atmosphere = "oco_v42_4"`, read by `is_archived_oco_atmosphere` ([prepare_window.jl](../src/model/prepare_window.jl)). Its Bool result travels as `archived` through `depth_inputs`, `layer_depth` and `float32_layer_depth` ([layer_optical_depth.jl](../src/spectroscopy/layer_optical_depth.jl)) and `layer_sum_inputs` ([batched_layer_optics.jl](../src/spectroscopy/batched_layer_optics.jl)), where it selects the archived signed-column arithmetic. Replacing it with the `ArchivedOCOAtmosphere` type means changing those signatures together.
- `isa` tests that select states or components from a list (`filter(s -> s.kind isa ReflectorPressure, states)`, `s.kind isa PotassiumWidth`, `w.emission isa SurfaceSIF`, `w.instrument isa MeasuredResponse`) in [state.jl](../src/model/state.jl), [fit_result.jl](../src/retrieval/fit_result.jl), [solar.jl](../src/spectroscopy/solar.jl), [prepare_window.jl](../src/model/prepare_window.jl), [assembly.jl](../src/model/assembly.jl) and [windows.jl](../ext/oco/windows.jl); the group shape in `stackable_scene` ([batched_fit.jl](../src/retrieval/batched_fit.jl), `g isa Tuple`); and spectroscopy provider types in [windows.jl](../ext/oco/windows.jl) and [run_metadata.jl](../src/io/run_metadata.jl).
- Optional inputs held as `nothing` and tested with `isnothing` (spike EOF diagnostics, a detector pixel map, a broadener, a previous fit) in the readers, the potassium detection, the product writers and the diagnostics.
- Boolean switches: `affine_offset` of `group_design` and `group_jacobian`, which is the `affine_offset::Bool` keyword of OptimalEstimationRetrievals' `solve_batch` and is derived from the window types by `requires_affine`; `use_walk` of `group_inputs`; and `cache_instrument_response` of `write_retrieval` and `native_detector` ([windows.jl](../ext/oco/windows.jl)).

| Decision | Types | Generic function and file |
| --- | --- | --- |
| Where emitted light originates | `NoEmission`, `ApparentSIF`, `SurfaceSIF` | `emitted`, `emission_bracket`, `emission_basis!` in [radiance.jl](../src/forward_model/radiance.jl); `emission_context` in [radiance_derivatives.jl](../src/jacobians/radiance_derivatives.jl) |
| Separate surface column under a fitted reflector | prepared array or `nothing` | `surface_depth` in [radiance.jl](../src/forward_model/radiance.jl); `surface_depth_change`, `surface_slope` in [radiance_derivatives.jl](../src/jacobians/radiance_derivatives.jl) |
| K I emission line in the forward model | `PotassiumLine` or `nothing` | `line_basis!` in [radiance.jl](../src/forward_model/radiance.jl); `line_context` in [radiance_derivatives.jl](../src/jacobians/radiance_derivatives.jl) |
| Derivative of each fitted state | `RadianceTerm` subtypes | `radiance_derivative` in [radiance_derivatives.jl](../src/jacobians/radiance_derivatives.jl) |
| Detector convolution on CUDA | `NVIDIA{SparseConvolution}`, `NVIDIA{FootprintConvolution}`; the device operator's type | `backend_response`, `convolve_response!`, `convolution_of` in [instrument_response.jl](../src/forward_model/instrument_response.jl), [backends.jl](../src/numerics/backends.jl) and [footprint_response.jl](../ext/footprint_response.jl) |
| Who may overwrite a provider's cross sections | `CallerOwnsSections`, `ProviderOwnsSections` | `section_ownership` in [cross_sections.jl](../src/spectroscopy/cross_sections.jl); `float32_depth_storage` in [layer_optical_depth.jl](../src/spectroscopy/layer_optical_depth.jl) |
| Residual screen of a run | `NoEmissionScreen`, `PotassiumResidualScreen` | `screen_cache` in [quick_potassium.jl](../src/retrieval/quick_potassium.jl); `screen_product` in [sounding_products.jl](../src/diagnostics/sounding_products.jl); `screen_provenance!` in [run_metadata.jl](../src/io/run_metadata.jl); `screen_columns` in [columns.jl](../src/io/writers/columns.jl) |
| Outcome of the K I screen | `PotassiumInsufficientData`, `PotassiumNotDetected`, `PotassiumWeakCandidate`, `PotassiumCandidate` | `status_label`, `status_rank`, `emission_flag` in [quick_potassium.jl](../src/retrieval/quick_potassium.jl) |
| Fit space of a window | `RadianceSpace`, `LogRadianceSpace` | `fine_order`, `linear_emission_plane` in [radiance.jl](../src/forward_model/radiance.jl); `detector_work`, `detector_basis!`, `affine_fit_space` in [window_design.jl](../src/forward_model/window_design.jl); `detector_radiance` in [fit_space.jl](../src/retrieval/fit_space.jl) |
| Which flagged native OCO pixels keep their noise | `StrictDetectorQuality`, `EarlyO2SpatialQuality`, `ArchivedOCODetectorQuality` | `keeps_early_o2_spatial_flag`, `keeps_signed_gas_radiance` in [oco_geometry.jl](../src/model/oco_geometry.jl); used by `native_pixel_eligible` and `native_window` in [windows.jl](../ext/oco/windows.jl), with `accepts_signed_radiance` of the fit space in [fit_space.jl](../src/retrieval/fit_space.jl) |
| Native OCO atmosphere provenance | `HydrostaticOCOAtmosphere`, `ArchivedOCOAtmosphere` | `archived_water_provenance!` in [run_metadata.jl](../src/io/run_metadata.jl) |
| Preparation options of a run's input | `OCOInput` or a prepared scene file | `native_scene_options` in [run.jl](../src/io/run.jl) |
| Shared native responses and preparation workers | `CPU`, `NVIDIA` | `shares_responses`, `default_preparation_workers` in [IMAPDOASInstrumentOperatorExt.jl](../ext/IMAPDOASInstrumentOperatorExt.jl); `cached_native_response` in [windows.jl](../ext/oco/windows.jl) |
| Scratch memory per preparation worker | `BatchedLayerOptics` or other layer optics | `preparation_slots` in [IMAPDOASInstrumentOperatorExt.jl](../ext/IMAPDOASInstrumentOperatorExt.jl) |

Science thresholds live in TOML with a typed parameter struct that documents every value (`PotassiumScreenParameters`). Technical constants (kernel launch shapes, numerical tolerances) are named in [constants.jl](../src/constants.jl) with one line of justification each; physical constants, unit conversions and `ARCHIVE_*` heritage values from the archived OCO code live there too.
