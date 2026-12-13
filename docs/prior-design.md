# Prior system design for IMAP-DOAS.jl

For each nonlinear fitted state, a scientist should be able to recover its physical reference, retrieval coordinate, source of the prior mean, source and units of its uncertainty, and any update inherited from a previous frame. The [user guide](src/priors.md) documents the implemented recipe syntax and an executable example. This document records the design and validation criteria. The first implementation covers nonlinear retrieval states and the fixed physical inputs they reference. Continuum and other projected linear coefficients keep their existing solver priors.

## Types and dispatch

Keep quantities, data sources and statistical assumptions independent. This lets a trace-gas scale use a meteorological profile in one run and a prepared profile in another without introducing a new solver or a new gas-specific prior class.

| Role | Julia types | Responsibility |
|---|---|---|
| Quantity | Existing `StateKind` types such as `Shift`, `GasScale`, `GasLogScale`, `ReflectorPressure`; background quantities `GasVMR(species)`, `SolarRelativeVelocity()`, `SpacecraftLOSVelocity()` | Define the physical meaning, units, dimensionality and sign convention. The gas state already carries species and layer selection. |
| Value source | `AbstractValueSource` with `Specified(value)`, `SceneField(path)`, `PhysicalEstimate(provider)` | Obtain a value by dispatch on source, quantity and typed observation context. Example providers are OCO L1B geometry and meteorology. A numerical uncertainty can also come from a specified value or a scene field. |
| Use in retrieval | `FixedInput(source)` for a forward input; `AbstractStatePrior` with `Uninformative(initial)` and `GaussianPrior(center, uncertainty)` | A fixed input is evaluated during preparation. A Gaussian supplies a mean and standard deviation in the retrieval coordinate. An uninformative prior supplies an initial value and zero precision inside the state bounds. |
| Sequence policy | `Independent()`, `PreviousAccepted(process_sigma, acceptance)` | Resolve the base prior for each scene, then apply an eligible earlier posterior from the same state and footprint. |
| Resolved record | `ResolvedPrior(center, sigma, evidence)` | Pass numerical arrays to OptimalEstimationRetrievals.jl and retain the evidence needed to explain them. |

In Julia, `State{K,P,S}` composes a quantity kind, state prior and sequence policy. A fixed physical input can be shared by several windows.

```text
AbstractValueSource             AbstractStatePrior                AbstractSequencePolicy
├─ Specified{T}                 ├─ Uninformative{I}               ├─ Independent
├─ SceneField                   └─ GaussianPrior{M,U}             └─ PreviousAccepted
└─ PhysicalEstimate{Provider}

FixedInput{Source}              State{Kind,Prior,Sequence}
```

Use `Uninformative` as the Julia name. Its initial value can differ from zero. With infinite bounds it denotes an improper flat prior. Bounds, initial values, prior standard deviations and posterior errors each have their own meaning.

Resolve physical values and the base statistical prior during preparation. Apply history later, immediately before solving the next sounding:

```julia
estimate(source, target, context)                # value, units, optional uncertainty, origin
resolve_base(prior, state, context)              # base prior, independent of traversal order
apply_sequence(policy, base, scene, history)     # effective prior and starting state
```

An OCO adapter can implement a method such as `estimate(::PhysicalEstimate{OCOGeometry}, ::SolarRelativeVelocity, context::OCOContext)`. A prepared-scene adapter reads the equivalent field. For a gas state, pass the full state descriptor including species, coordinate and pressure interval. A user adds a Julia source by defining an `estimate` method and can opt into TOML construction with a small `parse_provider(::Val{:provider_name}, table)` factory. Parsing occurs outside the fitting loop. Physical estimators can return a source-provided uncertainty when one exists. A Gaussian must select either that uncertainty or an explicitly configured one. Require a positive, finite σ in the fitted coordinate. Missing mandatory evidence or incompatible units should identify the exact state and field. Any fallback must be declared in the recipe, including the base prior used when a shift history resets.

## Physical examples

| Quantity | Center or reference | Choice of uncertainty |
|---|---|---|
| H₂O profile and fitted scale | Resolve dry-air VMR by layer from Met specific humidity or a prepared profile. A multiplicative scale of 1, or log scale of 0, reproduces that reference. Existing prepared optical-depth/slant-column anchors must also remain usable. | Choose σ for the *scale*. For a Gaussian in log scale, zero centers its physical median at scale one. The existing 758 nm recipe uses 0.83255 in natural-log scale units. Record its origin as the mechanistic replay setting. A humidity error in kg/kg needs a documented conversion before it can supply a scale uncertainty. |
| CO₂ or another trace gas | A specified scalar VMR can define a uniform profile, or a scene field can supply the layer profile. Apply the fitted scale on the named pressure interval. | Use the supplied profile uncertainty only if its mapping to the fitted scale is defined. Layer-by-layer errors need a covariance model to produce a column uncertainty. |
| Solar and telluric Doppler | Read both L1B velocities in m/s. Positive spacecraft velocity toward the target gives the telluric factor `1 − v_spacecraft/c`. Positive Sun–target recession gives `1 + v_solar/c`. Solar lines use the product. | The current recipes use fixed geometry. Independent velocity corrections would need their own justified m/s uncertainties and a test of whether the spectra can distinguish them from calibration shift. |
| Instrument wavelength shift | Start at 0 pm for a calibrated window. After an accepted adjacent frame, center on that frame's fitted shift. Require convergence, the configured χ² criterion and the existing margin from shift bounds. | For the modern recipe, propagate `hypot(previous_posterior_sigma, 0.2 pm)`. At a gap, failed acceptance or fire-class change return to the base prior. The historical 757 nm recipe uses independent frames. |

For example, `FixedInput(PhysicalEstimate(OCOGeometry()))` resolves the two velocity quantities separately. A `FixedInput(PhysicalEstimate(OCOMeteorology()))` for `GasVMR("H2O")` returns dry VMR on the applicable layers. Dry-air column times that VMR supplies the water column used by spectroscopy. The `gas_reference` provider for a fitted log scale returns the scalar 0 after confirming a physical reference exists for the selected group. Its evidence points to the profile or prepared slant-column anchor.

### Example recipe

Example for a modern 758 nm retrieval. The existing flat `mean`, `sigma` and `walk_sigma` syntax remains a compatibility path.

```toml
[states.h2o758.prior]
kind = "gaussian"
center = { source = "physical_estimate", provider = "gas_reference" }
uncertainty = { source = "specified", value = 0.83255 }
reason = "Log-column uncertainty inherited from the mechanistic OCO replay"

[states.shift758.prior]
kind = "uninformative"
initial = 0.0

[states.shift758.sequence]
kind = "previous_accepted"
process_sigma = 0.2
accept_chi2 = 5.0
reason = "Inherited from mechanistic replay; validate process width on held-out orbits"
```

The state declares units, bounds and pressure interval once. The reason describes the choice and its evidence. Neither example constant establishes an instrument specification. `PhysicalEstimate` describes where a number came from and can be used for a fixed background or the center of a fitted Gaussian.

## Resolution, audit and rollout

1. **Parse once.** Store the typed prior and sequence policy on the state. Keep existing constructors and lower legacy recipes with their existing prepared-scene override rules. For explicit recipes, honor the named sources and reject conflicting legacy and explicit fields.
2. **Resolve and pack.** At preparation, align the physical references and base priors by sounding, footprint, layer, units and coordinate. Immediately before each solve, apply the sequence rule to footprint-local history. Pack effective mean, σ, starting value and lower/upper bounds in the solver's state order. For a flat prior, pass the finite initial value in the solver mean slot and `Inf` for σ; the audit record marks its statistical center as absent. Preserve scene-specific upper bounds and warm starts of other states (including H₂O re-expression about the new slant-column anchor). A warm start alone leaves the base prior intact. Shared states across windows receive one prior precision. For a walking shift, the variance sum assumes an independent Gaussian increment.
3. **Explain the fit.** Keep the configured rule, units, provider/version, input file hash and dataset, coordinate transformation and reason in run-level metadata. Per fitted state, record effective mean, σ, initial value, source of each value and, when applicable, previous sounding or reset reason. Reference shared definitions by compact IDs. A lazy `explain_prior(format, product, sounding_id, state)` can reconstruct the decisions from the product without reopening the input files.
4. **Verify science and throughput.** First replay the existing fixed Doppler, gas and shift cases with identical priors, masks, fitted values and history decisions on CPU and CUDA. Test missing estimates, out-of-range inputs, shared states, gaps and rejected frames. Measure end-to-end throughput and product size with provenance enabled. Resolve providers on the host outside the iterative solver. Retain JET and Aqua checks.
5. **Calibrate proposed uncertainties on held-out data.** Check signed departures and absolute departures in pm or state units. Normalize by prior σ only when finite. Split validation by held-out orbit or contiguous block. For a predictive uncertainty check, normalize independent innovations by their predicted variance including reference/measurement uncertainty and relevant correlations. A fitted departure divided by prior σ measures how far the solution moved; it does not establish prior coverage. Compare repeatability, posterior coverage against independent references when available, and SIF sensitivity across surface types, footprints and geometry. Any new solar- or spacecraft-velocity correction needs this check before becoming a science default.

## Validation of the implemented rules

The typed OCO recipe converged in all 234 fits across the four-orbit, 117-sounding [mechanistic replay](oco-sif-validation.md). Every shift-history decision agreed with the reference. Across both windows the largest state difference was 2.1 × 10⁻⁹ of its reference posterior standard deviation, and the largest spectrum difference was 3.0 × 10⁻¹⁰ detector standard deviations RMS. In the independent historical 757 nm run, all pre-existing science datasets agreed bit for bit across 512 soundings. The [historical benchmark](../examples/oco2/legacy/README.md#operational-throughput) records the I/O cost of the audit.
