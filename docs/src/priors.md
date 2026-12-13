# Choosing and tracing a prior

A prior belongs to a retrieval coordinate. For example, the reference CO₂ profile is a dry-air mole fraction by layer. The fitted quantity in the bundled example is a single dimensionless multiplier of that profile. A multiplier of 1 reproduces the reference. Its uncertainty of 0.4 describes the multiplier and comes from the example recipe.

## Specify a state prior

The bundled spectroscopy recipe expresses those choices in TOML.

```toml
[states.co2_scale]
kind = "scale"
species = "CO2"

[states.co2_scale.prior]
kind = "gaussian"
center = { source = "physical_estimate", provider = "gas_reference" }
uncertainty = { source = "specified", value = 0.4 }
reason = "Illustrative 40% standard deviation on the multiplier of the two-layer CO2 profile"
```

Use `source = "scene_field"` and `path = "…"` for a required scalar field within the window. Use `source = "specified"` for a configured number. Both take an optional `unit` matching the state. A physical provider may supply its own uncertainty, in which case a Gaussian can omit the separate uncertainty source. A Gaussian must resolve to a positive finite standard deviation. For `log_scale`, the identity value is zero and σ is measured in natural-log units.

For a calibrated wavelength shift, this recipe starts each sequence with zero prior precision. Once the previous frame on that footprint passes the retrieval quality tests, its posterior supplies the next center and uncertainty.

```toml
[states.shift758]
kind = "shift"
unit = "pm"
lower = -5.0
upper = 5.0

[states.shift758.prior]
kind = "uninformative"
initial = 0.0

[states.shift758.sequence]
kind = "previous_accepted"
process_sigma = 0.2
accept_chi2 = 5.0
reason = "Reproduce the mechanistic OCO per-frame shift setting"
```

The propagated σ is `hypot(previous_posterior_sigma, process_sigma)`. A gap, rejected previous fit or change of fire class resets the prior. The state can also receive a numerical warm start. A previous whole-column H₂O log scale is re-expressed at the current slant-column anchor. A pressure-subgroup log scale is carried directly. Both keep the current H₂O statistical prior. A shared state receives one prior precision in a joint fit.

### Continue a native OCO sequence

Native run products with a recorded recipe and a `previous_accepted` state contain a sequence checkpoint. Keep the first segment's product. Set `continue_from` below `[oco]` in the next run file and give that segment its own output path. The next run reads the checkpoint in its own product format, so keep the `[product]` format of the first segment.

```toml
[oco]
l1b = "oco2_l1b.h5"
met = "oco2_met.nc4"
frames = [33, 34, 35]
continue_from = "frames_1_to_32.nc"
```

Use the same L1B and Met contents, science recipe, spectroscopy, solar files, fixed inputs, sampling and precision. The checkpoint checks the source fingerprints of IMAPDOAS, OptimalEstimationRetrievals, AtmosphericAbsorption and InstrumentOperator. Worker count, backend and selected footprints can change. Use the same backend for bitwise replay. Each selected footprint must start after its last processed frame. You can skip frames and return to footprints left untouched in earlier segments. Previously processed frames retain their original catalog fire flags. New fire IDs can be supplied for unprocessed soundings.

The global attribute `sequence_checkpoint_toml` records processed frame intervals, the last fit frame and sounding ID, the acceptance and fire flags, and the available posterior for each walking state. A whole-column H₂O log coordinate is stored as an absolute log slant column and converted to the next sounding's anchor when used. Warm starts are stored in the fitted coordinates, so a solar stretch `s` is stored as `δ = s − 1` (checkpoint version 2); a version-1 checkpoint, which stored `s`, is converted on reading, although its software hashes no longer match the bindings of a newer build. The usual gap, rejection and fire transitions still apply. `sequence_checkpoint_sha256` holds its SHA-256, which the next run checks before it reads the checkpoint. The new product includes the predecessor path (`sequence_continued_from`) and checkpoint SHA-256 (`sequence_predecessor_sha256`). Continuation requires a product with a checkpoint. Historical products remain available for ordinary inspection.

Fixed physical inputs have a different role. The OCO reader gets water vapor from Met specific humidity and the two velocities from L1B sounding geometry. Positive Sun–target recession gives the factor `1 + v/c`; positive spacecraft motion toward the target gives `1 − v/c`. Both act on solar lines. The velocities enter as data. In `[oco.gas_vmr]`, a scalar such as `CO2 = 0.00042` specifies a uniform dry profile. The output's `native_fixed_inputs_toml` attribute records the actual gas and velocity sources. A prepared scene can instead supply `solar_relative_velocity_m_s` and `spacecraft_los_velocity_m_s`, or its existing Doppler factors. The statistical shift prior above governs the remaining wavelength-calibration correction.

A native gas can also use a pressure table. For example, specify the columns and units of the archived OCO-2 CO₂ profile in the run file.

```toml
[oco.gas_vmr.CO2]
source = "physical_estimate"
provider = "pressure_table_vmr"
file = "usstandar_co2_new.dat"
pressure_unit = "hPa"
vmr_unit = "ppm"
pressure_column = 3
vmr_column = 5
sha256 = "bc7999f614c2009055dcf428e9312527e2cdfa83cc26b1b22dcb4df80b014bb1"
```

Paths resolve from the run file. The table accepts ascending or descending distinct pressure nodes, with `hPa` or `Pa` for pressure and `ppm` or `1` for dry mole fraction. Column indices are one-based and default to 1 for pressure and 2 for mole fraction. Each layer uses the node at or immediately below its pressure. An exact node uses the value at that node. Outside the table the nearest endpoint applies. The same evaluated dry mole fractions supply spectroscopy and the retrieval's reference vertical column. The run records the units, columns and SHA-256 of the file it used. Providing `sha256` also verifies the input bytes before the retrieval starts. The native water vapor profile still comes from Met.

## Read the evidence

This example runs when the manual is built.

```@example prior
using IMAPDOAS
r = read_run(joinpath(pkgdir(IMAPDOAS),"examples","spectroscopy","run.toml"))
mktempdir() do dir
    format = IMAPDOAS.RetrievalIO.CDF5()
    job = Run(r.recipe; scene=r.scene, output=joinpath(dir,"co2.nc"), product=ColumnarOutput(format; omit=()))
    a = explain_prior(format, run_retrieval(job), "co2_scale"; sounding_index=1)
    @assert a.center == 1 && a.sigma == 0.4 && isapprox(a.fitted,1.04; atol=1e-3) # hide
    (; a.base_center_source, a.center, a.sigma, a.initial, a.fitted)
end
```

`explain_prior(format, file, state; sounding_index)` reads a columnar product in `format`. It needs the per-row prior trace, which the default product leaves out; keep it with `omit = []` in the run file's `[product]` table, or `ColumnarOutput(format; omit=())` in Julia. For a native run use `explain_prior(format, file, sounding_id, "shift758")`. Inspect `base_center`, `base_sigma`, `center`, `sigma`, `rule` and `sequence_status`. A flat prior reports `center === nothing` and `sigma == Inf`. `initial` and `initial_source` report the optimizer starting value and its origin, including a previous posterior or a width selected by the potassium screen. `previous_frame` and `previous_sounding_id` identify the history used or considered. A zero identifier indicates that the identifier was unavailable. `provenance` contains the recorded input hashes. `posterior_sigma` has the Float32 precision of the stored column. These queries read only the result file.

To see how far an orbit moved from its priors, run the following command on a native product.

```sh
julia --project=. examples/oco2/native/summarize_priors.jl orbit.nc prior_departures.tsv
```

The table groups converged fits by window, state and prior decision. It reports the signed median and 95th percentile absolute departure in the state's units, and the 95th percentile absolute departure divided by each sounding's prior standard deviation. The base prior comes from the current sounding. The applied prior can incorporate the preceding accepted fit. An uninformative prior has no statistical center, so only the distribution of fitted coordinates is reported for that row. Fixed solar and viewing Doppler factors enter the forward model separately from the fitted wavelength correction in pm.

For OCO-2 nadir orbit 37333a, the median departures from the preceding accepted shift were +0.0017 pm at 758 nm and +0.0006 pm at 770 nm. The 95th percentile absolute departures were 0.348 and 0.394 pm (1.37 and 1.75 applied prior standard deviations). These statistics cover 7,360 and 7,500 converged fits with a walking prior.

The historical four-window recipe on orbit 58704a uses independent, uninformative detector shifts. Median fitted shifts were +0.658 pm at 757 nm and +0.079 pm at 771 nm. The independent 771 nm solar stretch departed from unity by at most 1.70 × 10⁻⁶ in 95% of the 52,976 converged fits. The archived gas priors exert very different constraints across bands. On 52,558 converged strong-band fits, the first two CO₂ scale factors had median departures of +0.034 and +0.012 from unity, with an applied prior σ of 0.01 each. Their 95th percentile absolute departures reached 15.1σ and 65.7σ. These figures include cloudy scenes. The corresponding weak-band departures stayed below 0.023σ at the 95th percentile across 47,064 converged fits.

Cloud conditions matter when interpreting the Met prior. The table uses an exact sounding-ID match to the operational IDP cloud screen and requires both native and golden quality flags to be zero. Pressure is the **effective reflecting pressure** minus Met surface pressure. Water is the natural log of the fitted column divided by its Met reference. IDP classes 2–3 contribute very few soundings on this orbit.

| IDP scene | 770 nm pairs | Median pressure departure (hPa) | 758 nm pairs | Median log water scale |
|---|---:|---:|---:|---:|
| Clear or probably clear | 15 | −2.23 | 17 | −0.131 |
| Cloudy or probably cloudy | 4,803 | −201.98 | 4,843 | −0.388 |

## Extend a physical estimate

Implement `estimate(::PhysicalEstimate{YourProvider}, state, context::PreparedPriorContext)`. Return a named tuple with `value`, `units`, `origin` and, when justified, `uncertainty` in the same coordinate. The origin can be a string or a named tuple with `source` and optional `field` and `transformation`. Compute the estimate during preparation so CPU and GPU fits receive the same numerical arrays. External profile uncertainties need an explicit transformation to the fitted scale, including covariance assumptions when aggregating layers.

Register a TOML provider with `parse_provider(::Val{:your_provider}, table, directory)`. The `directory` is the recipe directory for fitted priors and the run TOML directory for `[oco.gas_vmr]`. Existing two-argument factories remain supported. Validate the provider's fields and load relative files from `directory` while constructing the provider.

Implement `provider_provenance(provider::YourProvider)` to record resolved options and external inputs. Return a dictionary with string keys and TOML-compatible values. For an external calibration file, record the absolute path and a SHA-256 digest of the bytes used to construct the provider. The default contributes an empty dictionary.

```julia
using IMAPDOAS, SHA

struct FileShiftCenter
    file::String
    digest::String
    offset_pm::Float64
end

function IMAPDOAS.parse_provider(::Val{:file_shift_center}, table, directory)
    Set(keys(table)) == Set(("source", "provider", "file")) ||
        throw(ArgumentError("file_shift_center requires a file"))
    path = normpath(joinpath(directory, table["file"]))
    bytes = read(path)
    digest = bytes2hex(sha256(bytes))
    return FileShiftCenter(path, digest, parse(Float64, strip(String(bytes))))
end

function IMAPDOAS.estimate(source::PhysicalEstimate{FileShiftCenter}, state::State,
                          context::PreparedPriorContext)
    state.kind isa Shift || throw(ArgumentError("file_shift_center requires a shift state"))
    a = source.provider
    return (; value=a.offset_pm, units="pm",
            origin=(; source="calibration_file", field=basename(a.file)))
end

IMAPDOAS.provider_provenance(a::FileShiftCenter) =
    Dict("file"=>a.file, "sha256"=>a.digest, "offset_pm"=>a.offset_pm)
```

Use `center = { source = "physical_estimate", provider = "file_shift_center", file = "calibration/offset_pm.txt" }` in a Gaussian prior with a separately specified uncertainty. A custom native trace-gas provider uses `estimate(::PhysicalEstimate{YourProvider}, ::GasVMR, ::GasProfileContext)` and must return one dimensionless dry mole fraction per active layer. Native H₂O continues to use Met specific humidity.

Legacy flat `mean` and `sigma` fields continue to honor existing scene overrides. An explicit `prior` uses the sources it names. Old result files contain their original numerical outputs; source-level explanations require a product written with prior tracing.
