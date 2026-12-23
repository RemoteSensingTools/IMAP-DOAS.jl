# Radiative transfer

IMAPDOAS uses Beer–Lambert transport for reflected and direct sunlight by
default. Select it explicitly in a science recipe with

```toml
[radiative_transfer]
model = "non_scattering"
```

In Julia, pass `radiative_transfer=NonScattering()` to `RetrievalModel`.
One transport model serves all windows. Select the execution device through
`prepare`, `retrieve` or `Run`. The selected transport appears in `inspect`
and in the product's global `radiative_transfer` attribute.

## Add a transport model

Define a subtype of `AbstractRadiativeTransfer` and implement two methods.
The first runs once per input window. The second builds a callable for each
solve and can allocate working arrays on its execution device.

```julia
prepare_transport(model::MyTransport, raw, window, context)
transport_evaluator(model::MyTransport, prepared, backend, context)
```

In `prepare_transport`, read and validate the physical inputs from the open
HDF5 group or in-memory dictionary `raw`. Return any data required later.
Copy HDF5 datasets while the file is open. The preparation context supplies
`wavelength_nm`, `absorption_wavelength_nm` and `pressure_hpa` in physical
units. Its `optical_depth` dictionary gives dimensionless vertical optical
depths by species as wavelength × layer matrices. Each species includes the
original layers before the non-scattering model sums them. The context also
provides `states`, `precision`, `backend`, `soundings`, `frame`, `footprint`,
`sounding_id` and `is_fire`. Read additional fields for scattering, boundaries,
geometry and source terms from the input format used by the adapter. A dataset
with a name [the scene format](../scene.md) does not list is an error, unless
the adapter declares it: `IMAPDOAS.scene_datasets(::MyTransport) = ("aerosol_depth",)`.

In `transport_evaluator`, the prepared input is the value returned by the
first method. Check the active `context.window` and `context.states` for
supported geometry, emission planes, calibration and gas state types. Bind
nonlinear coordinates using `context.state_ids`, the state ordering across
the whole fit group. Use `context.columns` to select source soundings in the
requested order. The context arrays are on the host. A device adapter can
copy the inputs it uses to its device during evaluator construction. An
adapter can support CPU simulation by providing a `CPU()` evaluator.

The evaluation context's `wavelength_nm`, `absorption_wavelength_nm` and
`solar_wavelength_nm` are centered on `grid_center_nm`. To apply detector
calibration, add the fitted `Shift` and any positive-order
`WavelengthCalibration` terms to the fine sampling wavelength. The
calibration terms are powers of the centered fine wavelength divided by
`half_width_nm`. Both types of coefficient are fitted in pm and their
contribution is converted to nm before adding it. The telluric and solar rest-frame coordinates are
then `(shifted + offset_nm) / factor` with, for each sounding,
`telluric_offset_nm` and `telluric_doppler_factor` for the telluric frame and
`solar_offset_nm` and `solar_to_instrument_doppler_factor` for the solar frame. A
factor maps a rest-frame wavelength to the instrument, `λ_obs = factor ·
λ_rest`: `telluric_doppler_factor` is the scene's `telluric_doppler_factor`
`D_t`, while `solar_to_instrument_doppler_factor` is the product `D_t · D_s` with the
scene's `solar_doppler_factor` `D_s`. Each offset is `grid_center_nm (1 −
factor)`, so on centered wavelengths the rest-frame wavelength is
`(observed + offset) / factor`, which for absolute wavelengths is
`λ_rest = λ_obs / factor`.
Apply any fitted solar stretch to the absolute solar
wavelength. The state matrix holds the solver's fitted coordinates, which
differ from the reported ones by the state kind's `fitted_origin`: a solar
stretch `s` arrives as `δ = s − 1`, which Float32 resolves near zero, so the
stretched wavelength is `(1 + δ) λ`. Every other state kind has origin zero. The context also supplies `solar` on the solar grid, the SIF shape
`emission_shape` on its own centered grid (`emission_wavelength_nm`), and the
slant air masses of the two legs, `incident_airmass` and `viewing_airmass`. `spectral_interpolant` is the recipe's interpolation scheme; an
adapter that interpolates the tabulated inputs to shifted or stretched
wavelengths can use it, with `bracket` and `interpolant_value`, to match the
non-scattering model.

### Evaluator contract

Return `evaluate!(fine, state)`. In each call, fill `fine`, with axes
fine wavelength × radiance column × selected sounding, using the supplied
nonlinear state matrix of state × selected sounding. The arrays live on the
execution backend. Fill these columns in order on every call.

1. For `BeforeILS()`, supply the reflected-radiance response to each
   polynomial coefficient, in increasing order from zero to
   `context.polynomial_order`. For `AfterILS()`, supply only the unit
   reflected beam. The detector calculation applies the detector-space
   continuum to the convolved reflected beam. Wavelength polynomial
   coordinates are the centered telluric wavelength divided by
   `context.half_width_nm`. To evaluate a basis on that coordinate, use
   `IMAPDOAS.basis_value(window.polynomial.basis, order, x)`.
2. When active, supply a unit SIF radiance response and then a unit potassium
   area response. Propagate surface emission from its source plane. Apparent
   emission represents a sensor-level radiance above the atmosphere. Its
   pre-convolution template has unit atmospheric transmission.
3. Fill the last column with additive path radiance at the current nonlinear
   state, in the scene radiance units. Write zero here for zero path
   radiance. This column has no fitted linear amplitude.

IMAPDOAS uses its common ILS operator on all columns once. The detector
prediction is the linear combination of the detector response columns plus
the convolved path radiance. The path radiance is independent of the
continuum coefficients. An adapter that models polarization must deliver
scalar radiance in the instrument's measured polarization before convolution.
The solver differentiates both the response columns and the additive term
with respect to nonlinear states.

This interface fits exactly separable linear coefficients plus a
nonlinear-state-dependent affine term. It requires `RadianceSpace()`.
Alternative transport currently requires a recipe without potassium
screening. The default Beer–Lambert model also supports the historical
log-radiance fit through its own affine offset. Multiple-scattering models
whose surface reflectance requires a nonlinear state need a more general
inversion interface.

To accept a new TOML tag, extend
`parse_radiative_transfer(::Val{:your_tag}, table, directory)`.
Validate every key, resolve relative inputs from `directory` and return
the typed model. Extend `transport_name` to record a stable model name.
The analytic two-layer slab in `test/transport.jl` demonstrates preparation,
independent path and surface emission calculations, and inversion with both
continuum placements.

```sh
julia --project=. -e 'using Pkg; Pkg.test(test_args=["transport.jl"])'
```

A typed SIF shape can have its own sampling grid. Its coordinates are
`emission_wavelength_nm` relative to `grid_center_nm`. Evaluate the
template there at the telluric wavelength. Detector offsets are appended
by the common detector code after convolution.
