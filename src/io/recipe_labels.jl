# Recipe and run labels and the types they select: state kinds, the window options
# (continuum placement, fit space, emission plane, instrument response, optical path),
# and the solver (`SOLVERS`), compute backend (`BACKENDS`) and precision (`PRECISIONS`)
# of a recipe or run, each table built from its name function where the type has one.

"""
    state_kind_label(kind)

Product label of a nonlinear state kind (the `kinds` dataset), in snake case:
the recipe `kind` name, or for kinds built from other recipe keys, the name of
that construction. Labels are defined per kind type by `kind_label`, so a new
state kind (including one defined outside the package) adds a
`kind_label(::Type{NewKind})` method; a kind without one is a `MethodError`.
"""
state_kind_label(kind::StateKind) = kind_label(typeof(kind))
kind_label(::Type{GasScale}) = "scale"
kind_label(::Type{GasLogScale}) = "log_scale"
kind_label(::Type{RelativeSIF}) = "relative_sif"
kind_label(::Type{Shift}) = "shift"
kind_label(::Type{WavelengthCalibration}) = "wavelength_calibration"
kind_label(::Type{SolarStretch}) = "solar_stretch"
kind_label(::Type{ResidualSolarVelocity}) = "residual_solar_velocity"
kind_label(::Type{ResidualAtmosphericVelocity}) = "residual_atmospheric_velocity"
kind_label(::Type{PotassiumWidth}) = "potassium_width"
kind_label(::Type{ReflectorPressure{PhysicalReflectorPressure}}) = "reflector_pressure"
kind_label(::Type{ReflectorPressure{EffectiveOxygenPath}}) = "effective_oxygen_path_pressure"
kind_label(::Type{ProfileMode}) = "profile_mode"
kind_label(::Type{ArchivedOCOSubcolumn}) = "archived_oco_subcolumn"

"""
Recipe `kind` label => state kind type, for the kinds a `[states.<id>]` table
selects directly (profile modes and archived subcolumns come from
`[gas_profiles]`). The labels are the `kind_label` of each type;
`recipe_state_kind` builds the kind from the state table.
"""
const STATE_KINDS = label_table(kind_label, (GasScale, GasLogScale, RelativeSIF, Shift, WavelengthCalibration,
    SolarStretch, ResidualSolarVelocity, ResidualAtmosphericVelocity, PotassiumWidth, ReflectorPressure{PhysicalReflectorPressure},
    ReflectorPressure{EffectiveOxygenPath}))

"""
    recipe_state_kind(K, table, path)

The state kind of type `K` built from its `[states.<id>]` table; kinds with
parameters read them here (`order`, `maximum_pressure_factor`).
"""
recipe_state_kind(::Type{K}, table, path) where K<:StateKind = K()
recipe_state_kind(::Type{WavelengthCalibration}, table, path) = WavelengthCalibration(required(table,"order",path))
recipe_state_kind(::Type{ReflectorPressure{EffectiveOxygenPath}}, table, path) =
    ReflectorPressure(EffectiveOxygenPath(get(table,"maximum_pressure_factor",DEFAULT_MAXIMUM_PRESSURE_FACTOR)))
recipe_state_kind(::Type{ReflectorPressure{PhysicalReflectorPressure}}, table, path) = ReflectorPressure()
"""State-table keys that only one state kind accepts, with that kind's type."""
const KIND_SPECIFIC_STATE_KEYS = ("maximum_pressure_factor" => ReflectorPressure{EffectiveOxygenPath},
                                  "order" => WavelengthCalibration)
# Recipe and product label of each window option; the lookup tables below are built from them.
placement_name(::BeforeILS) = "pre_ils"
placement_name(::AfterILS) = "post_ils"
fit_space_name(::RadianceSpace) = "radiance"
fit_space_name(::LogRadianceSpace) = "log_radiance"
emission_name(::NoEmission) = "none"
emission_name(::ApparentSIF) = "apparent"
emission_name(::SurfaceSIF) = "surface"
const CONTINUUM_PLACEMENTS = label_table(placement_name, (BeforeILS(), AfterILS()))
const FIT_SPACES = label_table(fit_space_name, (RadianceSpace(), LogRadianceSpace()))
const EMISSION_PLANES = label_table(emission_name, (NoEmission(), ApparentSIF(), SurfaceSIF()))
const RESPONSE_SOURCES = Dict("prepared" => PreparedResponse(), "measured" => MeasuredResponse())
const OPTICAL_PATHS = Dict("reflected_sun" => ReflectedSun(), "direct_sun" => DirectSun())
const SOLVERS = Dict("safeguarded_gauss_newton" => OE.SafeguardedGaussNewton, "gauss_newton" => OE.GaussNewton)
const BACKENDS = Dict("cpu" => CPU(), "cuda" => NVIDIA(), "cuda_footprint" => NVIDIA(FootprintConvolution()))
const PRECISIONS = Dict("Float32" => Float32, "Float64" => Float64)
