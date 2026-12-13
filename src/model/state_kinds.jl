# Nonlinear state kinds (gas scales, shift, wavelength calibration, solar stretch and
# velocity, residual atmospheric velocity, K I width, reflector pressure, profile modes)
# and their units, bounds, steps and default priors.

abstract type StateKind end
"""Multiplicative scale on a gas prior profile."""
struct GasScale <: StateKind end
"""
Natural logarithm of a multiplicative gas scale. A zero state reproduces the prior profile.

```jldoctest
julia> IMAPDOAS.scale(GasLogScale(), 0.0)
1.0
```
"""
struct GasLogScale <: StateKind end
"""Pressure-bin edges (hPa) for independently scaled portions of a reference gas profile."""
struct PressureLayers
    edges_hpa::Vector{Float64}
    function PressureLayers(edges)
        p = collect(Float64,edges)
        length(p)>=2 && all(isfinite,p) && first(p)>=0 && all(>(0),diff(p)) ||
            throw(ArgumentError("pressure edges must be finite, nonnegative and strictly increasing"))
        new(p)
    end
end

"""
    ArchivedOCOSubcolumns(intervals)

Whole-layer groups from archived OCO IMAP. Each `[lower, upper]` is an
inclusive fraction of the bottom full-level pressure for that gas. Intervals
can share endpoints. Use with `GasProfile` to fit group reference multipliers.
"""
struct ArchivedOCOSubcolumns
    fractions::Vector{Tuple{Float64,Float64}}
    function ArchivedOCOSubcolumns(intervals)
        bounds = Tuple{Float64,Float64}[interval(x,"OCO pressure fractions") for x in intervals]
        !isempty(bounds) && all(b -> 0 <= first(b) < last(b) <= 1,bounds) ||
            throw(ArgumentError("OCO pressure fractions must lie in [0, 1]"))
        ordered = sort(bounds)
        all(i -> last(ordered[i-1]) <= first(ordered[i]),2:length(ordered)) ||
            throw(ArgumentError("OCO pressure intervals can overlap only at their endpoints"))
        return new(bounds)
    end
end

struct ArchivedOCOSubcolumn <: StateKind
    fractions::Tuple{Float64,Float64}
end

"""Fractional VMR perturbation modes, one row per pressure interval and one column per fitted amplitude."""
struct ProfileModes
    pressure_edges_hpa::Vector{Float64}
    vectors::Matrix{Float64}
    function ProfileModes(edges,vectors::AbstractMatrix)
        p = PressureLayers(edges).edges_hpa
        U = Matrix{Float64}(vectors)
        size(U,1)==length(p)-1 && 0<size(U,2)<=size(U,1) && all(isfinite,U) &&
            rank(U)==size(U,2) || throw(ArgumentError("profile modes need independent finite columns, one row per pressure interval"))
        new(p,U)
    end
end

struct ProfileMode <: StateKind
    basis::ProfileModes
    index::Int
end

"""Signed apparent fluorescence offset relative to the log-continuum radiance."""
struct RelativeSIF <: StateKind end
"""Residual wavelength shift in picometers."""
struct Shift <: StateKind end
"""Detector wavelength calibration coefficient in pm for a positive monomial order."""
struct WavelengthCalibration <: StateKind
    order::Int
    function WavelengthCalibration(order)
        order isa Integer && !(order isa Bool) && 0 < order <= typemax(Int) ||
            throw(ArgumentError("wavelength calibration order must be a positive integer; use Shift for order zero"))
        return new(order)
    end
end
"""Solar-only scale of absolute vacuum wavelength, with 1 preserving the fixed Doppler mapping."""
struct SolarStretch <: StateKind end

"""Solar-only LOS velocity correction in m/s. Positive recession redshifts solar lines."""
struct ResidualSolarVelocity <: StateKind end

"""
    ResidualAtmosphericVelocity()

Effective velocity in m/s of the absorbing air relative to the surface (the
target frame of the telluric Doppler factor `D_t` of the geometry), signed so
that a positive value redshifts the gas lines seen by the instrument: a gas
line at rest wavelength `λ_rest` is observed at `D_t (1 + v/c) λ_rest`. Only
the gas optical depths move; the solar spectrum, the SIF shape, the K I line
and the continuum are unaffected by it. In velocity units, it is the
displacement of the gas lines relative to the solar lines and the detector,
whatever its cause (see the retrieval manual). Recipe kind
`"residual_atmospheric_velocity"`.
"""
struct ResidualAtmosphericVelocity <: StateKind end

const SolarWavelengthState = Union{SolarStretch,ResidualSolarVelocity}

"""
    AtmosphericVelocityDefaults(center_m_s, sigma_m_s, step_m_s)

Defaults of `ResidualAtmosphericVelocity`, in m/s: the center and standard
deviation of the Gaussian prior a recipe state without a prior receives, and
the state's finite-difference step. `ATMOSPHERIC_VELOCITY_DEFAULTS` holds them,
read from `src/parameters/atmospheric_velocity.toml`, which justifies each value.
"""
struct AtmosphericVelocityDefaults
    center_m_s::Float64
    sigma_m_s::Float64
    step_m_s::Float64
end
function atmospheric_velocity_defaults(table, path)
    names = ("center_m_s","sigma_m_s","step_m_s")
    fields(table, names, path)
    center, sigma, step = (finite_m_s(required(table,key,path),"$path.$key") for key in names)
    sigma > 0 && step > 0 || throw(ArgumentError("$path needs positive sigma_m_s and step_m_s"))
    return AtmosphericVelocityDefaults(center,sigma,step)
end
finite_m_s(x::Real,path) = isfinite(x) ? Float64(x) : throw(ArgumentError("$path must be finite"))
finite_m_s(x,path) = throw(ArgumentError("$path must be a number in m/s"))
# A TOML boolean is a Julia `Real` but not a velocity.
finite_m_s(x::Bool,path) = finite_m_s(string(x),path)
const ATMOSPHERIC_VELOCITY_DEFAULTS_PATH = joinpath(@__DIR__, "..", "parameters", "atmospheric_velocity.toml")
include_dependency(ATMOSPHERIC_VELOCITY_DEFAULTS_PATH)
"""Defaults of the residual atmospheric velocity state (`src/parameters/atmospheric_velocity.toml`)."""
const ATMOSPHERIC_VELOCITY_DEFAULTS =
    atmospheric_velocity_defaults(parsefile(ATMOSPHERIC_VELOCITY_DEFAULTS_PATH),"src/parameters/atmospheric_velocity.toml")

"""Solar stretch of the fixed Doppler mapping: the origin of its fitted coordinate."""
const SOLAR_STRETCH_ORIGIN = 1.0

"""
    fitted_origin(kind) -> Float64

Origin of the coordinate in which a state of `kind` is fitted: the solver,
forward model and Jacobian see `value - fitted_origin(kind)`, while recipes,
priors, bounds and products use `value`. The solar stretch `s` is fitted as
`δ = s - 1`, because Float32 spaces `s` by 1.2 × 10⁻⁷ just above one
(36 m/s of Doppler velocity; 6 × 10⁻⁸, 18 m/s, just below one), while it
resolves `δ` to its own relative precision.
"""
fitted_origin(::StateKind) = zero(Float64)
fitted_origin(::SolarStretch) = SOLAR_STRETCH_ORIGIN

"""
    recession_delta(v) -> δ

Relative change `δ = 1/(1 + v/c) - 1 = -v/(c + v)` of a rest-frame wavelength
for a residual line-of-sight recession `v` (m/s) of the source or absorber:
the rest wavelength sampled at an observed wavelength `λ` is `λ (1 + δ)`.
Carried as `δ` rather than as the factor `1 + δ`, it keeps its own relative
precision in Float32 (`δ ≈ -3.3 × 10⁻⁸` for 10 m/s, below `eps(1f0)`).
"""
recession_delta(value) = -value/(oftype(value,SPEED_OF_LIGHT_M_S)+value)
"""Derivative `dδ/dv = -c/(c + v)²` of [`recession_delta`](@ref), per m/s."""
function recession_delta_derivative(value)
    c = oftype(value,SPEED_OF_LIGHT_M_S)
    return -c/(c+value)^2
end

# Relative change of the solar wavelength for the fitted coordinate of the state.
solar_wavelength_delta(::SolarStretch, δ) = δ
solar_wavelength_delta(::ResidualSolarVelocity, value) = recession_delta(value)

function solar_scale_limits(kind::SolarStretch,lower,upper,::Type{T}) where T
    origin = fitted_origin(kind)
    δlo, δhi = T(lower-origin), T(upper-origin)
    -one(T) < δlo < δhi < Inf ||
        throw(ArgumentError("solar stretch requires distinct finite positive bounds in $T precision"))
    # Enclose the configured and the working-precision fitted bounds.
    working_scale(δ) = origin+Float64(solar_wavelength_delta(kind,δ))
    return min(lower,working_scale(δlo)), max(upper,working_scale(δhi))
end

solar_scale_limits(::ResidualSolarVelocity,lower,upper,::Type{T}) where T =
    recession_scale_limits(lower,upper,T,"residual solar velocity")

"""
    recession_scale_limits(lower, upper, T, name) -> (lo, hi)

Bounds of the rest-frame wavelength scale `1 + recession_delta(v)` over the
velocity bounds `lower`, `upper` (m/s), enclosing both the exact scales and
those of velocities rounded to the working precision `T`. `name` labels the
state in errors.
"""
function recession_scale_limits(lower,upper,::Type{T},name) where T
    -T(SPEED_OF_LIGHT_M_S) < T(lower) < T(upper) < Inf ||
        throw(ArgumentError("$name requires distinct finite bounds in $T precision"))
    nominal_scale(v) = SPEED_OF_LIGHT_M_S/(SPEED_OF_LIGHT_M_S+v)
    working_scale(v) = 1+Float64(recession_delta(T(v)))
    # The scale decreases with recession. Enclose both exact configured
    # and working-precision endpoints before padding the wavelength grid.
    lo = prevfloat(min(nominal_scale(upper),working_scale(upper)))
    hi = nextfloat(max(nominal_scale(lower),working_scale(lower)))
    0 < lo < hi < Inf ||
        throw(ArgumentError("$name needs finite positive wavelength scale bounds in $T"))
    return lo,hi
end

"""
    absorption_scale_limits(kind, lower, upper, T) -> (lo, hi)

Bounds of the scale from the geometric telluric wavelength to the wavelength
at which the gas optical depths are sampled, for a state of `kind` that moves
the absorption wavelength (`moves_absorption_wavelength`) with bounds `lower`,
`upper`, in working precision `T`.
"""
absorption_scale_limits(::ResidualAtmosphericVelocity,lower,upper,::Type{T}) where T =
    recession_scale_limits(lower,upper,T,"residual atmospheric velocity")

abstract type ReflectorPressurePolicy end
struct PhysicalReflectorPressure <: ReflectorPressurePolicy end

"""
    EffectiveOxygenPath(maximum_pressure_factor=DEFAULT_MAXIMUM_PRESSURE_FACTOR)

Allow a reflecting-pressure state above the Met surface pressure as a dry O₂
optical-path extension. Fixed H₂O contributes only within the physical
atmosphere. The upper state bound may not exceed the given multiple of the Met
surface pressure.
"""
struct EffectiveOxygenPath <: ReflectorPressurePolicy
    maximum_pressure_factor::Float64
    function EffectiveOxygenPath(factor=DEFAULT_MAXIMUM_PRESSURE_FACTOR)
        factor isa Real && isfinite(Float64(factor)) && Float64(factor) > 1 ||
            throw(ArgumentError("effective O₂ maximum pressure factor must be finite and greater than one"))
        new(factor)
    end
end

"""Reflecting boundary pressure in hPa, limited to the Met surface by default."""
struct ReflectorPressure{P<:ReflectorPressurePolicy} <: StateKind
    policy::P
end
ReflectorPressure() = ReflectorPressure(PhysicalReflectorPressure())
effective_oxygen_path(::StateKind) = false
effective_oxygen_path(::ReflectorPressure{EffectiveOxygenPath}) = true
reflector_limit(::ReflectorPressure{PhysicalReflectorPressure}, pressure) = pressure
reflector_limit(kind::ReflectorPressure{EffectiveOxygenPath}, pressure) =
    kind.policy.maximum_pressure_factor * pressure
"""Intrinsic Lorentz half-width at half maximum of the terrestrial potassium line, in picometers."""
struct PotassiumWidth <: StateKind end

const GasProfileState = Union{GasScale,GasLogScale,ProfileMode,ArchivedOCOSubcolumn}

"""Role of a state kind that leaves the detector wavelengths unchanged."""
struct FixedDetectorWavelength end
"""
    detector_wavelength_role(kind)

How a state kind acts on the detector wavelengths: `FixedDetectorWavelength()`,
or the kind itself for a term of the detector calibration polynomial (`Shift`,
`WavelengthCalibration`). The spectral support (`detector_calibration_bounds_nm`
in solar.jl) and the quick K I screen (`add_calibration!` in quick_potassium.jl)
dispatch on it. There is no fallback: every state kind, including one defined
outside the package, declares its role, so a new kind that moves detector
wavelengths cannot be ignored there by mistake.
"""
detector_wavelength_role(::Union{GasProfileState,RelativeSIF,SolarStretch,ResidualSolarVelocity,
                                 ResidualAtmosphericVelocity,ReflectorPressure,PotassiumWidth}) = FixedDetectorWavelength()
detector_wavelength_role(kind::Union{Shift,WavelengthCalibration}) = kind

"""
    reshapes_detector_grid(role) -> Bool

Whether a detector-wavelength role changes the spacing of the detector
wavelengths, not only their position: true for a pixel-dependent calibration
term (`WavelengthCalibration`), false for `FixedDetectorWavelength` and the
rigid `Shift`. A window with such a state checks that its calibration keeps the
wavelength mapping monotonic (`detector_calibration_bounds_nm`), pads the
rest-frame support for reduced precision (`rest_support_margin`) and checks
the solar table's support. There is no fallback, so a new role must answer.
"""
reshapes_detector_grid(::FixedDetectorWavelength) = false
reshapes_detector_grid(::Shift) = false
reshapes_detector_grid(::WavelengthCalibration) = true
"""Whether any of `states` reshapes the detector grid (`reshapes_detector_grid` of its `detector_wavelength_role`)."""
calibrates_detector_grid(states) = any(s -> reshapes_detector_grid(detector_wavelength_role(s.kind)), states)

"""
    moves_solar_support(kind) -> Bool

Whether a state of `kind` makes a window check that its prepared solar table
covers the solar spectral support (`solar_spectral_support` in solar.jl): the
solar wavelength states, which scale the solar rest-frame wavelengths
(`moves_solar_wavelength`), and every kind whose detector-wavelength role
reshapes the detector grid (`reshapes_detector_grid`). A rigid `Shift` also
moves the sampled solar wavelengths but does not start the check by itself;
once it runs, the support includes the shift bounds.
"""
moves_solar_support(kind) = moves_solar_wavelength(kind) || reshapes_detector_grid(detector_wavelength_role(kind))
"""
    moves_solar_wavelength(kind) -> Bool

Whether `kind` scales the solar rest-frame wavelengths (the solar wavelength
states, `SolarWavelengthState`). There is no fallback, so a new kind must answer.
"""
moves_solar_wavelength(::SolarWavelengthState) = true
moves_solar_wavelength(::Union{GasProfileState,RelativeSIF,Shift,WavelengthCalibration,
                               ResidualAtmosphericVelocity,ReflectorPressure,PotassiumWidth}) = false
"""
    moves_absorption_wavelength(kind) -> Bool

Whether `kind` scales the wavelength at which the gas optical depths are
sampled relative to the geometric telluric wavelength (`ResidualAtmosphericVelocity`),
so the absorption grid must cover its bounds (`absorption_spectral_support`
in solar.jl, through `absorption_scale_limits`). A detector shift moves the
telluric wavelength itself and is covered by the detector calibration bounds.
There is no fallback, so a new kind must answer.
"""
moves_absorption_wavelength(::ResidualAtmosphericVelocity) = true
moves_absorption_wavelength(::Union{GasProfileState,RelativeSIF,Shift,WavelengthCalibration,SolarWavelengthState,
                                  ReflectorPressure,PotassiumWidth}) = false

# One detector calibration term over the fine grid: its bounds `lo`, `hi` (pm), its
# smallest contribution to the slope of the wavelength mapping and the number of
# reduced-precision terms it adds. States that do not move detector wavelengths add none.
calibration_term_bounds(::FixedDetectorWavelength, state, upper_bound, xlo, xhi, half, T) = nothing
function calibration_state_bounds(state, upper_bound, ::Type{T}) where T
    a, b = state.lower, upper_bound(state)
    -Inf < T(a) < T(b) < Inf ||
        throw(ArgumentError("spectral support requires distinct finite wavelength calibration bounds for $(state.id) in $T precision"))
    return min(a,T(a)), max(b,T(b))
end
function calibration_term_bounds(::Shift, state, upper_bound, xlo, xhi, half, ::Type{T}) where T
    a, b = calibration_state_bounds(state,upper_bound,T)
    lo, hi = product_bounds(a,b,1.0,1.0)
    return (; lo, hi, slope=0.0, terms=0)
end
function calibration_term_bounds(kind::WavelengthCalibration, state, upper_bound, xlo, xhi, half, ::Type{T}) where T
    a, b = calibration_state_bounds(state,upper_bound,T)
    f, g = power_bounds(xlo,xhi,kind.order)
    # The kernel precomputes these powers at working precision.
    ft, gt = power_bounds(T(xlo),T(xhi),kind.order)
    f, g = min(f,ft), max(g,gt)
    ds_lo, ds_hi = power_bounds(xlo,xhi,kind.order-1)
    slope_lo, _ = product_bounds(a,b,ds_lo,ds_hi)
    lo, hi = product_bounds(a,b,f,g)
    return (; lo, hi, slope=pm_to_nm(kind.order) / half * slope_lo, terms=1)
end

state_defaults(::ProfileMode) = (unit="1", lower=-Inf, step=0.001)
state_defaults(::GasScale) = (unit="1", lower=0.0, step=0.001)
state_defaults(::ArchivedOCOSubcolumn) = state_defaults(GasScale())
state_defaults(::GasLogScale) = (unit="1", lower=-Inf, step=0.001)
state_defaults(::RelativeSIF) = (unit="1", lower=-Inf, step=0.001)
state_defaults(::PotassiumWidth) = (unit="pm", lower=0.0, step=0.1)
state_defaults(::Shift) = (unit="pm", lower=-Inf, step=0.05)
state_defaults(::WavelengthCalibration) = state_defaults(Shift())
state_defaults(::SolarStretch) = (unit="1", lower=0.0, step=1e-6)
state_defaults(::ResidualSolarVelocity) = (unit="m/s", lower=-Inf, step=1e-6*SPEED_OF_LIGHT_M_S)
state_defaults(::ResidualAtmosphericVelocity) =
    (unit="m/s", lower=-Inf, step=ATMOSPHERIC_VELOCITY_DEFAULTS.step_m_s)
state_defaults(::ReflectorPressure) = (unit="hPa", lower=0.0, step=1.0)

function state_profile(::GasProfileState, species, pressure, path)
    species isa Union{Symbol,AbstractString,Gas,Isotopologue,AbstractDict} ||
        throw(ArgumentError("$path requires a species name, Gas or Isotopologue"))
    bounds = isnothing(pressure) ? (0.0,Inf) : interval(pressure,"$path.pressure_hpa")
    return gas_id(species), bounds
end

function state_profile(::StateKind, species, pressure, path)
    isnothing(species) && isnothing(pressure) || throw(ArgumentError("$path.kind does not take a gas profile"))
    return "", (0.0, Inf)
end

default_state_prior(::StateKind) = Uninformative()
default_state_prior(::RelativeSIF) = GaussianPrior(0.0,1.0)
default_state_prior(::SolarStretch) = GaussianPrior(1.0,0.001)
nominal_prior_initial(::SolarStretch) = 1.0
default_state_prior(::ResidualAtmosphericVelocity) =
    GaussianPrior(ATMOSPHERIC_VELOCITY_DEFAULTS.center_m_s,ATMOSPHERIC_VELOCITY_DEFAULTS.sigma_m_s)

"""
    check_kind_bounds(kind, state, path)

Bounds a state of `kind` requires beyond `lower < upper`, checked by
`validate_state_options`; none by default.
"""
check_kind_bounds(::StateKind,state,path) = nothing
check_kind_bounds(kind::Union{ResidualSolarVelocity,ResidualAtmosphericVelocity},state,path) =
    -SPEED_OF_LIGHT_M_S < state.lower < state.upper < Inf ||
        throw(ArgumentError("$path needs finite $(velocity_name(kind)) bounds with the lower above −c"))
velocity_name(::ResidualSolarVelocity) = "solar velocity"
velocity_name(::ResidualAtmosphericVelocity) = "atmospheric velocity"

"""
Whether a state kind may carry its first guess between batches: offsets that
drift slowly along a footprint. A new kind opts in with a method (see [`PreviousFootprintMedian`](@ref)).
"""
carries_first_guess(::StateKind) = false
carries_first_guess(::Union{Shift,WavelengthCalibration,SolarStretch}) = true
