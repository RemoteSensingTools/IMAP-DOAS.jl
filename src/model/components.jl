"""Ordinary Julia array execution."""
struct CPU end

"""
    DetectorConvolution

How a CUDA run integrates fine-grid spectra over each detector pixel's
instrument line shape, `y[pixel] = Σₖ R[pixel,k] · spectrum[k]`. The choices
apply the same operator `R` and differ only in the order of the Float32
summation, so their results agree to rounding.

Each run counts the device response operators it builds by the convolution
that integrates them (`detector_convolution_<name>_responses`, see
`ConvolutionTally`). To add a convolution:

1. define a subtype, give it a `convolution_name` (its label in product
   attributes) and add it to `DETECTOR_CONVOLUTIONS` and to `BACKENDS` in
   `src/io/read_recipe.jl`;
2. add a `backend_response` method for `NVIDIA{<:YourConvolution}` that
   returns its device operator, a `convolve_response!` method for that
   operator, and a `convolution_of` method that labels the operator with the
   subtype (see `ext/footprint_response.jl`).
"""
abstract type DetectorConvolution end

"""
    SparseConvolution()

Multiply by the response as a cuSPARSE CSR matrix. It handles every response
(any precision, rows with gaps) and is the default (`backend = "cuda"`).
"""
struct SparseConvolution <: DetectorConvolution end

"""
    FootprintConvolution()

Integrate each pixel's tabulated line shape with a dedicated CUDA kernel
(`backend = "cuda_footprint"`). It needs a cached native Float32 response whose
rows each cover one contiguous run of fine samples. Native responses are
cached only when soundings are fitted in batches (`sounding_batch_size` > 1),
so a run with batch size 1 uses the sparse product throughout. So does a
recipe with walking priors, whose soundings are fitted one at a time whatever
`sounding_batch_size` says. Any other
response uses the sparse product instead, and the product attributes count
both (see `detector_convolution_counts`).
"""
struct FootprintConvolution <: DetectorConvolution end

"""
    NVIDIA(detector_convolution=SparseConvolution())

Run on CUDA. `detector_convolution` selects how fine-grid spectra are
integrated over the detector pixels (see [`DetectorConvolution`](@ref)).
"""
struct NVIDIA{C<:DetectorConvolution}
    detector_convolution::C
end
NVIDIA() = NVIDIA(SparseConvolution())

"""Label of a detector convolution in product attributes."""
convolution_name(::SparseConvolution) = "cusparse"
convolution_name(::FootprintConvolution) = "footprint_kernel"

"""Every detector convolution. A run's product counts each, zero when unused."""
const DETECTOR_CONVOLUTIONS = (SparseConvolution(), FootprintConvolution())

"""
    convolution_of(operator) -> DetectorConvolution

The convolution that integrates a device response operator returned by
`backend_response`: a sparse matrix product unless the operator's type says
otherwise (the footprint kernel's packed operator, `ext/footprint_response.jl`).
"""
convolution_of(operator) = SparseConvolution()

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

const SolarWavelengthState = Union{SolarStretch,ResidualSolarVelocity}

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

# Relative change of the solar wavelength for the fitted coordinate of the state.
solar_wavelength_delta(::SolarStretch, δ) = δ
function solar_wavelength_delta(::ResidualSolarVelocity, value)
    return -value/(oftype(value,SPEED_OF_LIGHT_M_S)+value)
end

function solar_scale_limits(kind::SolarStretch,lower,upper,::Type{T}) where T
    origin = fitted_origin(kind)
    δlo, δhi = T(lower-origin), T(upper-origin)
    -one(T) < δlo < δhi < Inf ||
        throw(ArgumentError("solar stretch requires distinct finite positive bounds in $T precision"))
    # Enclose the configured and the working-precision fitted bounds.
    working_scale(δ) = origin+Float64(solar_wavelength_delta(kind,δ))
    return min(lower,working_scale(δlo)), max(upper,working_scale(δhi))
end

function solar_scale_limits(::ResidualSolarVelocity,lower,upper,::Type{T}) where T
    -T(SPEED_OF_LIGHT_M_S) < T(lower) < T(upper) < Inf ||
        throw(ArgumentError("residual solar velocity requires distinct finite bounds in $T precision"))
    correction = ResidualSolarVelocity()
    nominal_scale(v) = SPEED_OF_LIGHT_M_S/(SPEED_OF_LIGHT_M_S+v)
    working_scale(v) = 1+Float64(solar_wavelength_delta(correction,T(v)))
    # The scale decreases with recession. Enclose both exact configured
    # and working-precision endpoints before padding the wavelength grid.
    lo = prevfloat(min(nominal_scale(upper),working_scale(upper)))
    hi = nextfloat(max(nominal_scale(lower),working_scale(lower)))
    0 < lo < hi < Inf ||
        throw(ArgumentError("residual solar velocity needs finite positive wavelength scale bounds in $T"))
    return lo,hi
end

abstract type ReflectorPressurePolicy end
struct PhysicalReflectorPressure <: ReflectorPressurePolicy end

"""
    EffectiveOxygenPath(maximum_pressure_factor=1.3)

Allow a reflecting-pressure state above the Met surface pressure as a dry O₂
optical-path extension. Fixed H₂O contributes only within the physical
atmosphere. The upper state bound may not exceed the given multiple of the Met
surface pressure.
"""
struct EffectiveOxygenPath <: ReflectorPressurePolicy
    maximum_pressure_factor::Float64
    function EffectiveOxygenPath(factor=1.3)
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
abstract type ContinuumPlacement end
"""Evaluate the multiplicative continuum on the fine grid before instrument integration."""
struct BeforeILS <: ContinuumPlacement end
"""Evaluate the multiplicative continuum at detector wavelengths after integration."""
struct AfterILS <: ContinuumPlacement end
abstract type FitSpace end
"""Fit calibrated radiance and its radiance uncertainty."""
struct RadianceSpace <: FitSpace end
"""Fit natural log radiance with a detector polynomial and an optional relative fluorescence offset."""
struct LogRadianceSpace <: FitSpace end
abstract type EmissionPlane end
"""A radiance model without an additive emission source."""
struct NoEmission <: EmissionPlane end
"""Additive fluorescence reported at the sensor."""
struct ApparentSIF <: EmissionPlane end
"""Surface fluorescence transmitted along the viewing leg."""
struct SurfaceSIF <: EmissionPlane end

"""K I Voigt emission line. The fitted coefficient is its wavelength-integrated radiance."""
struct PotassiumLine{T,P<:EmissionPlane}
    center_nm::T
    gaussian_hwhm_nm::T
    lorentz_hwhm_nm::T
    plane::P
    fire_only::Bool
end
PotassiumLine(center,g,l,plane) = PotassiumLine(center,g,l,plane,false)

"""A named physical state. Gas groups use (lower, upper] pressure bounds in hPa."""
struct State{K<:StateKind,P<:AbstractStatePrior,S<:AbstractSequencePolicy,G<:AbstractFirstGuess}
    id::String
    kind::K
    species::String
    unit::String
    pressure_hpa::Tuple{Float64,Float64}
    prior::P
    sequence::S
    legacy_prior::Bool
    lower::Float64
    upper::Float64
    step::Float64
    # Initial solver value; never the prior or bounds (see `AbstractFirstGuess`).
    first_guess::G
end

function State(id, kind::StateKind, species, unit, pressure, mean::Real, sigma::Real,
               lower, upper, step, walk_sigma, accept_chi2)
    prior = legacy_state_prior(Float64(mean),Float64(sigma))
    sequence = isinf(walk_sigma) ? Independent(Float64(accept_chi2),nothing) : PreviousAccepted(walk_sigma,accept_chi2)
    first_guess = RecipeFirstGuess()
    return State{typeof(kind),typeof(prior),typeof(sequence),typeof(first_guess)}(id,kind,species,unit,pressure,prior,sequence,
                                                                                  true,lower,upper,step,first_guess)
end

legacy_state_prior(mean,sigma) = sigma == Inf ? Uninformative(mean) : GaussianPrior(mean,sigma)

State{K}(id, kind::K, species, unit, pressure, mean, sigma, lower, upper, step, walk_sigma, accept_chi2) where {K<:StateKind} =
    State(id,kind,species,unit,pressure,mean,sigma,lower,upper,step,walk_sigma,accept_chi2)

function State(id, kind::StateKind, species, unit, pressure, prior::AbstractStatePrior,
               sequence::AbstractSequencePolicy, lower, upper, step, first_guess::AbstractFirstGuess=RecipeFirstGuess())
    return checked_state(id,kind,species,unit,pressure,prior,sequence,false,lower,upper,step,first_guess)
end

nominal_prior_initial(::StateKind) = 0.0
nominal_prior_initial(::GasScale) = 1.0
nominal_prior_initial(::ArchivedOCOSubcolumn) = 1.0
value_units(state::State) = state.unit

configured_value(::Any) = NaN
configured_value(source::Specified) = Float64(source.value)
configured_mean(prior::GaussianPrior, state) = configured_value(prior.center)
configured_mean(prior::Uninformative, state) = isnothing(prior.initial) ?
    clamp(nominal_prior_initial(state.kind),state.lower,state.upper) : configured_value(prior.initial)
configured_sigma(prior::GaussianPrior) = configured_value(prior.uncertainty)
configured_sigma(::Uninformative) = Inf

function Base.getproperty(state::State, key::Symbol)
    key === :mean && return configured_mean(getfield(state,:prior),state)
    key === :sigma && return configured_sigma(getfield(state,:prior))
    key === :walk_sigma && return getfield(state,:sequence) isa PreviousAccepted ? getfield(state,:sequence).process_sigma : Inf
    key === :accept_chi2 && return getfield(state,:sequence).accept_chi2
    return getfield(state,key)
end
Base.propertynames(state::State, private::Bool=false) =
    (fieldnames(typeof(state))..., :mean, :sigma, :walk_sigma, :accept_chi2)

abstract type OpticalPath end
"""Sunlight reflected toward an observing instrument, with incident and viewing paths."""
struct ReflectedSun <: OpticalPath end
"""Direct solar transmission to a ground-based spectrometer through one atmospheric path."""
struct DirectSun <: OpticalPath end

"""Fixed detector IDs eligible for protection from signed SpikeEOF downweighting."""
struct SpikeEOFPolicy
    pixels::Dict{Int,Vector{Int}}
    fire_only::Bool
end

"""A spectral fit interval with its own optical path, continuum and optional emission."""
struct Window{C<:ContinuumPlacement,E<:EmissionPlane,I,P<:OpticalPath,K,F<:FitSpace,B<:Polynomial,S,O<:Tuple}
    id::String
    range_nm::Tuple{Float64,Float64}
    reference_nm::Float64
    polynomial::B
    continuum::C
    emission::E
    states::Vector{String}
    fixed_gases::Vector{String}
    instrument::I
    path::P
    potassium::K
    spike_eof::Union{Nothing,SpikeEOFPolicy}
    fit_space::F
    sif_shape::S
    detector_offsets::O
end

# Preserve the public degree accessor and the original positional construction.
Base.getproperty(w::Window,k::Symbol) = k === :degree ? getfield(w,:polynomial).degree : getfield(w,k)
Base.propertynames(w::Window,private::Bool=false) = (fieldnames(typeof(w))...,:degree)
default_basis(::RadianceSpace) = Legendre()
default_basis(::LogRadianceSpace) = DetectorPolynomial()
Window(id,range_nm,reference_nm,p::Polynomial,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof,fit_space) =
    Window(id,range_nm,reference_nm,p,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof,fit_space,nothing,())

Window(id,range_nm,reference_nm,degree::Integer,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof,fit_space) =
    Window(id,range_nm,reference_nm,Polynomial(default_basis(fit_space),degree),continuum,emission,states,fixed_gases,
           instrument,path,potassium,spike_eof,fit_space)

Window(id, range_nm, reference_nm, degree, continuum, emission, states, fixed_gases, instrument) =
    Window(id, range_nm, reference_nm, degree, continuum, emission, states, fixed_gases, instrument, ReflectedSun(), nothing)
Window(id, range_nm, reference_nm, degree, continuum, emission, states, fixed_gases, instrument, path) =
    Window(id, range_nm, reference_nm, degree, continuum, emission, states, fixed_gases, instrument, path, nothing)
Window(id,range_nm,reference_nm,degree,continuum,emission,states,fixed_gases,instrument,path,potassium) =
    Window(id,range_nm,reference_nm,degree,continuum,emission,states,fixed_gases,instrument,path,potassium,nothing)
Window(id,range_nm,reference_nm,degree,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof) =
    Window(id,range_nm,reference_nm,degree,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof,RadianceSpace())


const POTASSIUM_DEFAULTS_PATH = joinpath(@__DIR__, "..", "parameters", "potassium.toml")
include_dependency(POTASSIUM_DEFAULTS_PATH)
"""
Default parameters of the K I D1 diagnostics, `src/parameters/potassium.toml`:
the shared trial Lorentz half widths (`lorentz_hwhm_pm`, pm), the quick
residual screen (`quick`) and the fitted detection (`detection`).
"""
const POTASSIUM_DEFAULTS = parsefile(POTASSIUM_DEFAULTS_PATH)

"""
    PotassiumDetection(; lorentz_hwhm_pm, min_snr, min_core_pixels)

One-sided K I D1 screen of a recipe window across a bank of intrinsic Lorentz
half widths, before the line fit. Defaults come from
`src/parameters/potassium.toml`; a recipe overrides single keys in
`[windows.<id>.potassium.detection]`.

- `lorentz_hwhm_pm` (pm; 7.5, 15, 30, 45): trial intrinsic Lorentz half
  widths, the bank shared with the quick residual screen.
- `min_snr` (σ; 3.0): one-sided score a template needs for a candidate.
- `min_core_pixels` (pixels; 2, at least 2): clean line-core pixels required.
"""
struct PotassiumDetection
    lorentz_hwhm_pm::Vector{Float64}
    min_snr::Float64
    min_core_pixels::Int
end

function potassium_detection(table, path)
    fields(table, ("lorentz_hwhm_pm","min_snr","min_core_pixels"), path)
    return PotassiumDetection(; (Symbol(k)=>v for (k,v) in table)...)
end

function PotassiumDetection(;lorentz_hwhm_pm=POTASSIUM_DEFAULTS["lorentz_hwhm_pm"],
                            min_snr=POTASSIUM_DEFAULTS["detection"]["min_snr"],
                            min_core_pixels=POTASSIUM_DEFAULTS["detection"]["min_core_pixels"])
    lorentz_hwhm_pm isa Union{Tuple,AbstractVector} || throw(ArgumentError("lorentz_hwhm_pm requires an array of widths"))
    widths = collect(lorentz_hwhm_pm)
    all(x -> x isa Real && !(x isa Bool),widths) && min_snr isa Real && !(min_snr isa Bool) &&
        min_core_pixels isa Int || throw(ArgumentError("invalid potassium detection settings"))
    return validate_detection(PotassiumDetection(sort!(Float64.(widths)),min_snr,min_core_pixels))
end

function validate_detection(d::PotassiumDetection)
    widths = d.lorentz_hwhm_pm
    !isempty(widths) && allunique(widths) && all(x -> isfinite(x) && x >= 0,widths) ||
        throw(ArgumentError("lorentz_hwhm_pm requires distinct finite nonnegative values"))
    isfinite(d.min_snr) && d.min_snr > 0 || throw(ArgumentError("min_snr must be positive and finite"))
    d.min_core_pixels >= 2 || throw(ArgumentError("min_core_pixels must be at least two"))
    return d
end
const GasProfileState = Union{GasScale,GasLogScale,ProfileMode,ArchivedOCOSubcolumn}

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

"""
    State(id, kind; species=nothing, pressure_hpa=nothing, prior, sequence=Independent(),
          unit, lower, upper=Inf, step, first_guess=RecipeFirstGuess())

Define one fitted state with a typed prior, sequence policy and first-guess
source (see [`AbstractFirstGuess`](@ref)). Gas states require
a species and default to the whole pressure column. Units, lower bound and
finite-difference step default to those of `kind`. The prior defaults to
`Uninformative()`, to `GaussianPrior(0.0, 1.0)` for `RelativeSIF`, and to
`GaussianPrior(1.0, 0.001)` for `SolarStretch`.
"""
function State(id::Union{Symbol,AbstractString}, kind::StateKind; species=nothing,
               pressure_hpa=nothing, prior::AbstractStatePrior=default_state_prior(kind),
               sequence::AbstractSequencePolicy=Independent(), unit=state_defaults(kind).unit,
               lower=state_defaults(kind).lower, upper=Inf, step=state_defaults(kind).step,
               first_guess::AbstractFirstGuess=RecipeFirstGuess())
    name, pressure = state_profile(kind,species,pressure_hpa,"states.$id")
    return checked_state(String(id),kind,name,unit,pressure,prior,sequence,false,lower,upper,step,first_guess)
end

function checked_state(id, kind, species, unit, pressure, prior, sequence, legacy, lower, upper, step,
                       first_guess=RecipeFirstGuess())
    state = State{typeof(kind),typeof(prior),typeof(sequence),typeof(first_guess)}(id,kind,species,unit,pressure,prior,
                                                                                   sequence,legacy,lower,upper,step,first_guess)
    validate_state_options(state)
    return state
end

"""
Whether a state kind may carry its first guess between batches: offsets that
drift slowly along a footprint. A new kind opts in with a method (see [`PreviousFootprintMedian`](@ref)).
"""
carries_first_guess(::StateKind) = false
carries_first_guess(::Union{Shift,WavelengthCalibration,SolarStretch}) = true

validate_first_guess(::RecipeFirstGuess,kind,path) = nothing
validate_first_guess(::PreviousFootprintMedian,kind,path) = carries_first_guess(kind) ? nothing :
    throw(ArgumentError("$path.first_guess previous_footprint_median takes shift, wavelength_calibration or solar_stretch states, not $(state_kind_label(kind))"))

function validate_state_options(state::State)
    path = "states.$(state.id)"
    kind = state.kind
    expected_unit = state_defaults(kind).unit
    state.unit == expected_unit || throw(ArgumentError("$path.unit must be $expected_unit"))
    if kind isa GasProfileState
        name, _ = state_profile(kind,state.species,state.pressure_hpa,path)
        name == state.species || throw(ArgumentError("$path must use canonical gas ID $name"))
    elseif !isempty(state.species) || state.pressure_hpa != (0.0,Inf)
        throw(ArgumentError("$path.kind does not take a gas profile"))
    end
    state.lower < state.upper || throw(ArgumentError("invalid $path bounds"))
    if kind isa PotassiumWidth
        state.lower >= 0 && isfinite(state.upper) ||
            throw(ArgumentError("$path needs nonnegative lower and finite upper potassium width bounds"))
    elseif kind isa SolarStretch
        0 < state.lower < state.upper < Inf ||
            throw(ArgumentError("$path needs finite positive solar stretch bounds"))
    elseif kind isa ResidualSolarVelocity
        -SPEED_OF_LIGHT_M_S < state.lower < state.upper < Inf ||
            throw(ArgumentError("$path needs finite solar velocity bounds with the lower above −c"))
    elseif kind isa WavelengthCalibration
        isfinite(state.lower) && isfinite(state.upper) ||
            throw(ArgumentError("$path needs finite wavelength calibration bounds in pm"))
    elseif effective_oxygen_path(kind)
        prior = state.prior
        state.lower >= 0 && !state.legacy_prior && prior isa GaussianPrior && prior.center isa SceneField &&
            prior.center.path == "prior_mean/$(state.id)" ||
            throw(ArgumentError("$path effective O₂ path pressure needs a nonnegative lower bound and a Gaussian prior centered on scene field prior_mean/$(state.id)"))
    end
    isfinite(state.step) && state.step > 0 || throw(ArgumentError("invalid $path.step"))
    state.sequence isa PreviousAccepted && !(kind isa Shift) &&
        throw(ArgumentError("$path previous_accepted requires a shift state"))
    validate_first_guess(state.first_guess,kind,path)
    # A walking prior already starts at the previous sounding's posterior.
    remembers_first_guess(state.first_guess) && state.sequence isa PreviousAccepted &&
        throw(ArgumentError("$path cannot combine a carried first_guess with a previous_accepted sequence"))
    if state.legacy_prior
        isfinite(state.mean) && state.sigma > 0 && state.lower <= state.mean <= state.upper ||
            throw(ArgumentError("invalid $path prior or bounds"))
    else
        validate_configured_prior(state,path)
    end
    return nothing
end
valid_spike_pixels(ids) = ids isa AbstractVector && all(x -> x isa Int && x > 0,ids) && allunique(ids)
default_continuum(::FitSpace) = BeforeILS()
default_continuum(::LogRadianceSpace) = AfterILS()

function spectral_interval(values, path)
    bounds = interval(values,path)
    all(isfinite,bounds) && first(bounds) > 0 || throw(ArgumentError("$path must be positive and finite"))
    return bounds
end

"""
    Window(id; range_nm, states=(), fixed_gases=(), continuum_degree=0,
           fit_space=RadianceSpace(), continuum, emission=NoEmission(),
           path=ReflectedSun(), reference_nm=nothing, instrument=PreparedResponse(),
           potassium=nothing, spike_eof=nothing)

Define a spectral fit window. State and gas names may be strings or symbols.
The midpoint is the default reporting wavelength. The default continuum is
`BeforeILS()` in radiance and `AfterILS()` in log radiance.
"""
function Window(id::Union{Symbol,AbstractString}; range_nm, states=(), fixed_gases=(),
                continuum_degree=nothing, polynomial::Union{Nothing,Polynomial}=nothing, fit_space::FitSpace=RadianceSpace(),
                continuum::ContinuumPlacement=default_continuum(fit_space), emission::EmissionPlane=NoEmission(),
                path::OpticalPath=ReflectedSun(), reference_nm=nothing, instrument=PreparedResponse(),
                sif_shape::Union{Nothing,FlatShape,TabulatedShape}=nothing, detector_offsets=(),
                potassium::Union{Nothing,PotassiumLine}=nothing,
                spike_eof::Union{Nothing,SpikeEOFPolicy}=nothing)
    name = "windows.$id"
    bounds = interval(range_nm,"$name.range_nm")
    reference = isnothing(reference_nm) ? sum(bounds)/2 : Float64(reference_nm)
    if isnothing(polynomial)
        polynomial = Polynomial(default_basis(fit_space),something(continuum_degree,0))
    elseif !isnothing(continuum_degree)
        throw(ArgumentError("$name specifies both polynomial and continuum_degree"))
    end
    state_ids = component_state_names(states,"$name.states")
    fixed_gases isa Union{Tuple,AbstractVector} || throw(ArgumentError("$name.fixed_gases must be an array"))
    gases = String[gas_id(gas) for gas in fixed_gases]
    w = Window(String(id),bounds,reference,polynomial,continuum,emission,
               state_ids,gases,instrument,path,potassium,spike_eof,fit_space,sif_shape,Tuple(detector_offsets))
    validate_window_options(w)
    return w
end

function validate_window_options(window::Window)
    path = "windows.$(window.id)"
    spectral_interval(window.range_nm,"$path.range_nm")
    isfinite(window.reference_nm) && window.reference_nm > 0 ||
        throw(ArgumentError("$path.reference_nm must be positive and finite"))
    window.degree >= 0 || throw(ArgumentError("$path.continuum_degree must be a nonnegative integer"))
    allunique(window.states) || throw(ArgumentError("$path.states must contain distinct names"))
    allunique(window.fixed_gases) || throw(ArgumentError("$path.fixed_gases must contain distinct names"))
    all(id -> gas_id(id) == id,window.fixed_gases) ||
        throw(ArgumentError("$path.fixed_gases must use canonical gas IDs"))
    window.polynomial.basis isa DetectorPolynomial && !(window.continuum isa AfterILS) &&
        throw(ArgumentError("$path detector polynomial requires post_ils placement"))
    all(o->o isa DetectorOffset,window.detector_offsets) && allunique(o->o.id,window.detector_offsets) ||
        throw(ArgumentError("$path requires separately named detector offsets"))
    !isempty(window.detector_offsets) && window.fit_space isa LogRadianceSpace &&
        throw(ArgumentError("$path detector offsets require a radiance-space likelihood"))
    !isnothing(window.sif_shape) && window.emission isa NoEmission &&
        throw(ArgumentError("$path sif_shape requires fluorescence emission"))
    if window.sif_shape isa TabulatedShape
        # Its normalization depends on the interpolation scheme and is checked with the scene.
        first(window.sif_shape.wavelength_nm) <= window.reference_nm <= last(window.sif_shape.wavelength_nm) ||
            throw(ArgumentError("$path SIF shape does not cover reference_nm"))
        window.fit_space isa LogRadianceSpace && !all(isone,window.sif_shape.values) &&
            throw(ArgumentError("$path log_radiance needs a flat unit SIF shape"))
    end
    if window.path isa DirectSun
        window.emission isa NoEmission || throw(ArgumentError("$path.direct_sun requires emission = \"none\""))
        isnothing(window.potassium) || throw(ArgumentError("$path.direct_sun cannot fit fire emission"))
    end
    if window.fit_space isa LogRadianceSpace
        window.continuum isa AfterILS || throw(ArgumentError("$path.log_radiance requires continuum = \"post_ils\""))
        isnothing(window.potassium) || throw(ArgumentError("$path.log_radiance does not support potassium emission"))
        window.emission isa SurfaceSIF && throw(ArgumentError("$path.log_radiance requires apparent or no emission"))
    end
    line = window.potassium
    if !isnothing(line)
        lo, hi = window.range_nm
        lo <= line.center_nm <= hi || throw(ArgumentError("$path.potassium.center_nm must lie in the window"))
        g, l = line.gaussian_hwhm_nm, line.lorentz_hwhm_nm
        isfinite(g) && g > 0 && isfinite(l) && l >= 0 ||
            throw(ArgumentError("$path.potassium requires positive Gaussian and nonnegative Lorentz HWHM"))
        line.plane isa NoEmission && throw(ArgumentError("$path.potassium.plane must be surface or apparent"))
    end
    policy = window.spike_eof
    if !isnothing(policy)
        all(p -> 0 <= first(p) <= 8 && valid_spike_pixels(last(p)),policy.pixels) ||
            throw(ArgumentError("$path.spike_eof requires OCO footprints and distinct positive native pixel IDs"))
    end
    return nothing
end
