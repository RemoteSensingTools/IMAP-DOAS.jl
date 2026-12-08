"""Ordinary Julia array execution."""
struct CPU end
"""NVIDIA execution, provided by the CUDA extension."""
struct NVIDIA end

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

solar_wavelength_delta(::SolarStretch, value) = value-one(value)
function solar_wavelength_delta(::ResidualSolarVelocity, value)
    return -value/(oftype(value,SPEED_OF_LIGHT_M_S)+value)
end

function solar_scale_limits(::SolarStretch,lower,upper,::Type{T}) where T
    0 < T(lower) < T(upper) < Inf ||
        throw(ArgumentError("solar stretch requires distinct finite positive bounds in $T precision"))
    return min(lower,T(lower)), max(upper,T(upper))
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

"""Dry O₂ optical-path extension relative to the physical Met surface pressure."""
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
struct State{K<:StateKind,P<:AbstractStatePrior,S<:AbstractSequencePolicy}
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
end

function State(id, kind::StateKind, species, unit, pressure, mean::Real, sigma::Real,
               lower, upper, step, walk_sigma, accept_chi2)
    prior = legacy_state_prior(Float64(mean),Float64(sigma))
    sequence = isinf(walk_sigma) ? Independent(Float64(accept_chi2),nothing) : PreviousAccepted(walk_sigma,accept_chi2)
    return State{typeof(kind),typeof(prior),typeof(sequence)}(id,kind,species,unit,pressure,prior,sequence,true,lower,upper,step)
end

legacy_state_prior(mean,sigma) = sigma == Inf ? Uninformative(mean) : GaussianPrior(mean,sigma)

State{K}(id, kind::K, species, unit, pressure, mean, sigma, lower, upper, step, walk_sigma, accept_chi2) where {K<:StateKind} =
    State(id,kind,species,unit,pressure,mean,sigma,lower,upper,step,walk_sigma,accept_chi2)

function State(id, kind::StateKind, species, unit, pressure, prior::AbstractStatePrior,
               sequence::AbstractSequencePolicy, lower, upper, step)
    return checked_state(id,kind,species,unit,pressure,prior,sequence,false,lower,upper,step)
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


"""One-sided D1 screen across a fixed bank of intrinsic Lorentz half-widths."""
struct PotassiumDetection
    lorentz_hwhm_pm::Vector{Float64}
    min_snr::Float64
    min_core_pixels::Int
end

function potassium_detection(table, path)
    fields(table, ("lorentz_hwhm_pm","min_snr","min_core_pixels"), path)
    return PotassiumDetection(; (Symbol(k)=>v for (k,v) in table)...)
end

function PotassiumDetection(;lorentz_hwhm_pm=(7.5,15.,30.,45.), min_snr=3., min_core_pixels=2)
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

struct RecipeSnapshot
    text::String
    directory::String
    path::Union{Nothing,String}
end

"""
    Recipe(table::AbstractDict; directory=pwd())

Construct a version-1 scientific recipe from a dictionary with TOML keys.
Resolve relative spectroscopy and solar line-list files from `directory`.
"""
struct Recipe{W,S,A,L<:SolarSource,R<:AbstractRadiativeTransfer}
    windows::W
    states::S
    algorithm::A
    spectroscopy::Dict{String,SpectroscopyBinding}
    solar::L
    detection::Dict{String,PotassiumDetection}
    snapshot::Union{Nothing,RecipeSnapshot}
    radiative_transfer::R
    column_ratios::Vector{ColumnRatio}
    cloud_screen::Union{Nothing,IDPCloudScreen}
end

Recipe(w,s,a,p,l,d,snap,rt) = Recipe(w,s,a,p,l,d,snap,rt,ColumnRatio[],nothing)
Recipe{W,S,A,L,R}(w,s,a,p,l,d,snap,rt) where {W,S,A,L<:SolarSource,R<:AbstractRadiativeTransfer} =
    Recipe{W,S,A,L,R}(w,s,a,p,l,d,snap,rt,ColumnRatio[],nothing)

Recipe(windows,states,algorithm,spectroscopy,solar,detection) =
    Recipe(windows,states,algorithm,spectroscopy,solar,detection,nothing)

Recipe(windows,states,algorithm,spectroscopy,solar,detection,snapshot) =
    Recipe(windows,states,algorithm,convert(Dict{String,SpectroscopyBinding},spectroscopy),solar,detection,snapshot,NonScattering())

Recipe{W,S,A,L}(windows,states,algorithm,spectroscopy,solar,detection,snapshot=nothing) where {W,S,A,L<:SolarSource} =
    Recipe{W,S,A,L,NonScattering}(windows,states,algorithm,spectroscopy,solar,detection,snapshot,NonScattering())

Recipe{W,S,A,L,NonScattering}(windows,states,algorithm,spectroscopy,solar,detection,snapshot=nothing) where {W,S,A,L<:SolarSource} =
    Recipe{W,S,A,L,NonScattering}(windows,states,algorithm,spectroscopy,solar,detection,snapshot,NonScattering())

Recipe(windows,states,algorithm,spectroscopy,solar) =
    Recipe(windows,states,algorithm,spectroscopy,solar,Dict{String,PotassiumDetection}())

Recipe(windows, states, algorithm, spectroscopy) =
    Recipe(windows, states, algorithm, spectroscopy, PreparedSolar())

abstract type AbstractLayerOptics end

"""Compute layer-resolved optical depths before assembling fitted coefficients."""
struct FullLayerOptics <: AbstractLayerOptics end

"""Accumulate eligible archived OCO linear ABSCO subcolumns on CUDA."""
struct ArchivedAbscoSubcolumnOptics <: AbstractLayerOptics end

layer_optics_name(::FullLayerOptics) = "full_layers"
layer_optics_name(::ArchivedAbscoSubcolumnOptics) = "archived_absco_subcolumns"

const LAYER_OPTICS = Dict("full_layers" => FullLayerOptics(),
                          "archived_absco_subcolumns" => ArchivedAbscoSubcolumnOptics())

"""Resolved recipe, scene, destination, precision, backend and optical-depth method for one calculation."""
struct Run{R,B,T,S,O<:AbstractLayerOptics}
    recipe::R
    recipe_path::Union{Nothing,String}
    scene::S
    output::String
    backend::B
    precision::Type{T}
    fire_sounding_ids::Set{Int64}
    layer_optics::O
end

Run(recipe, recipe_path, input, output, backend, precision) =
    Run(recipe, recipe_path, input, output, backend, precision, Set{Int64}())
Run(recipe, recipe_path, input, output, backend, precision, ids) =
    Run(recipe, recipe_path, input, output, backend, precision, ids, FullLayerOptics())

function fire_ids(table)
    fields(table, ("sounding_ids",), "fire")
    return checked_fire_ids(required(table,"sounding_ids","fire"))
end

function checked_fire_ids(ids)
    ids isa Vector && all(id -> id isa Integer && !(id isa Bool) && id > 0,ids) ||
        throw(ArgumentError("fire.sounding_ids must contain positive integer sounding IDs"))
    allunique(ids) || throw(ArgumentError("duplicate fire.sounding_ids"))
    return Set{Int64}(ids)
end

function fields(table, allowed, path)
    table isa AbstractDict || throw(ArgumentError("$path must be a table"))
    for key in keys(table)
        key in allowed || throw(ArgumentError("unknown field $path.$key"))
    end
    return table
end

function required(table, key, path)
    get(table, key) do
        throw(ArgumentError("missing $path.$key"))
    end
end

function choice(options, key, path)
    get(options, key) do
        throw(ArgumentError("invalid $path = $(repr(key)); expected one of $(join(keys(options), ", "))"))
    end
end

function interval(values, path)
    values isa Union{Tuple,AbstractVector} && length(values) == 2 &&
        all(x -> x isa Real, values) ||
        throw(ArgumentError("$path must contain increasing lower and upper bounds"))
    lower, upper = Float64(values[1]), Float64(values[2])
    lower < upper || throw(ArgumentError("$path must contain increasing lower and upper bounds"))
    return lower, upper
end

function distinct_names(values, path)
    values isa Union{Tuple,AbstractVector} && all(x -> x isa Union{Symbol,AbstractString}, values) ||
        throw(ArgumentError("$path must contain distinct names"))
    names = String[String(value) for value in values]
    allunique(names) || throw(ArgumentError("$path must contain distinct names"))
    return names
end

const STATE_KINDS = Dict(
    "scale" => GasScale(),
    "log_scale" => GasLogScale(),
    "relative_sif" => RelativeSIF(),
    "shift" => Shift(),
    "wavelength_calibration" => WavelengthCalibration,
    "solar_stretch" => SolarStretch(),
    "residual_solar_velocity" => ResidualSolarVelocity(),
    "potassium_width" => PotassiumWidth(),
    "reflector_pressure" => ReflectorPressure(),
    "effective_oxygen_path_pressure" => EffectiveOxygenPath,
)
const CONTINUUM_PLACEMENTS = Dict("pre_ils" => BeforeILS(), "post_ils" => AfterILS())
const FIT_SPACES = Dict("radiance" => RadianceSpace(), "log_radiance" => LogRadianceSpace())
const EMISSION_PLANES = Dict("none" => NoEmission(), "apparent" => ApparentSIF(), "surface" => SurfaceSIF())
const RESPONSE_SOURCES = Dict("prepared" => PreparedResponse(), "measured" => MeasuredResponse())
const OPTICAL_PATHS = Dict("reflected_sun" => ReflectedSun(), "direct_sun" => DirectSun())
const SOLVERS = Dict("safeguarded_gauss_newton" => OE.SafeguardedGaussNewton, "gauss_newton" => OE.GaussNewton)
const BACKENDS = Dict("cpu" => CPU(), "cuda" => NVIDIA())
const PRECISIONS = Dict("Float32" => Float32, "Float64" => Float64)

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
          unit, lower, upper=Inf, step)

Define one fitted state with a typed prior and sequence policy. Gas states require
a species and default to the whole pressure column. Units, lower bound and
finite-difference step default to those of `kind`. The prior defaults to
`Uninformative()`, to `GaussianPrior(0.0, 1.0)` for `RelativeSIF`, and to
`GaussianPrior(1.0, 0.001)` for `SolarStretch`.
"""
function State(id::Union{Symbol,AbstractString}, kind::StateKind; species=nothing,
               pressure_hpa=nothing, prior::AbstractStatePrior=default_state_prior(kind),
               sequence::AbstractSequencePolicy=Independent(), unit=state_defaults(kind).unit,
               lower=state_defaults(kind).lower, upper=Inf, step=state_defaults(kind).step)
    name, pressure = state_profile(kind,species,pressure_hpa,"states.$id")
    return checked_state(String(id),kind,name,unit,pressure,prior,sequence,false,lower,upper,step)
end

function checked_state(id, kind, species, unit, pressure, prior, sequence, legacy, lower, upper, step)
    state = State{typeof(kind),typeof(prior),typeof(sequence)}(id,kind,species,unit,pressure,prior,sequence,
                                                              legacy,lower,upper,step)
    validate_state_options(state)
    return state
end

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
    if state.legacy_prior
        isfinite(state.mean) && state.sigma > 0 && state.lower <= state.mean <= state.upper ||
            throw(ArgumentError("invalid $path prior or bounds"))
    else
        validate_configured_prior(state,path)
    end
    return nothing
end

function parse_state(id, table, directory=pwd())
    path = "states.$id"
    fields(table, ("kind", "order", "unit", "mean", "sigma", "lower", "upper", "species", "prior", "sequence",
                   "pressure_hpa", "walk_sigma", "accept_chi2", "step", "maximum_pressure_factor"), path)
    kind = choice(STATE_KINDS, required(table, "kind", path), "$path.kind")
    if kind === EffectiveOxygenPath
        kind = ReflectorPressure(EffectiveOxygenPath(get(table,"maximum_pressure_factor",1.3)))
    elseif haskey(table,"maximum_pressure_factor")
        throw(ArgumentError("$path.maximum_pressure_factor requires kind = \"effective_oxygen_path_pressure\""))
    end
    if kind === WavelengthCalibration
        kind = WavelengthCalibration(required(table,"order",path))
    elseif haskey(table,"order")
        throw(ArgumentError("$path.order requires kind = \"wavelength_calibration\""))
    end
    species, pressure = state_profile(kind,get(table,"species",nothing),get(table,"pressure_hpa",nothing),path)
    defaults = state_defaults(kind)
    unit = get(table,"unit",defaults.unit)
    lower = Float64(get(table, "lower", defaults.lower))
    upper = Float64(get(table, "upper", Inf))
    step = get(table,"step",defaults.step)

    legacy = !haskey(table,"prior")
    prior = if legacy
        default = default_state_prior(kind)
        mean = Float64(default isa GaussianPrior ? get(table,"mean",default.center.value) : required(table,"mean",path))
        sigma = Float64(default isa GaussianPrior ? get(table,"sigma",default.uncertainty.value) : required(table,"sigma",path))
        legacy_state_prior(mean,sigma)
    else
        any(key -> haskey(table,key), ("mean","sigma")) &&
            throw(ArgumentError("$path cannot combine prior with legacy mean or sigma"))
        parse_prior(table["prior"],"$path.prior",directory)
    end
    sequence = if haskey(table,"sequence")
        any(key -> haskey(table,key), ("walk_sigma","accept_chi2")) &&
            throw(ArgumentError("$path cannot combine sequence with legacy walk_sigma or accept_chi2"))
        parse_sequence(table["sequence"],"$path.sequence")
    else
        walk_sigma = Float64(get(table,"walk_sigma",Inf))
        accept_chi2 = Float64(get(table,"accept_chi2",Inf))
        walk_sigma > 0 && accept_chi2 > 0 || throw(ArgumentError("invalid $path.walk_sigma or accept_chi2"))
        isinf(walk_sigma) ? Independent(accept_chi2,nothing) : PreviousAccepted(walk_sigma,accept_chi2)
    end
    return checked_state(id,kind,species,unit,pressure,prior,sequence,legacy,lower,upper,step)
end

function parse_potassium(table, path)
    fields(table, ("center_nm", "gaussian_hwhm_nm", "lorentz_hwhm_nm", "plane", "fire_only", "detection"), path)
    # The D1 line center is a vacuum wavelength in the terrestrial rest frame.
    center = Float64(get(table,"center_nm",770.108))
    g = Float64(required(table,"gaussian_hwhm_nm",path))
    l = Float64(required(table,"lorentz_hwhm_nm",path))
    plane = choice(EMISSION_PLANES, get(table,"plane","surface"), "$path.plane")
    fire_only = get(table,"fire_only",haskey(table,"detection"))
    fire_only isa Bool || throw(ArgumentError("$path.fire_only must be Boolean"))
    PotassiumLine(center,g,l,plane,fire_only)
end

valid_spike_pixels(ids) = ids isa AbstractVector && all(x -> x isa Int && x > 0,ids) && allunique(ids)
function spike_pixels(ids, name)
    valid_spike_pixels(ids) || throw(ArgumentError("$name requires distinct positive native pixel IDs"))
    return sort!(Int.(ids))
end

function spike_policy(value, name)
    isnothing(value) && return nothing
    fields(value, ("protected_pixels","footprints","fire_only"), name)
    fire_only = get(value,"fire_only",false)
    fire_only isa Bool || throw(ArgumentError("$name.fire_only must be Boolean"))
    policy = Dict(0=>spike_pixels(get(value,"protected_pixels",Int[]),"$name.protected_pixels"))
    overrides = get(value,"footprints",Dict())
    overrides isa AbstractDict || throw(ArgumentError("$name.footprints must be a table"))
    for (key,ids) in overrides
        fp = tryparse(Int,key)
        !isnothing(fp) && 1 <= fp <= 8 && string(fp) == key ||
            throw(ArgumentError("$name.footprints requires OCO footprint IDs 1 through 8"))
        policy[fp] = spike_pixels(ids,"$name.footprints.$key")
    end
    return SpikeEOFPolicy(policy,fire_only)
end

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
        isapprox(shape_at(window.sif_shape,window.reference_nm),1.;rtol=1e-8) ||
            throw(ArgumentError("$path SIF shape must be normalized to one at reference_nm"))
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

function parse_window(id, table)
    path = "windows.$id"
    fields(table, ("range_nm", "range_cm1", "path", "reference_nm", "continuum_degree", "polynomial", "continuum", "emission", "fit_space",
                   "states", "fixed_gases", "instrument", "potassium", "spike_eof","sif_shape","detector_offsets"), path)
    haskey(table, "range_cm1") && haskey(table, "range_nm") &&
        throw(ArgumentError("$path must specify a single spectral interval"))
    key = haskey(table, "range_cm1") ? "range_cm1" : "range_nm"
    limits = required(table,key,path)
    bounds = key == "range_cm1" ? reverse(1e7 ./ spectral_interval(limits,"$path.$key")) : limits

    fit_space = choice(FIT_SPACES, get(table, "fit_space", "radiance"), "$path.fit_space")
    continuum = haskey(table,"continuum") ?
        choice(CONTINUUM_PLACEMENTS,table["continuum"],"$path.continuum") : default_continuum(fit_space)
    emission = choice(EMISSION_PLANES, get(table, "emission", "none"), "$path.emission")
    instrument = choice(RESPONSE_SOURCES, get(table, "instrument", "prepared"), "$path.instrument")
    geometry = choice(OPTICAL_PATHS, get(table, "path", "reflected_sun"), "$path.path")
    potassium = haskey(table,"potassium") ? parse_potassium(table["potassium"],"$path.potassium") : nothing
    polynomial = if haskey(table,"polynomial")
        spec = table["polynomial"]
        fields(spec,("basis","degree"),"$path.polynomial")
        basis = choice(POLYNOMIAL_BASES,required(spec,"basis","$path.polynomial"),"$path.polynomial.basis")
        Polynomial(basis,required(spec,"degree","$path.polynomial"))
    end
    return Window(id; range_nm=bounds, reference_nm=get(table,"reference_nm",nothing),
                  continuum_degree=get(table,"continuum_degree",nothing), polynomial, continuum, emission, instrument,
                  states=get(table,"states",()), fixed_gases=get(table,"fixed_gases",()),
                  sif_shape=haskey(table,"sif_shape") ? parse_shape(table["sif_shape"],"$path.sif_shape") : nothing,
                  detector_offsets=parse_detector_offsets(get(table,"detector_offsets",[]),"$path.detector_offsets"),
                  path=geometry, potassium, spike_eof=spike_policy(get(table,"spike_eof",nothing),"$path.spike_eof"), fit_space)
end

"""Resolve the named states in the order declared by a window."""
function window_states(recipe::Recipe, window::Window)
    return Tuple(only(state for state in recipe.states if state.id == id) for id in window.states)
end

function validate_window_states(window, states)
    validate_window_options(window)
    path = "windows.$(window.id)"
    relative_count = count(s -> s.kind isa RelativeSIF, states)
    if window.fit_space isa LogRadianceSpace
        relative_count == (window.emission isa ApparentSIF ? 1 : 0) ||
            throw(ArgumentError("$path.log_radiance requires one relative_sif state for apparent emission and zero for no emission"))
    elseif relative_count > 0
        throw(ArgumentError("$path.relative_sif requires fit_space = \"log_radiance\" and apparent emission"))
    end
    window.path isa DirectSun && any(s -> s.kind isa ReflectorPressure, states) &&
        throw(ArgumentError("$path.direct_sun has no reflecting boundary"))
    if any(s -> effective_oxygen_path(s.kind), states)
        window.fixed_gases == ["O2"] ||
            throw(ArgumentError("$path effective O₂ path pressure requires fixed O₂ as its only absorber"))
    end
    isnothing(window.potassium) && any(s -> s.kind isa PotassiumWidth,states) &&
        throw(ArgumentError("$path needs a potassium line for its fitted width"))
    for kind in (Shift, SolarWavelengthState, ReflectorPressure, PotassiumWidth)
        count(state -> state.kind isa kind, states) <= 1 ||
            throw(ArgumentError("$path contains multiple $kind states"))
    end
    calibration = [state.kind.order for state in states if state.kind isa WavelengthCalibration]
    allunique(calibration) || throw(ArgumentError("$path contains duplicate wavelength calibration orders"))
    if !isempty(calibration)
        all(state -> !(state.kind isa Shift) || (isfinite(state.lower) && isfinite(state.upper)),states) ||
            throw(ArgumentError("$path needs finite common shift bounds with wavelength calibration terms"))
    end
    gases = filter(state -> state.kind isa GasProfileState, states)
    for species in unique(s.species for s in gases if s.kind isa ProfileMode)
        modes = filter(s->s.species==species && s.kind isa ProfileMode,gases)
        # Distinct sub-bases on disjoint pressure intervals are independent.
        for basis in unique(s.kind.basis for s in modes)
            active = filter(s->s.kind.basis===basis,modes)
            U = basis.vectors[:,[s.kind.index for s in active]]
            valid_mode_box(U,[s.lower for s in active],[s.upper for s in active]) ||
                throw(ArgumentError("$path active mode bounds allow negative gas VMR"))
        end
    end
    absorbing = union(window.fixed_gases,[s.species for s in gases])
    for name in absorbing
        isotope = isotope_for_id(name)
        if !isnothing(isotope) && gas_id(isotope.gas) in absorbing
            throw(ArgumentError("$path uses both $name and its whole-molecule absorber $(gas_id(isotope.gas))"))
        end
    end
    if !isempty(gases) && any(state -> state.kind isa ReflectorPressure, states)
        throw(ArgumentError("$path: a fitted reflecting boundary currently requires fixed gas profiles"))
    end

    for (index, gas) in pairs(gases)
        species = gas.species
        species in window.fixed_gases && throw(ArgumentError("$path both fixes and fits $species"))
        lower, upper = gas.pressure_hpa
        for other in gases[1:index-1]
            other.species == species || continue
            if gas.kind isa ArchivedOCOSubcolumn || other.kind isa ArchivedOCOSubcolumn
                gas.kind isa ArchivedOCOSubcolumn && other.kind isa ArchivedOCOSubcolumn ||
                    throw(ArgumentError("$path mixes archive OCO and physical pressure groups for $species"))
                lo, hi = gas.kind.fractions
                other_lo, other_hi = other.kind.fractions
                max(lo,other_lo) < min(hi,other_hi) &&
                    throw(ArgumentError("$path has overlapping OCO pressure group interiors for $species"))
                continue
            end
            if gas.kind isa ProfileMode && other.kind isa ProfileMode && gas.kind.basis === other.kind.basis
                gas.kind.index != other.kind.index || throw(ArgumentError("$path repeats a profile mode"))
                continue
            end
            other_lower, other_upper = other.pressure_hpa
            if max(lower, other_lower) < min(upper, other_upper)
                throw(ArgumentError("$path has overlapping pressure groups for $species"))
            end
        end
    end
    return nothing
end

function parse_solver(table)
    fields(table, ("algorithm", "max_iter", "tolerance"), "solver")
    algorithm = choice(SOLVERS, get(table, "algorithm", "safeguarded_gauss_newton"), "solver.algorithm")
    iterations = get(table, "max_iter", 20)
    tolerance = Float64(get(table, "tolerance", 1e-4))
    iterations isa Integer && iterations > 0 && isfinite(tolerance) && tolerance > 0 ||
        throw(ArgumentError("invalid solver.max_iter or solver.tolerance"))
    return algorithm(max_iter=iterations, tol=tolerance)
end

Recipe(table::AbstractDict; directory=pwd()) = build_recipe(table,directory,nothing)

function dictionary_recipe_snapshot(table,directory)
    supported = true
    io = IOBuffer()
    TOML.print(io,table;sorted=true) do _
        # Custom Julia providers can accept values without a TOML representation.
        supported = false
        return ""
    end
    return supported ? RecipeSnapshot(String(take!(io)),directory,nothing) : nothing
end

function build_recipe(table,directory,snapshot)
    fields(table, ("recipe_version", "windows", "states", "profiles", "solver", "spectroscopy", "solar", "radiative_transfer", "column_ratios", "cloud_screen"), "recipe")
    get(table, "recipe_version", nothing) === 1 || throw(ArgumentError("expected recipe_version = 1"))
    window_tables = required(table, "windows", "recipe")
    isempty(window_tables) && throw(ArgumentError("recipe.windows is empty"))
    profiles = Dict(id=>parse_profile(id,value,directory) for (id,value) in get(table,"profiles",Dict()))
    windows = Tuple(parse_window(id,expand_profile_names(window_tables[id],profiles)) for id in sort!(collect(keys(window_tables))))

    state_tables = get(table, "states", Dict())
    base = abspath(directory)
    source = isnothing(snapshot) ? dictionary_recipe_snapshot(table,base) : snapshot
    isdisjoint(keys(state_tables),keys(profiles)) || throw(ArgumentError("duplicate profile and state ID"))
    states = (Tuple(parse_state(id,options,base) for (id,options) in state_tables)...,
              (s for profile in values(profiles) for s in profile.states)...)

    algorithm = parse_solver(get(table, "solver", Dict()))
    providers = spectroscopy_config(get(table, "spectroscopy", Dict()), base)
    solar = solar_config(get(table, "solar", Dict()), base)
    radiative_transfer = haskey(table,"radiative_transfer") ?
        radiative_transfer_config(table["radiative_transfer"],base) : NonScattering()
    detection = Dict{String,PotassiumDetection}()
    for w in windows
        line = get(window_tables[w.id],"potassium",nothing)
        if !isnothing(line) && haskey(line,"detection")
            detection[w.id] = potassium_detection(line["detection"],"windows.$(w.id).potassium.detection")
        end
    end
    ratios = ColumnRatio[parse_column_ratio(id,t) for (id,t) in sort!(collect(get(table,"column_ratios",Dict()));by=first)]
    cloud = haskey(table,"cloud_screen") ? parse_cloud_screen(table["cloud_screen"]) : nothing
    return assemble_model(windows,states,algorithm,providers,solar,detection,source,radiative_transfer,ratios,cloud)
end

"""Read a version-1 recipe, resolving input paths relative to its TOML file."""
function read_recipe(path)
    absolute = abspath(path)
    text = read(absolute,String)
    table = TOML.tryparse(text)
    if table isa TOML.ParserError
        table.filepath = absolute
        throw(table)
    end
    directory = dirname(absolute)
    return build_recipe(table,directory,RecipeSnapshot(text,directory,absolute))
end

# Path lengths apply to the incident and viewing legs independently.
struct PlaneParallelAirMass end
struct ArchivedOCOAirMass end
geometry_name(::PlaneParallelAirMass) = "plane_parallel"
geometry_name(::ArchivedOCOAirMass) = "oco_v42_4"
within_solar_range(::PlaneParallelAirMass,s) = 0 <= s < 90
within_solar_range(::ArchivedOCOAirMass,s) = 0 < s < 85
slant_air_mass(::PlaneParallelAirMass,z) = secd(z)
slant_air_mass(::ArchivedOCOAirMass,z) = inv(cosd(z) + 0.50572 * (96.07995-z)^(-1.6364))

struct HydrostaticOCOAtmosphere end
struct ArchivedOCOAtmosphere end
atmosphere_name(::HydrostaticOCOAtmosphere) = "hydrostatic"
atmosphere_name(::ArchivedOCOAtmosphere) = "oco_v42_4"

"""Native OCO L1B/Met inputs, detector sampling and optional one-based subsets."""
struct OCOInput
    l1b::String
    met::String
    frames::Union{Nothing,Vector{Int}}
    footprints::Union{Nothing,Vector{Int}}
    grid_step_nm::Float64
    pixel_ranges::Dict{String,UnitRange{Int}}
    gas_vmr::Dict{String,NativeGasInput}
    detector_pixels::Dict{String,Dict{Int,UnitRange{Int}}}
    detector_pixel_map_path::Union{String,Nothing}
    detector_pixel_map_sha256::Union{String,Nothing}
    detector_quality::Symbol
    geometry::Union{PlaneParallelAirMass,ArchivedOCOAirMass}
    atmosphere::Union{HydrostaticOCOAtmosphere,ArchivedOCOAtmosphere}
    workers::Union{Int,Nothing}
    window_grid_step_nm::Dict{String,Float64}
    continue_from::Union{String,Nothing}

    function OCOInput(l1b,met,frames,footprints,step,ranges,vmr,pixels,path,digest,quality,
                      geometry=PlaneParallelAirMass(), atmosphere=HydrostaticOCOAtmosphere(), workers=nothing, window_steps=Dict{String,Float64}(), continue_from=nothing)
        inputs = vmr isa Dict{String,NativeGasInput} ? vmr :
            Dict{String,NativeGasInput}(gas => value isa FixedInput ? value : Float64(value)
                                       for (gas,value) in vmr)
        isnothing(workers) || (workers isa Int && workers > 0) ||
            throw(ArgumentError("oco.workers must be a positive integer"))
        return new(l1b,met,frames,footprints,step,ranges,inputs,pixels,path,digest,quality,geometry,atmosphere,workers,window_steps,continue_from)
    end
end

OCOInput(l1b,met,frames,footprints,step,ranges,vmr,pixels,path,digest) =
    OCOInput(l1b,met,frames,footprints,step,ranges,vmr,pixels,path,digest,:strict)
OCOInput(l1b,met,frames,footprints,step,ranges,vmr) =
    OCOInput(l1b,met,frames,footprints,step,ranges,vmr,Dict{String,Dict{Int,UnitRange{Int}}}(),nothing,nothing)

function detector_range(bounds, name)
    bounds isa AbstractVector && length(bounds) == 2 && all(x -> x isa Int,bounds) &&
        1 <= bounds[1] <= bounds[2] || throw(ArgumentError("$name requires an inclusive one-based [first,last] pixel range"))
    return bounds[1]:bounds[2]
end

function detector_pixel_map(source, directory, recipe, ranges, footprints)
    pixels = Dict{String,Dict{Int,UnitRange{Int}}}()
    isnothing(source) && return pixels, nothing, nothing
    path = source isa String ? normpath(joinpath(directory,source)) : nothing
    contents = isnothing(path) ? nothing : read(path,String)
    data = isnothing(contents) ? source : TOML.parse(contents)
    fields(data, ("windows",), "detector_pixel_map")
    windows = required(data, "windows", "detector_pixel_map")
    fields(windows, [w.id for w in recipe.windows], "detector_pixel_map.windows")
    isempty(windows) && throw(ArgumentError("detector_pixel_map.windows is empty"))
    for (id, entry) in windows
        name = "detector_pixel_map.windows.$id"
        haskey(ranges,id) && throw(ArgumentError("both pixel_ranges and a fixed detector map supplied for $id"))
        fields(entry, ("range_nm","pixels","footprints"), name)
        if haskey(entry,"range_nm")
            declared = interval(entry["range_nm"], "$name.range_nm")
            nominal = only(w.range_nm for w in recipe.windows if w.id == id)
            all(isapprox.(declared,nominal;rtol=0,atol=1e-9)) ||
                throw(ArgumentError("$name.range_nm does not match the science recipe"))
        end
        selected = Dict{Int,UnitRange{Int}}()
        # Footprint zero denotes the default range. Native footprint IDs start at one.
        haskey(entry,"pixels") && (selected[0] = detector_range(entry["pixels"], "$name.pixels"))
        overrides = get(entry,"footprints",Dict())
        overrides isa AbstractDict || throw(ArgumentError("$name.footprints must be a table"))
        for (key,bounds) in overrides
            fp = tryparse(Int,key)
            !isnothing(fp) && 1 <= fp <= 8 && key == string(fp) ||
                throw(ArgumentError("$name.footprints requires OCO footprint IDs 1 through 8"))
            selected[fp] = detector_range(bounds, "$name.footprints.$key")
        end
        required_footprints = isnothing(footprints) ? (1:8) : footprints
        haskey(selected,0) || all(fp -> haskey(selected,fp),required_footprints) ||
            throw(ArgumentError("$name lacks a pixel range for a requested footprint"))
        pixels[id] = selected
    end
    return pixels, path, isnothing(contents) ? nothing : bytes2hex(sha256(contents))
end

function native_indices(table, key)
    haskey(table,key) || return nothing
    values = table[key]
    values isa AbstractVector && !isempty(values) && all(x -> x isa Int && x > 0,values) &&
        allunique(values) || throw(ArgumentError("oco.$key requires distinct positive integer indices"))
    return sort(values)
end

function parse_native_gas_input(gas, value, directory=pwd())
    path = "oco.gas_vmr.$gas"
    water = uppercase(gas) == "H2O"
    if value isa AbstractDict
        source = required(value,"source",path)
        if source in ("specified","constant")
            fields(value,("source","value","unit"),path)
            water && throw(ArgumentError("native H2O comes from Met specific humidity"))
            fraction = required(value,"value",path)
            valid_dry_fraction(fraction) || throw(ArgumentError("$path requires a dry-air mole fraction"))
            unit = prior_string(value,"unit",path)
            isnothing(unit) || unit == "1" || throw(ArgumentError("$path.unit must be 1"))
            return FixedInput(Specified(Float64(fraction);unit))
        end
        if source == "physical_estimate"
            if water
                fields(value,("source","provider"),path)
                get(value,"provider","oco_meteorology") == "oco_meteorology" ||
                    throw(ArgumentError("$path requires the oco_meteorology provider"))
                return NATIVE_WATER_INPUT
            end
            provider = prior_string(value,"provider",path)
            provider in (nothing,"oco_meteorology","oco_geometry") &&
                throw(ArgumentError("$path requires a custom dry mole-fraction provider"))
            return FixedInput(parse_value_source(value,path,directory))
        end
        throw(ArgumentError("unknown $path.source: $source"))
    end
    water && throw(ArgumentError("native H2O comes from Met specific humidity"))
    valid_dry_fraction(value) || throw(ArgumentError("$path requires a dry-air mole fraction"))
    return Float64(value)
end

function checked_grid_spacing(value, key)
    value isa Real && !(value isa Bool) && isfinite(value) && value > 0 ||
        throw(ArgumentError("$key must be positive and finite"))
    return Float64(value)
end

grid_spacing(input::OCOInput,window) = get(input.window_grid_step_nm,window.id,input.grid_step_nm)

function oco_input(table, directory, recipe)
    fields(table, ("l1b","met","frames","footprints","grid_step_nm","pixel_ranges","detector_pixel_map","gas_vmr","detector_quality","geometry","atmosphere","workers","window_grid_step_nm","continue_from"), "oco")
    path(key) = normpath(joinpath(directory,required(table,key,"oco")))
    step = checked_grid_spacing(get(table,"grid_step_nm",0.002),"oco.grid_step_nm")
    steps = fields(get(table,"window_grid_step_nm",Dict()), [w.id for w in recipe.windows], "oco.window_grid_step_nm")
    window_steps = Dict{String,Float64}(k => checked_grid_spacing(v,"oco.window_grid_step_nm.$k") for (k,v) in steps)
    ranges = Dict{String,UnitRange{Int}}()
    for (win, bounds) in fields(get(table,"pixel_ranges",Dict()), [w.id for w in recipe.windows], "oco.pixel_ranges")
        ranges[win] = detector_range(bounds,"oco.pixel_ranges.$win")
    end
    vmr = Dict{String,NativeGasInput}("O2"=>NATIVE_OXYGEN_INPUT)
    configured_vmr = get(table,"gas_vmr",Dict())
    configured_vmr isa AbstractDict || throw(ArgumentError("oco.gas_vmr must be a table"))
    ids = Set{String}()
    for (name,value) in configured_vmr
        gas = gas_id(name)
        gas in ids && throw(ArgumentError("duplicate oco.gas_vmr binding for $gas"))
        push!(ids,gas)
        vmr[gas] = parse_native_gas_input(gas,value,abspath(directory))
    end
    footprints = native_indices(table,"footprints")
    pixels,map_path,map_hash = detector_pixel_map(get(table,"detector_pixel_map",nothing),directory,recipe,ranges,footprints)
    quality = get(table,"detector_quality","strict")
    quality in ("strict","early_o2_spatial","oco_v42_4") || throw(ArgumentError("unknown oco.detector_quality: $quality"))
    geometry = choice(Dict("plane_parallel"=>PlaneParallelAirMass(), "oco_v42_4"=>ArchivedOCOAirMass()),
                      get(table,"geometry","plane_parallel"),"oco.geometry")
    atmosphere = choice(Dict("hydrostatic"=>HydrostaticOCOAtmosphere(), "oco_v42_4"=>ArchivedOCOAtmosphere()),
                        get(table,"atmosphere","hydrostatic"),"oco.atmosphere")
    predecessor = prior_string(table,"continue_from","oco")
    continue_from = isnothing(predecessor) ? nothing : normpath(joinpath(directory,predecessor))
    return OCOInput(path("l1b"),path("met"),native_indices(table,"frames"),footprints,
                    step,ranges,vmr,pixels,map_path,map_hash,Symbol(quality),geometry,atmosphere,get(table,"workers",nothing),window_steps,continue_from)
end

"""Read a run file. Paths are relative to the TOML containing the path."""
function read_run(path)
    table = fields(parsefile(path), ("run_version", "recipe", "scene", "oco", "output", "backend", "precision", "fire",
        "layer_optics"), "run")
    get(table, "run_version", nothing) === 1 || throw(ArgumentError("expected run_version = 1"))
    directory = dirname(abspath(path))
    resolve(key) = normpath(joinpath(directory, required(table, key, "run")))
    recipe_path = resolve("recipe")
    backend = choice(BACKENDS, get(table, "backend", "cpu"), "run.backend")
    precision = choice(PRECISIONS, get(table, "precision", "Float64"), "run.precision")
    layer_optics = choice(LAYER_OPTICS, get(table,"layer_optics","full_layers"),"run.layer_optics")
    xor(haskey(table,"scene"),haskey(table,"oco")) || throw(ArgumentError("supply exactly one of scene or [oco]"))
    recipe = read_recipe(recipe_path)
    input = haskey(table,"oco") ? oco_input(table["oco"],directory,recipe) : resolve("scene")
    ids = haskey(table,"fire") ? fire_ids(table["fire"]) : Set{Int64}()
    return Run(recipe, recipe_path, input, resolve("output"), backend, precision, ids, layer_optics)
end
