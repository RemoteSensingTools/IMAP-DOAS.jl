# The `State` type: a fitted quantity with its kind, prior, bounds, step, unit, first
# guess and sequence policy.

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

# The pressure layers of a gas state's reference amount: an archived subcolumn
# selects whole layers by its pressure fractions, a scale state by its hPa bounds.
reference_layers(kind::StateKind, state, context) =
    throw(ArgumentError("gas_reference requires a scale or log_scale state"))
function reference_layers(kind::Union{GasScale,GasLogScale}, state, context)
    lo, hi = state.pressure_hpa
    return (lo .< context.pressure) .& (context.pressure .<= hi)
end
function reference_layers(kind::ArchivedOCOSubcolumn, state, context)
    lookup,bottom = archived_oco_pressure(context.window,state.species,context.pressure)
    return archived_oco_layers(kind,lookup,bottom)
end

value_units(state::State) = state.unit

configured_value(::Any) = NaN
configured_value(source::Specified) = Float64(source.value)
configured_mean(prior::GaussianPrior, state) = configured_value(prior.center)
configured_mean(prior::Uninformative, state) = isnothing(prior.initial) ?
    clamp(nominal_prior_initial(state.kind),state.lower,state.upper) : configured_value(prior.initial)
configured_sigma(prior::GaussianPrior) = configured_value(prior.uncertainty)
configured_sigma(::Uninformative) = Inf

"""The process noise a state's sequence prior adds per step: none (`Inf`, no walk) for an independent state."""
sequence_walk_sigma(sequence::PreviousAccepted) = sequence.process_sigma
sequence_walk_sigma(::Independent) = Inf

function Base.getproperty(state::State, key::Symbol)
    key === :mean && return configured_mean(getfield(state,:prior),state)
    key === :sigma && return configured_sigma(getfield(state,:prior))
    key === :walk_sigma && return sequence_walk_sigma(getfield(state,:sequence))
    key === :accept_chi2 && return getfield(state,:sequence).accept_chi2
    return getfield(state,key)
end
Base.propertynames(state::State, private::Bool=false) =
    (fieldnames(typeof(state))..., :mean, :sigma, :walk_sigma, :accept_chi2)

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
    check_kind_bounds(kind,state,path)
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
