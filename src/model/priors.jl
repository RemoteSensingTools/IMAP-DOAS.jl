# Prior types and their resolution per sounding (`resolve_state_prior`): value sources,
# Gaussian and uninformative priors and sequence (walking) policies.

"""A configured, observed or physically estimated value."""
abstract type AbstractValueSource end
"""A statistical prior law in a fitted state's coordinate."""
abstract type AbstractStatePrior end
"""A policy for carrying information between soundings."""
abstract type AbstractSequencePolicy end

"""A configured value in the target's units unless a unit is supplied."""
struct Specified{T} <: AbstractValueSource
    value::T
    unit::Union{Nothing,String}
end
Specified(value; unit=nothing) = Specified(value, unit)

"""A required prepared-observation field in the target's units unless a unit is supplied."""
struct SceneField <: AbstractValueSource
    path::String
    unit::Union{Nothing,String}
end
SceneField(path; unit=nothing) = SceneField(path, unit)

"""A value derived by a physical provider. Extend `estimate` to evaluate a provider."""
struct PhysicalEstimate{P} <: AbstractValueSource
    provider::P
end

"""A sourced value used as a fixed input to the forward model."""
struct FixedInput{S<:AbstractValueSource}
    source::S
end

"""A bounded initial value with zero prior precision. The nominal initial value is used when omitted."""
struct Uninformative{I<:Union{Nothing,AbstractValueSource}} <: AbstractStatePrior
    initial::I
    reason::Union{Nothing,String}
end
Uninformative(initial=nothing; reason=nothing) =
    Uninformative(initial isa Real ? Specified(initial) : initial, reason)

"""A Gaussian center and standard deviation. With no uncertainty source, require one from the center estimate."""
struct GaussianPrior{M<:AbstractValueSource,U<:Union{Nothing,AbstractValueSource}} <: AbstractStatePrior
    center::M
    uncertainty::U
    reason::Union{Nothing,String}
end
GaussianPrior(center::AbstractValueSource, uncertainty=nothing; reason=nothing) =
    GaussianPrior(center, uncertainty isa Real ? Specified(uncertainty) : uncertainty, reason)
GaussianPrior(center::Real, uncertainty; reason=nothing) =
    GaussianPrior(Specified(center), uncertainty; reason)

"""Resolve each sounding independently."""
struct Independent <: AbstractSequencePolicy
    accept_chi2::Float64
    reason::Union{Nothing,String}
end
Independent(; reason=nothing) = Independent(Inf, reason)

"""Propagate an adjacent accepted posterior with independent Gaussian process noise."""
struct PreviousAccepted <: AbstractSequencePolicy
    process_sigma::Float64
    accept_chi2::Float64
    reason::Union{Nothing,String}
    function PreviousAccepted(process_sigma, accept_chi2=Inf; reason=nothing)
        isfinite(process_sigma) && process_sigma > 0 && accept_chi2 > 0 ||
            throw(ArgumentError("previous_accepted requires positive finite process_sigma and positive accept_chi2"))
        new(process_sigma, accept_chi2, reason)
    end
end

"""Numerical base prior and the origins of its initial value or center and uncertainty."""
struct ResolvedPrior
    mean::Float64
    sigma::Float64
    upper::Float64
    mean_source::String
    sigma_source::String
end

"""
    estimate(source, target, context)

Resolve a value from an observation context. Provider methods return a named
tuple with `value`, `units`, `origin` and optionally `uncertainty` in the same
units. The origin can be a string or a named tuple with `source` and optional
`field` and `transformation`. For a fitted state, the target is its full
`State` descriptor.
"""
function estimate end
estimate(input::FixedInput, target, context) = estimate(input.source, target, context)

value_units(target) = nothing
estimate(source::Specified, target, context) =
    (; source.value, units=isnothing(source.unit) ? value_units(target) : source.unit,
       uncertainty=nothing, origin="specified")

"""Inputs available to fitted-state value sources during scene preparation."""
struct PreparedPriorContext{G,P,D,V,S,C,N}
    window::G
    pressure::P
    dry::D
    vmr::V
    spectroscopy::S
    coefficients::C
    states::N
    frame::Int
    footprint::Int
    sounding_id::Int64
end

function estimate(source::SceneField, target, context::PreparedPriorContext)
    haskey(context.window, source.path) ||
        throw(ArgumentError("missing scene field $(source.path)"))
    value, field_unit = read_prior_field(context.window,source.path)
    if !isnothing(field_unit) && !isnothing(source.unit) && source.unit != field_unit
        throw(ArgumentError("scene field $(source.path) has units $(repr(field_unit)), expected $(repr(source.unit))"))
    end
    units = isnothing(field_unit) ? source.unit : field_unit
    (; value, units=isnothing(units) ? value_units(target) : units,
       uncertainty=nothing, origin="scene_field:$(source.path)")
end

read_prior_field(g, path) = (sample(g,path), nothing)
function read_prior_field(g::Union{Group,File}, path)
    node = g[path]
    try
        node isa Dataset || throw(ArgumentError("$path must be a dataset"))
        attrs = attributes(node)
        unit = haskey(attrs,"units") ? read(attrs,"units") : nothing
        return read(node), unit
    finally
        close(node)
    end
end

"""Center a gas scale on its actual spectroscopy profile or prepared optical depth."""
struct GasReference end

scene_vmr_origin(g,species) = optional(g,"prior_vmr_origin/$species",nothing)

function estimate(::PhysicalEstimate{GasReference}, state, context::PreparedPriorContext)
    selected = reference_layers(state.kind, state, context)
    provider = get(context.spectroscopy, state.species, PreparedDepth())
    origin = reference_origin(provider, state, context, selected)
    return (; value=nominal_prior_initial(state.kind), units=state.unit, uncertainty=nothing, origin)
end

# `reference_layers` (state.jl) selects the pressure layers of the reference amount.
# Prepared optical depths: the reference is the prepared gas column (for H₂O over the
# whole group, the slant-column anchor). Other spectroscopy: the scene's prior VMR.
function reference_origin(::PreparedDepth, state, context, selected)
    species = state.species
    index = findfirst(s -> s.id == state.id, context.states)
    !isnothing(index) && any(>(0), view(context.coefficients,:,index)) ||
        throw(ArgumentError("gas_reference needs positive optical depth/$species in the selected pressure group"))
    whole_group = all(selected)
    anchor = species == "H2O" && whole_group ? quantity(context.window,"h2o_anchor_kg_m2",nothing) : nothing
    isnothing(anchor) && return "gas_reference:optical_depth/$species"
    anchor isa Real && isfinite(anchor) && anchor > 0 ||
        throw(ArgumentError("gas_reference requires a finite positive h2o_anchor_kg_m2"))
    return "gas_reference:h2o_anchor_kg_m2"
end
function reference_origin(provider, state, context, selected)
    species = state.species
    profile = get(context.vmr, species, nothing)
    !isnothing(profile) && any(i -> selected[i] &&
                                  context.dry[i] > 0 && profile[i] > 0, eachindex(context.pressure)) ||
        throw(ArgumentError("gas_reference needs a positive prior_vmr/$species column in the selected pressure group"))
    origin = "gas_reference:prior_vmr/$species"
    profile_origin = scene_vmr_origin(context.window,species)
    isnothing(profile_origin) || (origin *= " ($(prior_origin(profile_origin)))")
    return origin
end

"""
    parse_provider(::Val{name}, table, directory)
    parse_provider(::Val{name}, table)

Create a physical provider for a TOML value source. The table contains
`source`, `provider` and the provider-specific options. The three-argument
form receives the directory of the TOML declaring the source for resolving
relative input files. The default delegates to an existing two-argument method.
"""
function parse_provider(::Val{name}, table) where name
    throw(ArgumentError("unknown physical provider $name"))
end
parse_provider(name::Val, table, directory) = parse_provider(name,table)
function parse_provider(::Val{:gas_reference}, table)
    fields(table, ("source","provider"), "gas_reference source")
    return GasReference()
end

"""
    provider_provenance(provider)

Describe a physical provider's resolved configuration and external inputs in a
TOML-compatible dictionary with string keys. File-backed providers can include
absolute paths and SHA-256 digests of the bytes used to construct the provider.
Providers without a method contribute an empty dictionary.
"""
provider_provenance(provider) = Dict{String,Any}()

function parse_value_source(table, path, directory=pwd())
    table isa AbstractDict || throw(ArgumentError("$path must be a value-source table"))
    source = required(table, "source", path)
    if source == "specified"
        fields(table, ("source","value","unit"), path)
        return Specified(required(table,"value",path); unit=prior_string(table,"unit",path))
    elseif source == "scene_field"
        fields(table, ("source","path","unit"), path)
        dataset = prior_string(table,"path",path)
        isnothing(dataset) && throw(ArgumentError("missing $path.path"))
        return SceneField(dataset; unit=prior_string(table,"unit",path))
    elseif source == "physical_estimate"
        name = prior_string(table,"provider",path)
        isnothing(name) && throw(ArgumentError("missing $path.provider"))
        try
            return PhysicalEstimate(parse_provider(Val(Symbol(name)),table,directory))
        catch err
            err isa ArgumentError || rethrow()
            throw(ArgumentError("$path: $(err.msg)"))
        end
    end
    throw(ArgumentError("$path.source must be specified, scene_field or physical_estimate"))
end

function prior_string(table, key, path)
    haskey(table,key) || return nothing
    value = table[key]
    value isa AbstractString && !isempty(strip(value)) ||
        throw(ArgumentError("$path.$key must be a nonempty string"))
    return String(strip(value))
end

function prior_number(value, path)
    value isa Real && !(value isa Bool) || throw(ArgumentError("$path must be a real number"))
    return Float64(value)
end

function parse_prior(table, path, directory=pwd())
    table isa AbstractDict || throw(ArgumentError("$path must be a table"))
    kind = required(table,"kind",path)
    reason = prior_string(table,"reason",path)
    if kind == "uninformative"
        fields(table, ("kind","initial","reason"), path)
        initial = get(table,"initial",nothing)
        if initial isa AbstractDict
            initial = parse_value_source(initial,"$path.initial",directory)
        elseif !isnothing(initial)
            initial = prior_number(initial,"$path.initial")
        end
        return Uninformative(initial; reason)
    elseif kind == "gaussian"
        fields(table, ("kind","center","uncertainty","reason"), path)
        center = parse_value_source(required(table,"center",path),"$path.center",directory)
        uncertainty = haskey(table,"uncertainty") ?
            parse_value_source(table["uncertainty"],"$path.uncertainty",directory) : nothing
        return GaussianPrior(center,uncertainty; reason)
    end
    throw(ArgumentError("$path.kind must be uninformative or gaussian"))
end

function parse_sequence(table, path)
    table isa AbstractDict || throw(ArgumentError("$path must be a table"))
    kind = required(table,"kind",path)
    reason = prior_string(table,"reason",path)
    if kind == "independent"
        fields(table, ("kind","reason"), path)
        return Independent(; reason)
    elseif kind == "previous_accepted"
        fields(table, ("kind","process_sigma","accept_chi2","reason"), path)
        process = prior_number(required(table,"process_sigma",path),"$path.process_sigma")
        acceptance = prior_number(get(table,"accept_chi2",Inf),"$path.accept_chi2")
        return PreviousAccepted(process, acceptance; reason)
    end
    throw(ArgumentError("$path.kind must be independent or previous_accepted"))
end

# A configured value checks what it carries: a unit (specified values and scene
# fields) and a number (specified values). Providers and `nothing` carry neither.
validate_configured_value(source, state, path, is_sigma) = nothing
function validate_configured_value(source::SceneField, state, path, is_sigma)
    isnothing(source.unit) || source.unit == state.unit ||
        throw(ArgumentError("$path expected units $(state.unit), got $(source.unit)"))
    return nothing
end
function validate_configured_value(source::Specified, state, path, is_sigma)
    isnothing(source.unit) || source.unit == state.unit ||
        throw(ArgumentError("$path expected units $(state.unit), got $(source.unit)"))
    value = prior_number(source.value,path)
    isfinite(value) && (is_sigma ? value > 0 : state.lower <= value <= state.upper) ||
        throw(ArgumentError("$path must be finite and $(is_sigma ? "positive" : "within state bounds")"))
    return nothing
end

validate_configured_prior(state, path) = validate_configured_prior(state.prior, state, path)
validate_configured_prior(prior::AbstractStatePrior, state, path) = nothing
function validate_configured_prior(prior::GaussianPrior, state, path)
    validate_configured_value(prior.center,state,"$path.prior.center",false)
    validate_configured_value(prior.uncertainty,state,"$path.prior.uncertainty",true)
    isnothing(prior.uncertainty) && prior.center isa Union{Specified,SceneField} &&
        throw(ArgumentError("$path.prior requires an uncertainty source"))
    return nothing
end
validate_configured_prior(prior::Uninformative, state, path) =
    validate_configured_value(prior.initial,state,"$path.prior.initial",false)

has_prior_fields(::Any) = false
@inline has_prior_fields(::NamedTuple{names}) where names = :value in names && :units in names && :origin in names

function state_estimate(source, state, context, role)
    try
        applicable(estimate,source,state,context) ||
            throw(ArgumentError("no estimate for $(typeof(source)) and $(typeof(state.kind))"))
        result = estimate(source,state,context)
        has_prior_fields(result) ||
            throw(ArgumentError("provider must return value, units and origin"))
        valid_prior_origin(result.origin) ||
            throw(ArgumentError("provider must return a nonempty origin or an origin record with a source"))
        result.units isa AbstractString && result.units == state.unit ||
            throw(ArgumentError("$(prior_origin(result.origin)) has units $(repr(result.units)), expected $(state.unit)"))
        return result
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("state $(state.id) prior $role: $(err.msg)"))
    end
end

prior_origin(origin) = string(origin)
valid_prior_origin(origin) = false
valid_prior_origin(origin::AbstractString) = !isempty(strip(origin))
function valid_prior_origin(origin::NamedTuple)
    source = get(origin,:source,nothing)
    return source isa Union{AbstractString,Symbol} && !isempty(strip(string(source)))
end
function prior_origin(origin::NamedTuple)
    source = get(origin,:source,nothing)
    isnothing(source) && return string(origin)
    field = get(origin,:field,nothing)
    label = isnothing(field) ? string(source) : "$source:$field"
    transformation = get(origin,:transformation,nothing)
    return isnothing(transformation) ? label : "$label ($transformation)"
end

function resolve_base(prior::Uninformative, state, context, upper)
    if isnothing(prior.initial)
        initial = clamp(nominal_prior_initial(state.kind), state.lower, upper)
        return (; mean=initial, sigma=Inf, mean_source="bounded_nominal_initial", sigma_source="no_penalty")
    end
    result = state_estimate(prior.initial,state,context,"initial")
    return (; mean=result.value, sigma=Inf, mean_source=result.origin, sigma_source="no_penalty")
end

function resolve_base(prior::GaussianPrior, state, context, upper)
    center = state_estimate(prior.center,state,context,"center")
    if isnothing(prior.uncertainty)
        uncertainty = get(center,:uncertainty,nothing)
        isnothing(uncertainty) &&
            throw(ArgumentError("state $(state.id) prior requires an uncertainty in $(state.unit)"))
        return (; mean=center.value, sigma=uncertainty, mean_source=center.origin, sigma_source=center.origin)
    end
    uncertainty = state_estimate(prior.uncertainty,state,context,"uncertainty")
    return (; mean=center.value, sigma=uncertainty.value, mean_source=center.origin, sigma_source=uncertainty.origin)
end

scene_prior_field(g,key) = sample(g,key)
scene_prior_field(g,key,default) = optional(g,key,default)

function resolve_state_prior(state, context)
    g = context.window
    id = state.id
    upper = prior_number(scene_prior_field(g,"prior_upper/$id",state.upper),"state $id prior upper")
    state.lower < upper || throw(ArgumentError("invalid scene prior bounds for $id"))
    state.kind isa ProfileMode && upper > state.upper &&
        throw(ArgumentError("scene upper bound for profile mode $id must stay within its configured nonnegative VMR bounds"))
    base = resolve_base(state.prior,state,context,upper)
    mean, sigma = base.mean, base.sigma
    mean_source, sigma_source = base.mean_source, base.sigma_source
    if state.legacy_prior
        mean_key, sigma_key = "prior_mean/$id", "prior_sigma/$id"
        if haskey(g,mean_key)
            mean = scene_prior_field(g,mean_key)
            mean_source = "scene_field:$mean_key"
        end
        if haskey(g,sigma_key)
            sigma = scene_prior_field(g,sigma_key)
            sigma_source = "scene_field:$sigma_key"
        end
    end
    mean = prior_number(mean,"state $id prior center or initial")
    sigma = prior_number(sigma,"state $id prior uncertainty")
    isfinite(mean) && state.lower <= mean <= upper ||
        throw(ArgumentError("state $id prior center or initial lies outside its scene bounds"))
    sigma > 0 && (state.legacy_prior || state.prior isa Uninformative || isfinite(sigma)) ||
        throw(ArgumentError("state $id prior uncertainty must be positive and finite for an explicit Gaussian"))
    return ResolvedPrior(mean,sigma,upper,prior_origin(mean_source),prior_origin(sigma_source))
end
