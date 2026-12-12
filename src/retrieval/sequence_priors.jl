# Walking priors: the posterior of an accepted fit carried to the next frame of the same
# footprint, with its trace (`walk_history`, `save_walk!`).

const PriorTrace = @NamedTuple{id::String,base_mean::Float64,base_sigma::Float64,
    mean_source::String,sigma_source::String,lower::Float64,upper::Float64,
    sequence_status::String,previous_frame::Int,previous_sounding_id::Int64,warm_started::Bool,initial_source::String}

struct WalkPosterior{T<:AbstractFloat}
    warm::Dict{String,T}
    sigma::T
end

struct WalkRecord{T<:AbstractFloat}
    frame::Int
    sounding_id::Int64
    is_fire::Bool
    posterior::Union{Nothing,WalkPosterior{T}}
end

walk_history() = Dict{Tuple{String,Int},WalkRecord}()
walk_history(::Type{T}) where T = Dict{Tuple{String,Int},WalkRecord{T}}()

function shared_prior_source(evidence,owners)
    source = evidence(last(first(owners)))
    all(owner -> evidence(last(owner)) == source,owners) && return source
    return join((name * ": " * evidence(prior) for (name,prior) in owners)," | ")
end

owns_state(window,id) = id in window.window.states
owns_states(window,id,shift_id) = owns_state(window,id) && owns_state(window,shift_id)

function prior_owners(group,id)
    owners = Pair{String,ResolvedPrior}[]
    for window in group
        owns_state(window,id) && push!(owners,window.window.id => window.priors[id])
    end
    return owners
end

function previous_status(previous, scene)
    isnothing(previous) && return "no_previous"
    previous.frame + 1 == scene.frame || return "frame_gap"
    isnothing(previous.posterior) && return "previous_rejected"
    previous.is_fire == scene.is_fire || return "fire_change"
    return "previous_accepted"
end

# H₂O warm starts carry an absolute log column between reference profiles.
whole_water_log_scale(state) = state.kind isa GasLogScale && state.species == "H2O" &&
                               state.pressure_hpa == (0.0, Inf)

function shared_water_anchor(group,id,shift_id)
    anchor = nothing
    for window in group
        owns_states(window,id,shift_id) || continue
        value = window.h2o_anchor_kg_m2
        isfinite(value) && value > 0 && (isnothing(anchor) || value == anchor) ||
            throw(ArgumentError("walking H2O state $id needs one positive slant-column anchor across its windows"))
        anchor = value
    end
    return anchor
end

# A warm-started independent state records the sounding it started from; the
# walking state's own trace already names it.
warm_start_provenance(::Independent,previous_frame,previous_sounding_id) = (;previous_frame,previous_sounding_id)
warm_start_provenance(::PreviousAccepted,previous_frame,previous_sounding_id) = (;)

# The previous fit can have a different precision from the current scene.
# Specialize the warm start on its stored posterior before using its values.
# Warm starts are in the fitted coordinates (see `fitted_origin`), like `lo`,
# `hi` and `initial`.
function apply_walk_prior!(initial,lo,hi,prior_trace,states,group,shift,
                           posterior::WalkPosterior,process_sigma,previous_frame,previous_sounding_id)
    T = eltype(initial)
    for (k, state) in pairs(states)
        haskey(posterior.warm, state.id) || continue
        warm = Float64(posterior.warm[state.id])
        if whole_water_log_scale(state)
            anchor = shared_water_anchor(group,state.id,shift.id)
            isnothing(anchor) && continue
            warm -= log(anchor)
        end
        initial[k, 1] = clamp(T(warm), lo[k, 1], hi[k, 1])
        prior_trace[k] = merge(prior_trace[k],warm_start_provenance(state.sequence,previous_frame,previous_sounding_id),
                               (;warm_started=true,initial_source="previous_posterior"))
    end
    return eltype(initial)(hypot(posterior.sigma,process_sigma))
end

"""
Where a fitted nonlinear state ends relative to its interval, as written in a
product's `nonlinear_at_bound` (UInt8): `BoundInterior` (0), `BoundLower` (1),
`BoundUpper` (2), or `BoundUndefined` (3) for a non-finite state (failed fit).
Within `WALK_BOUND_MARGIN_FRACTION` of a finite interval's end a state is at
that bound; on a half-infinite interval only the finite end itself counts.
"""
@enum StateBound::UInt8 BoundInterior=0 BoundLower=1 BoundUpper=2 BoundUndefined=3

"""Meaning of each `nonlinear_at_bound` value, as recorded in the product."""
const STATE_BOUND_MEANINGS = "0 interior, 1 lower bound, 2 upper bound, 3 undefined (non-finite state)"

function state_bound(x, lower, upper)
    isfinite(x) || return BoundUndefined
    margin = isfinite(lower) && isfinite(upper) ?
        WALK_BOUND_MARGIN_FRACTION * upper - WALK_BOUND_MARGIN_FRACTION * lower : zero(x)
    x <= lower + margin && return BoundLower
    x >= upper - margin && return BoundUpper
    return BoundInterior
end
inside_walk_bounds(shift, lower, upper) = state_bound(shift, lower, upper) == BoundInterior
# Each nonlinear state's `StateBound` against the solver's interval of sounding
# `k`, in the fitted coordinate as for the walking prior.
# Typed, so a group without nonlinear states still writes an empty UInt8 vector.
nonlinear_at_bound(args,k,product_state) =
    UInt8[UInt8(state_bound(product_state[length(args.linear)+i] - fitted_origin(s.kind),args.lo[i,k],args.hi[i,k]))
     for (i,s) in pairs(args.states)]

function save_walk!(history,scene,group,args,fit)
    for i in args.walks
        shift = args.states[i]
        sequence = shift.sequence::PreviousAccepted
        shift_id = shift.id::String
        key = (shift_id, scene.footprint)
        k = length(args.linear) + i
        # Warm starts and bounds are in the fitted coordinates. They are taken
        # from the Float64 product state, so a stretch near one keeps the
        # precision of its fitted offset.
        fitted(j) = fit.product_state[length(args.linear)+j] - fitted_origin(args.states[j].kind)
        accepted = fit.accepted && fit.chi2 <= sequence.accept_chi2 &&
                   inside_walk_bounds(fitted(i), args.lo[i,1], args.hi[i,1])
        T = eltype(fit.state)
        if !accepted
            history[key] = WalkRecord{T}(scene.frame,scene.sounding_id,scene.is_fire,nothing)
            continue
        end
        warm = Dict{String,T}()
        sigma = sqrt(max(0,fit.covariance[k,k]))
        for (j,state) in pairs(args.states)
            id = state.id::String
            x = fitted(j)
            if whole_water_log_scale(state)
                anchor = shared_water_anchor(group,id,shift_id)
                isnothing(anchor) && continue
                x += log(anchor)
            else
                any(w -> owns_states(w,id,shift_id),group) || continue
            end
            warm[id] = T(x)
        end
        history[key] = WalkRecord(scene.frame,scene.sounding_id,scene.is_fire,WalkPosterior(warm,sigma))
    end
end
