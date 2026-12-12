# Solver inputs of a fit group (`group_inputs`): measurements, noise, priors, bounds,
# steps, first guesses and the coupled prior root.

# Both scalar and batched normal equations must represent finite prior precision.
valid_width(sigma) = sigma > 0 && (isinf(sigma) || (isfinite(sigma^2) && isfinite(inv(sigma^2))))

# Preserve finite limits and positive widths when packing the solver arrays.
# Prior, bounds and step in the fitted coordinate (see `fitted_origin`).
function solver_inputs(::Type{T}, id, lower_bound, step_size, prior, origin=zero(Float64)) where T
    raw = (prior.mean-origin, prior.sigma, lower_bound-origin, prior.upper-origin, step_size)
    values = T.(raw)
    center, sigma, lower, upper, step = values
    (all(isfinite.(raw) .== isfinite.(values)) && valid_width(sigma) && step > 0 &&
     lower < upper && lower <= center <= upper) ||
        throw(ArgumentError("state $id prior, bounds or step cannot be represented in $T"))
    return values
end

solver_inputs(T,state,prior) = solver_inputs(T,state.id,state.lower,state.step,prior,fitted_origin(state.kind))

"""
    reported_state([R,] states, p, x) -> x

Fitted values `x` (`p` linear coefficients, then `states`) in the reported
coordinates of recipes and products, adding each state's `fitted_origin` in
precision `R` (by default that of `x`).
"""
reported_state(states,p,x::AbstractVector{T}) where T = reported_state(T,states,p,x)
reported_state(::Type{R},states,p,x) where R =
    [i <= p ? R(x[i]) : R(x[i])+R(fitted_origin(states[i-p].kind)) for i in eachindex(x)]
"""Nonlinear state values in the fitted coordinates; the inverse of `reported_state`."""
fitted_state(states,x::AbstractVector{T}) where T = [x[j]-T(fitted_origin(s.kind)) for (j,s) in pairs(states)]

"""
    initial_sequence_status(sequence, use_walk)

The prior-trace status of a state before any previous fit is applied:
`independent`, or for a `PreviousAccepted` state `no_previous` when the run
walks along the sequence and `disabled` when it does not.
"""
initial_sequence_status(::Independent,use_walk) = "independent"
initial_sequence_status(::PreviousAccepted,use_walk) = use_walk ? "no_previous" : "disabled"

# `first_guess` carries initial values between batches (`FirstGuessMemory`);
# without it every state starts at its recipe value.
function group_inputs(group,scene,history; acceptance::FitAcceptance, use_walk=true,
                      first_guess::Union{Nothing,FirstGuessMemory}=nothing)
    linear,states = layout(group)
    T = eltype(first(group).y)
    b = size(first(group).y,2)
    all(w->size(w.y,2)==b,group) || throw(DimensionMismatch("joint windows require equal sounding counts"))
    μ = Matrix{T}(undef,length(states),b)
    σ,lo,hi = similar(μ),similar(μ),similar(μ)
    initial = similar(μ)
    steps = T[]
    prior_trace = Vector{PriorTrace}(undef,length(states))
    used_previous = false
    for (k,s) in pairs(states)
        owners = prior_owners(group,s.id)
        prior = last(first(owners))
        numeric_prior = (prior.mean,prior.sigma,prior.upper)
        all(Iterators.drop(owners,1)) do owner
            p = last(owner)
            (p.mean,p.sigma,p.upper) == numeric_prior
        end || throw(ArgumentError("inconsistent shared prior $(s.id)"))
        isfinite(prior.mean) && prior.sigma>0 && s.lower<=prior.mean<=prior.upper ||
            throw(ArgumentError("invalid scene prior for $(s.id)"))
        if s.kind isa PotassiumWidth
            s.lower < prior.upper <= s.upper ||
                throw(ArgumentError("scene upper bound for $(s.id) must be within its potassium-width bounds"))
        end
        center, sigma, lower, upper, step = solver_inputs(T,s,prior)
        origin = fitted_origin(s.kind)
        μ[k,:] .= center
        σ[k,:] .= sigma
        lo[k,:] .= lower
        hi[k,:] .= upper
        guess = first_guess_value(s.first_guess,first_guess,s,scene)
        initial[k,:] .= isnothing(guess) ? center : clamp(T(guess),lower,upper)
        push!(steps,step)
        prior_trace[k] = (;id=s.id,base_mean=Float64(prior.mean),base_sigma=Float64(prior.sigma),
                           mean_source=shared_prior_source(p->p.mean_source,owners),
                           sigma_source=shared_prior_source(p->p.sigma_source,owners),
                           # Working-precision bounds in the reported coordinate.
                           lower=Float64(lower)+origin,upper=Float64(upper)+origin,
                           sequence_status=initial_sequence_status(s.sequence,use_walk),
                           previous_frame=0,previous_sounding_id=Int64(0),warm_started=false,
                           initial_source=isnothing(guess) ? "base" : first_guess_name(s.first_guess))
    end
    walks = Int[i for i in eachindex(states) if use_walk && states[i].sequence isa PreviousAccepted]
    for walk in walks
        scene.frame > 0 && scene.footprint > 0 && b == 1 ||
            throw(ArgumentError("previous_accepted requires individually identified frames and footprints"))
        shift = states[walk]
        sequence = shift.sequence::PreviousAccepted
        previous = get(history, (shift.id, scene.footprint), nothing)
        status = previous_status(previous,scene)
        previous_frame = isnothing(previous) ? 0 : previous.frame
        previous_sounding_id = isnothing(previous) ? Int64(0) : previous.sounding_id
        prior_trace[walk] = merge(prior_trace[walk],(;sequence_status=status,previous_frame,previous_sounding_id))
        status == "previous_accepted" || continue
        used_previous = true
        posterior = previous.posterior::WalkPosterior
        width = apply_walk_prior!(initial,lo,hi,prior_trace,states,group,shift,
                                  posterior,sequence.process_sigma,previous_frame,previous_sounding_id)::T
        μ[walk, 1] = initial[walk, 1]
        isfinite(width) && valid_width(width) || throw(ArgumentError("walking uncertainty for $(shift.id) is invalid in $T"))
        σ[walk, 1] = width
    end
    measurements = map(w -> fit_measurements(w.window.fit_space,w.y,w.noise),group)
    (;linear,states,μ,σ,lo,hi,initial,steps,walks,used_previous,prior_trace,acceptance,
      prior_root=couples_group_states(group) ? profile_prior_root(states,σ) : nothing,
      y=reduce(vcat,map(m->m.y,measurements)),noise=reduce(vcat,map(m->m.noise,measurements)))
end
