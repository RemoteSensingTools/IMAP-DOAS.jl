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

owns_state(window,id) = id in window.w.states
owns_states(window,id,shift_id) = owns_state(window,id) && owns_state(window,shift_id)

function prior_owners(group,id)
    owners = Pair{String,ResolvedPrior}[]
    for window in group
        owns_state(window,id) && push!(owners,window.w.id => window.priors[id])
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

# H₂O warm starts carry an absolute log column between reference profiles.
whole_water_log_scale(state) = state.kind isa GasLogScale && state.species == "H2O" &&
                               state.pressure_hpa == (0.0, Inf)

function shared_water_anchor(group,id,shift_id)
    anchor = nothing
    for window in group
        owns_states(window,id,shift_id) || continue
        value = window.water_anchor
        isfinite(value) && value > 0 && (isnothing(anchor) || value == anchor) ||
            throw(ArgumentError("walking H2O state $id needs one positive slant-column anchor across its windows"))
        anchor = value
    end
    return anchor
end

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
        provenance = state.sequence isa Independent ? (;previous_frame,previous_sounding_id) : (;)
        prior_trace[k] = merge(prior_trace[k],provenance,(;warm_started=true,initial_source="previous_posterior"))
    end
    return eltype(initial)(hypot(posterior.sigma,process_sigma))
end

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
                           sequence_status=s.sequence isa Independent ? "independent" : use_walk ? "no_previous" : "disabled",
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
    measurements = map(w -> fit_measurements(w.w.fit_space,w.y,w.noise),group)
    (;linear,states,μ,σ,lo,hi,initial,steps,walks,used_previous,prior_trace,acceptance,
      prior_root=couples_group_states(group) ? profile_prior_root(states,σ) : nothing,
      y=reduce(vcat,map(m->m.y,measurements)),noise=reduce(vcat,map(m->m.noise,measurements)))
end

profile_weights(state,window) = profile_state_weight.(Ref(state),window.pressure)
profile_weights(state::State{ArchivedOCOSubcolumn},window) = window.archived_layers[state.id]

function apply_profile_coordinate!(layer_factors,kind::Union{GasScale,GasLogScale},weights,x)
    factor = scale(kind,x)
    for j in eachindex(layer_factors,weights)
        weights[j] && (layer_factors[j] = factor)
    end
    return kind isa GasScale ? one(x) : factor
end
function apply_profile_coordinate!(layer_factors,kind::Union{ProfileMode,ArchivedOCOSubcolumn},weights,x)
    layer_factors .+= weights .* x
    return one(x)
end

const GasColumnProduct{T,V} = @NamedTuple{dry_mole_fraction::Float64,
    vertical_column::Float64,sigma::T,reference_vertical_column::Float64,dry_air_column::Float64,
    vertical_column_gradient::Vector{V},vertical_column_sigma::V,averaging_kernel::Vector{T}}

# The gradient is in the full retrieval coordinates, including zero entries for continuum.
function gas_column_product(window, species, profile, states, nlinear, x, covariance, A)
    dry_air = sum(window.dry)
    contribution = window.dry .* profile ./ dry_air
    archived = any(s -> s.species==species && s.kind isa ArchivedOCOSubcolumn,window.states)
    reference_mole_fraction = archived ? 0.0 : sum(contribution)
    layer_factors = fill(archived ? 0.0 : 1.0,length(profile))
    gradient = zeros(eltype(x), length(x))
    for (i, state) in pairs(states)
        state.id in window.w.states && state.species == species || continue
        j = nlinear + i
        weights = profile_weights(state,window)
        weight = dot(contribution,weights)
        archived && (reference_mole_fraction += weight)
        derivative = apply_profile_coordinate!(layer_factors,state.kind,weights,x[j])
        gradient[j] = weight * derivative
    end
    mole_fraction = dot(contribution,layer_factors)
    sigma = sqrt(max(0, dot(gradient, covariance, gradient)))
    return (; dry_mole_fraction=mole_fraction, vertical_column=mole_fraction * dry_air, sigma,
              reference_vertical_column=reference_mole_fraction * dry_air, dry_air_column=dry_air,
              vertical_column_gradient=gradient .* dry_air, vertical_column_sigma=sigma * dry_air,
              averaging_kernel=A' * gradient)
end

"""
    profile_diagnostics(fit, prepared_window, gas)

Reconstruct dry-air layer VMR from a fit and its prepared window. Return the
layer pressures, reference and posterior VMR, propagated VMR covariance, and
the derivative `jacobian` with columns indexed by `coordinate_names`. The
`coordinate_response` maps perturbations in `response_coordinate_names`
to retrieved layer VMR via the fit's averaging kernel in its fitted
coordinates. It describes sensitivity in the fitted subspace.

For `ArchivedOCOSubcolumns`, `subcolumns` reports the per-state reference and
retrieved vertical amounts in molecules cm⁻² and their amount covariance.
`archive_dry_air_subvcd_cm2` follows the archive field convention and contains
water amounts for H₂O and dry air amounts for other gases.
"""
function profile_diagnostics(fit, window, species::Union{AbstractString,Symbol,Gas,Isotopologue})
    gas = gas_id(species)
    reference = get(window.vmr,gas,nothing)
    isnothing(reference) &&
        throw(ArgumentError("window $(window.w.id) has no prepared VMR profile for $gas"))
    states = filter(s->s.kind isa GasProfileState && s.species==gas,window.states)
    coordinate_names = String[s.id for s in states]
    fit_indices = map(coordinate_names) do id
        index = findfirst(==(id),fit.names)
        isnothing(index) && throw(ArgumentError("fit has no profile coordinate $id for $(window.w.id)"))
        index
    end
    archived = any(s -> s.kind isa ArchivedOCOSubcolumn,states)
    layer_factors = fill(archived ? 0.0 : 1.0,length(reference))
    jacobian = zeros(eltype(reference),length(reference),length(states))
    for (j,state) in pairs(states)
        weights = profile_weights(state,window)
        derivative = apply_profile_coordinate!(layer_factors,state.kind,weights,fit.state[fit_indices[j]])
        jacobian[:,j] .= reference .* weights .* derivative
    end
    posterior = reference .* layer_factors
    covariance = jacobian * view(fit.covariance,fit_indices,fit_indices) * jacobian'
    coordinate_response = jacobian * view(fit.averaging_kernel,fit_indices,:)
    diagnostic = (; pressure_hpa=copy(window.pressure), reference_vmr=copy(reference), posterior_vmr=posterior,
                   covariance, coordinate_names, jacobian, response_coordinate_names=copy(fit.names), coordinate_response)
    archived || return diagnostic
    reference_column_cm2 = jacobian' * window.dry
    to_amount = Diagonal(reference_column_cm2)
    archive_dry_air_subvcd_cm2 = gas == "H2O" ? reference_column_cm2 :
        [sum(window.dry[profile_weights(state,window)]) for state in states]
    subcolumns = (; reference_column_cm2, archive_dry_air_subvcd_cm2,
                   retrieved_column_cm2=to_amount * fit.state[fit_indices],
                   covariance=to_amount * view(fit.covariance,fit_indices,fit_indices) * to_amount)
    return (; diagnostic..., subcolumns)
end

valid_channel(y, sigma) = isfinite(y) && isfinite(sigma) && sigma > 0

function intrinsic_fwhm(gaussian,lorentz)
    isfinite(lorentz) && lorentz >= 0 || return NaN
    half_peak = potassium_profile(0.0,gaussian,lorentz) / 2
    lo,hi = 0.0,2*(gaussian+lorentz)
    for _ in 1:54
        mid = (lo+hi)/2
        if potassium_profile(mid,gaussian,lorentz) > half_peak
            lo = mid
        else
            hi = mid
        end
    end
    return lo+hi
end

const PotassiumProduct{T} = @NamedTuple{
    area::T, sigma::T, area_mw_m2_sr::Float64, sigma_mw_m2_sr::Float64,
    intrinsic_fwhm_nm::Float64, intrinsic_fwhm_sigma_nm::Float64,
    area_fwhm_covariance::Float64, area_fwhm_covariance_mw_m2_sr_nm::Float64,
    lorentz_hwhm_nm::Float64, width_fitted::Bool, width_at_bound::Bool,
    width_interval_in_bounds::Bool, width_usable::Bool, width_measurement_response::Union{T,Float64}}

# The state coefficient integrates the line in nm. OCO's radiance scale is photons
# per µm; conversion to photons per nm cancels W → mW in the energy product.
function potassium_product(w, i, names, state, covariance, averaging_kernel, accepted)
    area = state[i]
    sigma = sqrt(max(zero(area),covariance[i,i]))
    line = w.w.potassium
    factor = w.radiance_scale * (6.62607015e-34 * 299792458) / (line.center_nm*1e-9)
    width_id = findfirst(s -> s.kind isa PotassiumWidth,w.states)
    fitted = !isnothing(width_id)
    gaussian = Float64(line.gaussian_hwhm_nm)
    lorentz = Float64(line.lorentz_hwhm_nm)
    width_at_bound = false
    width_interval_in_bounds = false
    width_usable = false
    width_response = NaN
    fwhm_sigma = area_fwhm_covariance = NaN
    if fitted
        s = w.states[width_id]
        j = only(findall(==(s.id),names))
        z = state[j]
        lorentz = pm_to_nm(Float64(z))
        if isfinite(lorentz) && lorentz >= 0
            # Differentiate the half-height root in rest-frame nm per state pm.
            step = cbrt(eps(Float64))*max(gaussian,lorentz)
            low = max(0.0,lorentz-step)
            high = lorentz+step
            derivative = pm_to_nm(intrinsic_fwhm(gaussian,high)-intrinsic_fwhm(gaussian,low))/(high-low)
            lorentz_sigma_pm = sqrt(max(zero(area),covariance[j,j]))
            fwhm_sigma = abs(derivative)*lorentz_sigma_pm
            area_fwhm_covariance = derivative*covariance[i,j]
            width_response = averaging_kernel[j,j]
            tol = max(s.step*1e-3,16eps(eltype(state))*max(abs(z),1))
            width_at_bound = z <= s.lower+tol || z >= w.priors[s.id].upper-tol
            width_interval_in_bounds = s.lower < z-lorentz_sigma_pm && z+lorentz_sigma_pm < w.priors[s.id].upper
            width_usable = accepted && !width_at_bound && width_interval_in_bounds && isfinite(fwhm_sigma) &&
                           fwhm_sigma > 0 && width_response > sqrt(eps(eltype(state)))
        end
    end
    return PotassiumProduct{eltype(state)}((; area, sigma, area_mw_m2_sr=area*factor, sigma_mw_m2_sr=sigma*factor,
        intrinsic_fwhm_nm=intrinsic_fwhm(gaussian,lorentz),intrinsic_fwhm_sigma_nm=fwhm_sigma,
        area_fwhm_covariance,area_fwhm_covariance_mw_m2_sr_nm=area_fwhm_covariance*factor,
        lorentz_hwhm_nm=lorentz,width_fitted=fitted,width_at_bound,width_interval_in_bounds,width_usable,
        width_measurement_response=width_response))
end

"""
    solver_outcome(status, iterations[, criterion, decrement])

Outcome of one fit: its `OE.BatchFitStatus`, iteration count,
`OE.BatchStopCriterion` and Newton decrement `d²` (NaN where the solver
reports none). The dense solver converges on its step tolerance.
"""
solver_outcome(status::OE.BatchFitStatus, iterations, criterion::OE.BatchStopCriterion, decrement) =
    (; status, iterations, criterion, decrement)
solver_outcome(status::OE.BatchFitStatus, iterations) =
    solver_outcome(status, iterations, dense_criterion(status), NaN)
dense_criterion(status::OE.BatchFitStatus) = get(DENSE_CRITERIA,status,OE.StopNone)
"""Criterion of each dense-solver status; other statuses carry `OE.StopNone`."""
const DENSE_CRITERIA = Dict(OE.BatchConverged=>OE.StopStepTolerance)

function result(group, args, k, x, covariance, A, modeled, outcome)
    status, iterations = outcome.status, outcome.iterations
    # Products report every state in its recipe coordinate. The written state
    # adds the fitted origins in Float64 on the host: a solar stretch near one
    # would otherwise be rounded to the working precision's spacing at one.
    product_state = reported_state(Float64,args.states,length(args.linear),x)
    x = reported_state(args.states,length(args.linear),x)
    y, noise = args.y[:, k], args.noise[:, k]
    mask = valid_channel.(y, noise)
    residual = ifelse.(mask, y .- modeled, eltype(y)(NaN))
    dof = tr(A)
    measurement_dof = count(mask) - dof
    chi2 = measurement_dof > 0 ? sum(abs2, residual[mask] ./ noise[mask]) / measurement_dof : oftype(dof, NaN)

    p = length(args.linear)
    names = vcat(args.linear, [s.id for s in args.states])
    units = vcat([endswith(id,".potassium_area") ? "radiance_nm" : "radiance_coefficient" for id in args.linear],
                 [s.unit for s in args.states])
    # The full state: the solver's linear block, then the nonlinear states, in
    # reported coordinates with priors, kinds and owning windows.
    terms = linear_terms(group)
    nonlinear_prior_mean = reported_state(Float64,args.states,0,args.μ[:, k])
    # Maps over the window tuple keep these homogeneous and inferable.
    window_ids = map(w -> w.w.id,group)
    window_linear_sigma = map(w -> reported_linear_prior_sigma(w.w.fit_space),group)
    reported_linear_sigma = Float64[window_linear_sigma[findfirst(==(t.window),window_ids)] for t in terms]
    owners(id) = join([w for (w,owns) in zip(window_ids,map(w -> any(t -> t.id == id,w.states),group)) if owns],",")
    full_state = (;
        kinds=vcat([t.kind for t in terms],[state_kind_label(s.kind) for s in args.states]),
        state_window=vcat([t.window for t in terms],[owners(s.id) for s in args.states]),
        prior_mean=vcat(zeros(p),nonlinear_prior_mean),
        prior_sigma=vcat(reported_linear_sigma,Float64.(args.σ[:, k])),
        posterior_sigma=sqrt.(max.(0.0,Float64.(diag(covariance)))),
        continuum=map(group) do w
            model = continuum_model((;names,product_state,covariance),w)
            (; no_sif=reference_level(model,ContinuumOnly()), with_sif=reference_level(model,WithFluorescence()))
        end)
    T = eltype(x)
    columns = Dict{String,GasColumnProduct{T,promote_type(T,Float64)}}()
    for w in group, (gas,profile) in w.vmr
        if !iszero(w.native_band) && !any(s -> s.species == gas && s.kind isa GasProfileState,w.states)
            continue
        end
        columns[w.w.id * "." * gas] = gas_column_product(w,gas,profile,args.states,p,x,covariance,A)
    end
    # √d²: the remaining nonlinear Gauss–Newton step in posterior standard deviations.
    newton_decrement = sqrt(T(outcome.decrement))
    accepted = accepted_fit(args.acceptance,status,newton_decrement,chi2)
    sif_products = map(w -> sif_product(w.w.fit_space,w,names,x,covariance,status,accepted),group)
    potassium_products = Dict{String,PotassiumProduct{T}}(
        w.w.id => potassium_product(w,only(findall(==(w.w.id*".potassium_area"),names)),names,x,covariance,A,accepted)
        for w in group if !isnothing(w.w.potassium))
    counter = @NamedTuple{iterations::Union{Int32,Int}}((iterations,))
    fit = (; names, units, sif_products, potassium_products, state=x, product_state, covariance, averaging_kernel=A, modeled, residual, mask,
              chi2, dof, status=batch_status(status), solver_status=status, accepted, stop_criterion=batch_criterion(outcome.criterion),
              newton_decrement, counter..., columns, used_previous=args.used_previous,
              detector_nm=reduce(vcat,map(w -> w.ref .+ w.d,group)),
              window_channel_count=[length(w.d) for w in group],
              full_state..., nonlinear_prior_mean, nonlinear_prior_sigma=args.σ[:, k],
              nonlinear_initial=reported_state(Float64,args.states,0,args.initial[:, k]),prior_trace=args.prior_trace,
              nonlinear_at_bound=nonlinear_at_bound(args,k,product_state))
    any(w -> w.w.fit_space isa LogRadianceSpace,group) || return fit
    return physical_fit(fit,group,k,noise)
end

"""Request only the fitted state, emission-area variance and status for a fixed-width line screen."""
struct LineScreenOutput
    area_index::Int
end

function cpu_fit(group,args,alg,k,output=nothing;jacobian::NonlinearJacobian)
    T = eltype(args.y)
    p,q = length(args.linear),length(args.states)
    y,noise = args.y[:,k],args.noise[:,k]
    mask = valid_channel.(y, noise)
    ids = String[s.id for s in args.states]
    designs = window_designs(group,ids,CPU(),k:k)
    make_design! = group_design(designs,group,CPU())
    D = zeros(T,length(y),p,1)
    function design!(target,x)
        make_design!(D,reshape(x,:,1))
        target .= view(D,:,:,1)[mask,:]
    end
    μ,σ = args.μ[:,k],args.σ[:,k]
    lo,hi = args.lo[:,k],args.hi[:,k]
    function jacobian!(target,x,c)
        for i in eachindex(x)
            plus,minus = copy(x),copy(x)
            plus[i] = min(hi[i],x[i]+args.steps[i])
            minus[i] = max(lo[i],x[i]-args.steps[i])
            make_design!(D,reshape(plus,:,1))
            right = view(D,:,:,1)[mask,:]*c
            make_design!(D,reshape(minus,:,1))
            left = view(D,:,:,1)[mask,:]*c
            target[:,i] .= (right.-left)./(plus[i]-minus[i])
        end
    end
    nonlinear = dense_jacobian(group_nonlinear_jacobian(jacobian,designs,group,ids,CPU();affine_offset=false),
                               jacobian!,D,zeros(T,length(y),q,1),mask)
    function failed(status)
        x = fill(T(NaN),p+q)
        output isa LineScreenOutput && return line_screen_output(args,x,T(NaN),status,T(NaN))
        result(group,args,k,x,fill(T(NaN),p+q,p+q),fill(T(NaN),p+q,p+q),fill(T(NaN),length(y)),solver_outcome(status,0))
    end
    any(mask) || return failed(OE.BatchNoMeasurements)
    design = zeros(T,count(mask),p)
    design!(design,args.initial[:,k])
    rank(design./noise[mask])==p || return failed(OE.BatchRankDeficient)
    Sa = Diagonal(fill(T(Inf),p))
    Se = Diagonal(noise[mask].^2)
    try
        if q==0
            sol = OE.solve(OE.BayesianLinearProblem(design,y[mask],zeros(T,p),Sa,Se),OE.RodgersQR())
        else
            prob = OE.SeparableNonlinearProblem(design!,y[mask],zeros(T,p),Sa,μ,Diagonal(σ.^2),Se;
                    nonlinear_jacobian=nonlinear,initial=args.initial[:,k],lower=lo,upper=hi)
            sol = OE.solve(prob,alg)
        end
        x = sol.x̂
        all(isfinite,x) && all(isfinite,sol.Ŝ) || return failed(OE.BatchRankDeficient)
        status = sol.converged ? OE.BatchConverged : OE.BatchIterationLimit
        criterion = q == 0 ? OE.StopExactLinear : dense_criterion(status)
        if output isa LineScreenOutput
            area = output.area_index
            return line_screen_output(args,x,sol.Ŝ[area,area],status,T(NaN))
        end
        make_design!(D,reshape(x[p+1:end],:,1))
        fit = D[:,:,1]*x[1:p]
        result(group,args,k,x,Matrix(sol.Ŝ),sol.A,fit,solver_outcome(status,sol.iterations,criterion,NaN))
    catch err
        err isa Union{SingularException,PosDefException,LAPACKException} || rethrow()
        failed(OE.BatchRankDeficient)
    end
end
# The dense solver's `nonlinear_jacobian(target, x, c)`: the differenced
# `jacobian!`, or the analytic group Jacobian on the measured channels.
dense_jacobian(::DifferencedJacobian,jacobian!,D,G,mask) = jacobian!
dense_jacobian(analytic!,jacobian!,D,G,mask) = masked_jacobian(analytic!,D,G,mask)
function masked_jacobian(analytic!,D,G,mask)
    θ, c = similar(G,size(G,2),1), similar(G,size(D,2),1)
    rows = findall(mask)
    function jacobian!(target,x,coefficients)
        θ .= x
        c .= coefficients
        analytic!(D,G,θ,c)
        target .= view(G,rows,:,1)
    end
end

"""
Whether `fit_group` uses the batched MAP solver for this group. CUDA always
does. On CPU an affine likelihood, a coupled profile prior or safeguarded
bounds need it; other CPU fits use the dense per-sounding solver.
"""
uses_batch_solver(group,args,alg,::NVIDIA) = true
function uses_batch_solver(group,args,alg,::CPU)
    any(requires_affine,group) && return true
    couples_group_states(group) && return true
    isnothing(args.prior_root) || return true
    return safeguards_bounds(alg) && (any(isfinite,args.lo) || any(isfinite,args.hi))
end
"""Whether a solver keeps the safeguarded search at bounds, which only the batched solver implements."""
safeguards_bounds(alg) = false
safeguards_bounds(::OE.SafeguardedGaussNewton) = true
"""Whether a state prior couples it to other states (a profile covariance)."""
couples_states(prior) = false
couples_states(::ProfileMarginal) = true
couples_group_states(group) = any(w -> any(s -> couples_states(s.prior),w.states),group)

# `jacobian` is the recipe's resolved `nonlinear_jacobian`.
function fit_group(group,args,alg,backend::CPU,output=nothing;jacobian::NonlinearJacobian)
    affine = any(requires_affine,group)
    uses_batch_solver(group,args,alg,backend) && return batch_fit(group,args,alg,backend,affine,output;jacobian)
    return [cpu_fit(group,args,alg,k,output;jacobian) for k in axes(args.y,2)]
end

fit_group(group,args,alg,backend::NVIDIA,output=nothing;jacobian::NonlinearJacobian) =
    batch_fit(group,args,alg,backend,any(requires_affine,group),output;jacobian)

function batch_fit(group,args,alg,backend,affine_offset,output=nothing;jacobian::NonlinearJacobian)
    ids = String[s.id for s in args.states]
    designs = window_designs(group,ids,backend,1:size(args.y,2))
    design! = group_design(designs,group,backend;affine_offset)
    nonlinear = group_nonlinear_jacobian(jacobian,designs,group,ids,backend;affine_offset)
    sol = batch_solve(design!,group,args,alg,backend,affine_offset;jacobian=nonlinear)
    return batch_results(output,group,args,sol)
end

# `args` holds one column per sounding. `group` fixes the linear layout.
# `jacobian` is a `group_jacobian`, or `DifferencedJacobian()` to difference
# `design!` with the state steps.
function batch_solve(design!,group,args,alg,backend,affine_offset;jacobian)
    put(a) = to_backend(backend,a)
    T = eltype(args.y)
    b = size(args.y,2)
    p = length(args.linear)
    linear_sigma = reduce(vcat,(fill(linear_prior_sigma(w.w.fit_space,T),nlinear(w.w)+length(w.w.detector_offsets),b) for w in group))
    # Older batched solvers accept neither optional keyword. Supply each
    # only when the retrieval uses the corresponding extension.
    offset_options = affine_offset ? (;affine_offset=true) : (;)
    prior_options = isnothing(args.prior_root) ? (;) : (;nonlinear_prior_root=put(args.prior_root))
    options = (;offset_options...,prior_options...,line_search=OE.batch_line_search(alg),stopping=BATCH_STOPPING,
               initial=put(args.initial),lower=put(args.lo),upper=put(args.hi),max_iter=alg.max_iter,tol=alg.tol)
    return OE.solve_batch(design!,put(args.y),put(args.noise),put(zeros(T,p,b)),put(linear_sigma),put(args.μ),put(args.σ);
                          options...,jacobian_options(jacobian,args,b,put)...)
end
"""Prior standard deviation of the log-continuum coefficients: the archive uses variance 10³⁰."""
const LOG_CONTINUUM_LINEAR_SIGMA = 1e15
# Linear coefficients are free in radiance space and weakly constrained in log space.
linear_prior_sigma(::LogRadianceSpace,::Type{T}) where T = T(LOG_CONTINUUM_LINEAR_SIGMA)
linear_prior_sigma(space,::Type{T}) where T = T(Inf)
# The nonlinear Jacobian of `solve_batch`: state steps to difference, or the analytic callback.
jacobian_options(::DifferencedJacobian,args,b,put) = (;steps=put(repeat(args.steps,1,b)))
jacobian_options(analytic!,args,b,put) = (;nonlinear_jacobian=analytic!)

"""
Acceptance and convergence rule of every batched solve. Trials within the
cost's floating-point resolution are accepted also at active bounds, so
Float32 device fits converge where the cost cannot fall further. When no trial
lowers the cost beyond its evaluation noise, a stationary state whose full
Gauss–Newton proposal is below the tolerance converges unchanged. Products
record the criterion that ended each fit (`stop_criterion`).
"""
const BATCH_STOPPING = OE.ResolutionStopping()

# Return only the arrays used in scientific products to host memory.
host_array(x::Array) = x
host_array(x) = Array(x)
# Product labels of the solver's typed statuses and criteria.
const batch_status_names = Dict(OE.BatchActive=>:active, OE.BatchConverged=>:converged,
    OE.BatchIterationLimit=>:iteration_limit, OE.BatchRankDeficient=>:rank_deficient,
    OE.BatchNoMeasurements=>:no_measurements, OE.BatchInvalidModel=>:invalid_model,
    OE.BatchNoDescent=>:no_descent)

const batch_criterion_names = Dict(OE.StopNone=>:none, OE.StopStepTolerance=>:step_tolerance,
    OE.StopCostResolution=>:cost_resolution, OE.StopShortenedTrial=>:shortened_trial, OE.StopExactLinear=>:exact_linear,
    OE.StopStationaryWithoutDescent=>:stationary_without_descent)
batch_criterion(criterion) = batch_criterion_names[criterion]

batch_status(status::OE.BatchFitStatus) = batch_status_names[status]

function batch_results(::Nothing,group,args,sol)
    T = eltype(args.y)
    state = host_array(sol.state)::Matrix{T}
    covariance = host_array(sol.covariance)::Array{T,3}
    kernel = host_array(sol.averaging_kernel)::Array{T,3}
    fitted = host_array(sol.fitted)::Matrix{T}
    outcomes = host_array(sol.status)::Vector{OE.BatchFitStatus}
    iterations = host_array(sol.iterations)::Vector{Int32}
    criteria = host_array(sol.criterion)::Vector{OE.BatchStopCriterion}
    decrements = host_array(sol.decrement)::Vector{T}
    pack(k) = result(group,args,k,state[:,k],covariance[:,:,k],kernel[:,:,k],fitted[:,k],
                     solver_outcome(outcomes[k],iterations[k],criteria[k],decrements[k]))
    first_fit = pack(1)
    fits = Vector{typeof(first_fit)}(undef,length(outcomes))
    fits[1] = first_fit
    for k in 2:length(fits)
        fits[k] = pack(k)
    end
    return fits
end

function batch_results(output::LineScreenOutput,group,args,sol)
    T = eltype(args.y)
    area = output.area_index
    state = host_array(sol.state)::Matrix{T}
    variance = host_array(sol.covariance[area,area,:])::Vector{T}
    outcomes = host_array(sol.status)::Vector{OE.BatchFitStatus}
    decrements = host_array(sol.decrement)::Vector{T}
    return [line_screen_output(args,state[:,k],variance[k],outcomes[k],sqrt(decrements[k])) for k in eachindex(outcomes)]
end

# A line-screen fit's state, area variance, status and acceptance; `newton_decrement` is √d².
# Screen trials compute no residual, so no reduced χ² enters their acceptance.
line_screen_output(args,state,area_variance,status::OE.BatchFitStatus,newton_decrement) =
    (;state,area_variance,status=batch_status(status),accepted=accepted_fit(args.acceptance,status,newton_decrement,nothing))

"""
Fraction of a finite state interval at each end that counts as at the bound:
a fit there seeds neither a walking prior nor a carried first guess, and its
product flags the state in `nonlinear_at_bound`.
"""
const WALK_BOUND_MARGIN_FRACTION = 0.025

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

map_groups(f,groups) = map(f,groups)
function map_groups(f,groups::PreparedWindowGroups)
    results = map(f,groups.windows)
    return collect(Union{map(typeof,results)...},results)
end
screened_groups(recipe,groups) = !isempty(groups) &&
    any(w -> !isnothing(w.potassium) && haskey(recipe.detection,w.id),recipe.windows)
function screened_groups(recipe,groups::PreparedWindowGroups{E,G,Screened}) where {E,G,Screened}
    if Screened || !isempty(recipe.detection)
        for group in groups.windows, w in group
            hasproperty(w,:potassium_template) == haskey(recipe.detection,w.w.id) ||
                throw(ArgumentError("potassium detection windows changed; prepare the scene again"))
        end
    end
    return Screened
end

# Deferred device layer sums of a scene fitted on its own are evaluated first.
retrieve_scene(recipe,scene,backend,history;first_guess=nothing) =
    retrieve_resolved_scene(recipe,resolve_layer_sums(scene,backend),backend,history;first_guess)
function retrieve_resolved_scene(recipe,scene,backend,history;first_guess=nothing)
    if screened_groups(recipe,scene.groups)
        return retrieve_screened_scene(recipe,scene,backend,history;first_guess)
    end
    return retrieve_groups(recipe,scene,backend,history,nonlinear_jacobian(recipe);first_guess)
end
# Function barrier: the recipe resolves its Jacobian method at run time (an
# analytic request falls back to finite differences for components without a
# derivative), so the group fits specialize on the resolved type here.
function retrieve_groups(recipe,scene,backend,history,jacobian::NonlinearJacobian;first_guess=nothing)
    map_groups(scene.groups) do group
        args = group_inputs(group,scene,history;recipe.acceptance,first_guess)
        fits = fit_group(group,args,recipe.algorithm,backend;jacobian)
        save_walk!(history,scene,group,args,first(fits))
        (;windows=[w.w.id for w in group], frame=scene.frame,footprint=scene.footprint,
          sounding_id=scene.sounding_id,fits)
    end
end

const PreparedSceneAtPrecision{T} = SpectralScene{G} where {E,W,Screened,G<:PreparedWindowGroups{E,W,Screened,T}}

# Reader-produced groups carry their solver precision. A union of scene
# layouts can share that precision, including an empty layout for rejection.
has_batch_precision(scenes,::Type) = false
has_batch_precision(::Vector{S},::Type{T}) where
        {T,S<:Union{SpectralScene{Tuple{}},PreparedSceneAtPrecision{T}}} = !(S <: SpectralScene{Tuple{}})

batch_walk_history(scenes,backend) = walk_history()
function batch_walk_history(scenes,::Union{CPU,NVIDIA})
    has_batch_precision(scenes,Float32) && return walk_history(Float32)
    has_batch_precision(scenes,Float64) && return walk_history(Float64)
    return walk_history()
end

map_scene_results(f::F,scenes) where F = map(f,scenes)

# Native rejects have no window groups and cannot update a walking prior.
# Fit the ready slots in acquisition order and put them back at the original indices.
function map_scene_results(f::F,scenes::Vector{S}) where
        {F,S<:Union{SpectralScene{Tuple{}},SpectralScene{<:PreparedWindowGroups}}}
    if !(SpectralScene{Tuple{}} <: S)
        return map(f,scenes)
    end
    ready = findall(scene -> scene isa SpectralScene{<:PreparedWindowGroups},scenes)
    fitted = map(i -> f(scenes[i]::SpectralScene{<:PreparedWindowGroups}),ready)
    results = Vector{Union{Tuple{},eltype(fitted)}}(undef,length(scenes))
    fill!(results,())
    results[ready] = fitted
    return results
end

"""
    check_prepared_with(recipe, scenes)

Throw unless every prepared window of `scenes` (one scene or a collection)
records the [`prepared_fingerprint`](@ref IMAPDOAS.prepared_fingerprint) of
`recipe`. The scene owns its windows, priors and bounds; the recipe supplies
the solver, acceptance, Jacobian method and potassium screen, so both must
describe the same model.
"""
check_prepared_with(recipe::Recipe,scenes) = check_prepared_with(prepared_fingerprint(recipe),recipe,scenes)
check_prepared_with(fingerprint::UInt,recipe,scenes::AbstractVector) =
    foreach(scene -> check_prepared_with(fingerprint,recipe,scene),scenes)
prepared_window_groups(groups) = groups
prepared_window_groups(groups::PreparedWindowGroups) = groups.windows
function check_prepared_with(fingerprint::UInt,recipe,scene::SpectralScene)
    matches(group) = all(w -> w.recipe_fingerprint == fingerprint,group)
    all(matches,prepared_window_groups(scene.groups)) || prepared_mismatch(recipe,scene)
    return nothing
end
@noinline function prepared_mismatch(recipe,scene)
    layout(ws) = join(("$(w.id)[$(join(w.states,","))]" for w in ws),", ")
    prepared, current = layout(w.w for group in scene.groups for w in group), layout(recipe.windows)
    detail = prepared == current ? "the window layouts agree, so window settings, priors, bounds, detection, transport, " *
                                   "interpolation or source bindings differ" :
                                   "prepared windows $prepared; this recipe has $current"
    throw(ArgumentError("sounding $(scene.sounding_id) was prepared with a different model ($detail). " *
                        "Prepare the scene with this recipe, or use `retrieve(prepare_retrieval(recipe, input))`"))
end

"""
    PreparedRetrieval(recipe, scenes, backend=CPU())

Prepared scenes bound to the recipe that prepared them and the backend they
were prepared for, the primary input of [`retrieve`](@ref). `scenes` is one
[`SpectralScene`](@ref) or a collection in acquisition order; the constructor
checks that they were prepared with `recipe`.
"""
struct PreparedRetrieval{R<:Recipe,S<:Union{SpectralScene,AbstractVector{<:SpectralScene}},B<:Union{CPU,NVIDIA}}
    recipe::R
    scenes::S
    backend::B
    function PreparedRetrieval(recipe::R,scenes::S,backend::B=CPU()) where
            {R<:Recipe,S<:Union{SpectralScene,AbstractVector{<:SpectralScene}},B<:Union{CPU,NVIDIA}}
        check_prepared_with(recipe,scenes)
        return new{R,S,B}(recipe,scenes,backend)
    end
end
"""
    prepare_retrieval(recipe, input; kwargs...)

[`prepare`](@ref) `input` (an in-memory window dictionary, a scene file or a
native OCO input) with `recipe` and bind the scenes to it in a
[`PreparedRetrieval`](@ref), which keeps `backend` for `retrieve`. Other
`kwargs` go to `prepare`.
"""
prepare_retrieval(recipe::Recipe,input;backend=CPU(),kwargs...) =
    PreparedRetrieval(recipe,prepare(recipe,input;backend,kwargs...),backend)

"""
    retrieve(prepared::PreparedRetrieval; algorithm, acceptance, backend)

Fit prepared scenes with the recipe that prepared them, on the backend they
were prepared for unless `backend` is given. `algorithm` and `acceptance`
default to the recipe's and may be replaced at retrieval; the windows, states
and priors stay those of the prepared scenes. A replacement `acceptance` is
used as given: `ConvergedOnly()` has no reduced-χ² ceiling, so wrap it in
[`ReducedChi2Ceiling`](@ref) to keep one. With walking priors the acceptance
policy also decides which fits seed the next prior. One scene
returns its window-group results as `retrieve(recipe, scene)` does; a
collection returns one entry per scene as `retrieve_batch` does.
"""
function retrieve(prepared::PreparedRetrieval;algorithm=prepared.recipe.algorithm,acceptance::FitAcceptance=prepared.recipe.acceptance,
                  backend=prepared.backend)
    recipe = with_fields(prepared.recipe;algorithm=check_algorithm(algorithm),acceptance)
    return retrieve_prepared(recipe,prepared.scenes,backend)
end

"""
Fit independent window groups. Shared state IDs form a joint MAP problem.
The scenes must have been prepared with `recipe` (see
[`check_prepared_with`](@ref IMAPDOAS.check_prepared_with)).
Walking priors carry from scene to scene in the order given, starting from an
empty history: every footprint's first walking fit uses its recipe prior. Use
`retrieve_batch(run, scenes)` to continue a run's `continue_from` checkpoint.
First guesses are not carried ([`PreviousFootprintMedian`](@ref) states start
at their recipe value; `retrieve_batch(run, scenes)` and `run_retrieval`
carry them).
"""
function retrieve_batch(recipe::Recipe,scenes;backend=CPU())
    check_prepared_with(recipe,scenes)
    return retrieve_prepared(recipe,scenes,backend)
end
function retrieve_prepared(recipe,scenes::AbstractVector,backend)
    history = batch_walk_history(scenes,backend)
    map_scene_results(scene -> retrieve_scene(recipe,scene,backend,history),scenes)
end

"""
Retrieve all window groups of one prepared scene. Every state starts at its
recipe value: a [`PreviousFootprintMedian`](@ref) first guess needs the
footprint's earlier batches and is carried only by `run`. The scene must have
been prepared with `recipe`; [`prepare_retrieval`](@ref) binds the two.
"""
function retrieve(recipe::Recipe,scene::SpectralScene;backend=CPU())
    check_prepared_with(recipe,scene)
    return retrieve_prepared(recipe,scene,backend)
end
function retrieve_prepared(recipe,scene::SpectralScene,backend)
    isempty(scene.groups) && return retrieve_scene(recipe,scene,backend,walk_history(Float64))
    T = eltype(first(first(scene.groups)).y)
    # Public scenes can combine independently prepared groups of different precisions.
    history = all(g -> eltype(first(g).y) === T,scene.groups) ? walk_history(T) : walk_history()
    return retrieve_scene(recipe,scene,backend,history)
end
