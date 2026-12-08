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
function solver_inputs(::Type{T}, id, lower_bound, step_size, prior) where T
    raw = (prior.mean, prior.sigma, lower_bound, prior.upper, step_size)
    values = T.(raw)
    center, sigma, lower, upper, step = values
    (all(isfinite.(raw) .== isfinite.(values)) && valid_width(sigma) && step > 0 &&
     lower < upper && lower <= center <= upper) ||
        throw(ArgumentError("state $id prior, bounds or step cannot be represented in $T"))
    return values
end

solver_inputs(T,state,prior) = solver_inputs(T,state.id,state.lower,state.step,prior)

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
function apply_walk_prior!(initial,lo,hi,prior_trace,states,group,shift,
                           posterior::WalkPosterior,process_sigma,previous_frame,previous_sounding_id)
    for (k, state) in pairs(states)
        haskey(posterior.warm, state.id) || continue
        warm = posterior.warm[state.id]
        if whole_water_log_scale(state)
            anchor = shared_water_anchor(group,state.id,shift.id)
            isnothing(anchor) && continue
            warm -= log(anchor)
        end
        initial[k, 1] = clamp(warm, lo[k, 1], hi[k, 1])
        provenance = state.sequence isa Independent ? (;previous_frame,previous_sounding_id) : (;)
        prior_trace[k] = merge(prior_trace[k],provenance,(;warm_started=true,initial_source="previous_posterior"))
    end
    return eltype(initial)(hypot(posterior.sigma,process_sigma))
end

function group_inputs(group,scene,history; use_walk=true)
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
        center, sigma, lower, upper, step = solver_inputs(T,s.id,s.lower,s.step,prior)
        μ[k,:] .= center
        σ[k,:] .= sigma
        lo[k,:] .= lower
        hi[k,:] .= upper
        initial[k,:] .= center
        push!(steps,step)
        prior_trace[k] = (;id=s.id,base_mean=Float64(prior.mean),base_sigma=Float64(prior.sigma),
                           mean_source=shared_prior_source(p->p.mean_source,owners),
                           sigma_source=shared_prior_source(p->p.sigma_source,owners),
                           lower=Float64(lower),upper=Float64(upper),
                           sequence_status=s.sequence isa Independent ? "independent" : use_walk ? "no_previous" : "disabled",
                           previous_frame=0,previous_sounding_id=Int64(0),warm_started=false,initial_source="base")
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
    (;linear,states,μ,σ,lo,hi,initial,steps,walks,used_previous,prior_trace,
      prior_root=any(w -> any(s -> s.prior isa ProfileMarginal,w.states),group) ? profile_prior_root(states,σ) : nothing,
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
function potassium_product(w, i, names, state, covariance, averaging_kernel, status)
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
        lorentz = Float64(z)*0.001
        if isfinite(lorentz) && lorentz >= 0
            # Differentiate the half-height root in rest-frame nm per state pm.
            step = cbrt(eps(Float64))*max(gaussian,lorentz)
            low = max(0.0,lorentz-step)
            high = lorentz+step
            derivative = 0.001*(intrinsic_fwhm(gaussian,high)-intrinsic_fwhm(gaussian,low))/(high-low)
            lorentz_sigma_pm = sqrt(max(zero(area),covariance[j,j]))
            fwhm_sigma = abs(derivative)*lorentz_sigma_pm
            area_fwhm_covariance = derivative*covariance[i,j]
            width_response = averaging_kernel[j,j]
            tol = max(s.step*1e-3,16eps(eltype(state))*max(abs(z),1))
            width_at_bound = z <= s.lower+tol || z >= w.priors[s.id].upper-tol
            width_interval_in_bounds = s.lower < z-lorentz_sigma_pm && z+lorentz_sigma_pm < w.priors[s.id].upper
            width_usable = status === :converged && !width_at_bound && width_interval_in_bounds && isfinite(fwhm_sigma) &&
                           fwhm_sigma > 0 && width_response > sqrt(eps(eltype(state)))
        end
    end
    return PotassiumProduct{eltype(state)}((; area, sigma, area_mw_m2_sr=area*factor, sigma_mw_m2_sr=sigma*factor,
        intrinsic_fwhm_nm=intrinsic_fwhm(gaussian,lorentz),intrinsic_fwhm_sigma_nm=fwhm_sigma,
        area_fwhm_covariance,area_fwhm_covariance_mw_m2_sr_nm=area_fwhm_covariance*factor,
        lorentz_hwhm_nm=lorentz,width_fitted=fitted,width_at_bound,width_interval_in_bounds,width_usable,
        width_measurement_response=width_response))
end

function result(group, args, k, x, covariance, A, modeled, status, iterations)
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
    T = eltype(x)
    columns = Dict{String,GasColumnProduct{T,promote_type(T,Float64)}}()
    for w in group, (gas,profile) in w.vmr
        if !iszero(w.native_band) && !any(s -> s.species == gas && s.kind isa GasProfileState,w.states)
            continue
        end
        columns[w.w.id * "." * gas] = gas_column_product(w,gas,profile,args.states,p,x,covariance,A)
    end
    sif_products = map(w -> sif_product(w.w.fit_space,w,names,x,covariance,status),group)
    potassium_products = Dict{String,PotassiumProduct{T}}(
        w.w.id => potassium_product(w,only(findall(==(w.w.id*".potassium_area"),names)),names,x,covariance,A,status)
        for w in group if !isnothing(w.w.potassium))
    counter = @NamedTuple{iterations::Union{Int32,Int}}((iterations,))
    fit = (; names, units, sif_products, potassium_products, state=x, covariance, averaging_kernel=A, modeled, residual, mask,
              chi2, dof, status, counter..., columns, used_previous=args.used_previous,
              detector_nm=reduce(vcat,map(w -> w.ref .+ w.d,group)),
              window_channel_count=[length(w.d) for w in group],
              nonlinear_prior_mean=args.μ[:, k], nonlinear_prior_sigma=args.σ[:, k],
              nonlinear_initial=args.initial[:, k],prior_trace=args.prior_trace)
    any(w -> w.w.fit_space isa LogRadianceSpace,group) || return fit
    return physical_fit(fit,group,k,noise)
end

"""Request only the fitted state, emission-area variance and status for a fixed-width line screen."""
struct LineScreenOutput
    area_index::Int
end

function cpu_fit(group,args,alg,k,output=nothing)
    T = eltype(args.y)
    p,q = length(args.linear),length(args.states)
    y,noise = args.y[:,k],args.noise[:,k]
    mask = valid_channel.(y, noise)
    make_design! = group_design(group,args.states,CPU(),k:k)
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
    function failed(status)
        x = fill(T(NaN),p+q)
        output isa LineScreenOutput && return (;state=x,area_variance=T(NaN),status)
        result(group,args,k,x,fill(T(NaN),p+q,p+q),fill(T(NaN),p+q,p+q),fill(T(NaN),length(y)),status,0)
    end
    any(mask) || return failed(:no_measurements)
    design = zeros(T,count(mask),p)
    design!(design,args.initial[:,k])
    rank(design./noise[mask])==p || return failed(:rank_deficient)
    Sa = Diagonal(fill(T(Inf),p))
    Se = Diagonal(noise[mask].^2)
    try
        if q==0
            sol = OE.solve(OE.BayesianLinearProblem(design,y[mask],zeros(T,p),Sa,Se),OE.RodgersQR())
        else
            prob = OE.SeparableNonlinearProblem(design!,y[mask],zeros(T,p),Sa,μ,Diagonal(σ.^2),Se;
                    nonlinear_jacobian=jacobian!,initial=args.initial[:,k],lower=lo,upper=hi)
            sol = OE.solve(prob,alg)
        end
        x = sol.x̂
        all(isfinite,x) && all(isfinite,sol.Ŝ) || return failed(:rank_deficient)
        status = sol.converged ? :converged : :iteration_limit
        if output isa LineScreenOutput
            area = output.area_index
            return (;state=x,area_variance=sol.Ŝ[area,area],status)
        end
        make_design!(D,reshape(x[p+1:end],:,1))
        fit = D[:,:,1]*x[1:p]
        result(group,args,k,x,Matrix(sol.Ŝ),sol.A,fit,status,sol.iterations)
    catch err
        err isa Union{SingularException,PosDefException,LAPACKException} || rethrow()
        failed(:rank_deficient)
    end
end
function fit_group(group,args,alg,backend::CPU,output=nothing)
    affine = any(requires_affine,group)
    profile_prior = any(w -> any(s -> s.prior isa ProfileMarginal,w.states),group)
    # An affine likelihood or a coupled profile is intrinsically batched.
    (affine || profile_prior) && return batch_fit(group,args,alg,backend,affine,output)
    safeguarded_bounds = alg isa OE.SafeguardedGaussNewton &&
        (any(isfinite,args.lo) || any(isfinite,args.hi))
    (!isnothing(args.prior_root) || safeguarded_bounds) && return batch_fit(group,args,alg,backend,affine,output)
    return [cpu_fit(group,args,alg,k,output) for k in axes(args.y,2)]
end

fit_group(group,args,alg,backend::NVIDIA,output=nothing) =
    batch_fit(group,args,alg,backend,any(requires_affine,group),output)

function batch_fit(group,args,alg,backend,affine_offset,output=nothing)
    put(a) = to_backend(backend,a)
    T = eltype(args.y)
    b = size(args.y,2)
    p = length(args.linear)
    # The archive uses variance 10³⁰ on the log-continuum coefficients.
    linear_sigma = reduce(vcat,(fill(w.w.fit_space isa LogRadianceSpace ? T(1e15) : T(Inf),nlinear(w.w)+length(w.w.detector_offsets),b) for w in group))
    design! = group_design(group,args.states,backend,1:b;affine_offset)
    # Older batched solvers accept neither optional keyword. Supply each
    # only when the retrieval uses the corresponding extension.
    offset_options = affine_offset ? (;affine_offset=true) : (;)
    prior_options = isnothing(args.prior_root) ? (;) : (;nonlinear_prior_root=put(args.prior_root))
    search = alg isa OE.SafeguardedGaussNewton ?
             (;strategy=:safeguarded,alg.step_reduction,alg.max_backtracks,alg.cost_tolerance) : (;strategy=:gauss_newton)
    sol = OE.solve_batch(design!,put(args.y),put(args.noise),
        put(zeros(T,p,b)),put(linear_sigma),put(args.μ),put(args.σ);offset_options...,prior_options...,search...,
        initial=put(args.initial),lower=put(args.lo),upper=put(args.hi),steps=put(repeat(args.steps,1,b)),
        max_iter=alg.max_iter,tol=alg.tol)
    return batch_results(output,group,args,sol)
end

# Return only the arrays used in scientific products to host memory.
host_array(x::Array) = x
host_array(x) = Array(x)
const batch_status_names = Dict(:BatchActive=>:active, :BatchConverged=>:converged,
    :BatchIterationLimit=>:iteration_limit, :BatchRankDeficient=>:rank_deficient,
    :BatchNoMeasurements=>:no_measurements, :BatchInvalidModel=>:invalid_model,
    :BatchNoDescent=>:no_descent)

function batch_status(status)
    get(batch_status_names,Symbol(status)) do
        Symbol(replace(lowercase(string(status)),"batch"=>""))
    end
end

function batch_results(::Nothing,group,args,sol)
    T = eltype(args.y)
    state = host_array(sol.state)::Matrix{T}
    covariance = host_array(sol.covariance)::Array{T,3}
    kernel = host_array(sol.averaging_kernel)::Array{T,3}
    fitted = host_array(sol.fitted)::Matrix{T}
    outcomes = map(batch_status,host_array(sol.status))::Vector{Symbol}
    iterations = host_array(sol.iterations)::Vector{Int32}
    pack(k) = result(group,args,k,state[:,k],covariance[:,:,k],kernel[:,:,k],fitted[:,k],
                     outcomes[k],iterations[k])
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
    outcomes = map(batch_status,host_array(sol.status))::Vector{Symbol}
    return [(;state=state[:,k],area_variance=variance[k],status=outcomes[k]) for k in eachindex(outcomes)]
end

function inside_walk_bounds(shift, lower, upper)
    if isfinite(lower) && isfinite(upper)
        margin = 0.025 * upper - 0.025 * lower
        return lower + margin < shift < upper - margin
    end
    return lower < shift < upper
end

function save_walk!(history,scene,group,args,fit)
    for i in args.walks
        shift = args.states[i]
        sequence = shift.sequence::PreviousAccepted
        shift_id = shift.id::String
        key = (shift_id, scene.footprint)
        k = length(args.linear) + i
        accepted = fit.status == :converged && fit.chi2 <= sequence.accept_chi2 &&
                   inside_walk_bounds(fit.state[k], args.lo[i,1], args.hi[i,1])
        T = eltype(fit.state)
        if !accepted
            history[key] = WalkRecord{T}(scene.frame,scene.sounding_id,scene.is_fire,nothing)
            continue
        end
        warm = Dict{String,T}()
        sigma = sqrt(max(0,fit.covariance[k,k]))
        for (j,state) in pairs(args.states)
            id = state.id::String
            x = fit.state[length(args.linear)+j]
            if whole_water_log_scale(state)
                anchor = shared_water_anchor(group,id,shift_id)
                isnothing(anchor) && continue
                x += log(anchor)
            else
                any(w -> owns_states(w,id,shift_id),group) || continue
            end
            warm[id] = x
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

function retrieve_scene(recipe,scene,backend,history)
    if screened_groups(recipe,scene.groups)
        return retrieve_screened_scene(recipe,scene,backend,history)
    end
    map_groups(scene.groups) do group
        args = group_inputs(group,scene,history)
        fits = fit_group(group,args,recipe.algorithm,backend)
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

"""Fit independent window groups. Shared state IDs form a joint MAP problem."""
function retrieve_batch(recipe::Recipe,scenes;backend=CPU())
    history = batch_walk_history(scenes,backend)
    map_scene_results(scene -> retrieve_scene(recipe,scene,backend,history),scenes)
end

"""Retrieve all window groups of one prepared scene."""
function retrieve(recipe::Recipe,scene::SpectralScene;backend=CPU())
    isempty(scene.groups) && return retrieve_scene(recipe,scene,backend,walk_history(Float64))
    T = eltype(first(first(scene.groups)).y)
    # Public scenes can combine independently prepared groups of different precisions.
    history = all(g -> eltype(first(g).y) === T,scene.groups) ? walk_history(T) : walk_history()
    return retrieve_scene(recipe,scene,backend,history)
end
