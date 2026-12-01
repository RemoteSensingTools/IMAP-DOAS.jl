function group_inputs(group,scene,history)
    linear,states = layout(group)
    T = eltype(first(group).y)
    b = size(first(group).y,2)
    all(w->size(w.y,2)==b,group) || throw(DimensionMismatch("joint windows require equal sounding counts"))
    μ = Matrix{T}(undef,length(states),b)
    σ,lo,hi = similar(μ),similar(μ),similar(μ)
    initial = similar(μ)
    steps = T[]
    used_previous = false
    for (k,s) in pairs(states)
        owners = [w for w in group if s.id in w.w.states]
        prior = first(owners).priors[s.id]
        all(w->isequal(w.priors[s.id],prior),owners) || throw(ArgumentError("inconsistent shared prior $(s.id)"))
        isfinite(prior.mean) && prior.sigma>0 && s.lower<=prior.mean<=prior.upper ||
            throw(ArgumentError("invalid scene prior for $(s.id)"))
        μ[k,:] .= prior.mean
        σ[k,:] .= prior.sigma
        lo[k,:] .= s.lower
        hi[k,:] .= prior.upper
        initial[k,:] .= prior.mean
        push!(steps,T(s.step))
    end
    walks = findall(s -> isfinite(s.walk_sigma), states)
    for walk in walks
        scene.frame > 0 && scene.footprint > 0 && b == 1 ||
            throw(ArgumentError("walk_sigma requires individually identified frames and footprints"))
        shift = states[walk]
        previous = get(history, (shift.id, scene.footprint), nothing)
        isnothing(previous) && continue
        previous.frame + 1 == scene.frame || continue
        used_previous = true
        for (k, state) in pairs(states)
            haskey(previous.warm, state.id) || continue
            warm = previous.warm[state.id]
            if state.kind isa GasLogScale && state.species == "H2O"
                owner = first(w for w in group if state.id in w.w.states && shift.id in w.w.states)
                warm -= log(owner.water_anchor)
            end
            initial[k, 1] = clamp(warm, lo[k, 1], hi[k, 1])
        end
        μ[walk, 1] = initial[walk, 1]
        σ[walk, 1] = hypot(previous.sigma, shift.walk_sigma)
    end
    (;linear,states,μ,σ,lo,hi,initial,steps,walks,used_previous,
      y=reduce(vcat,(w.y for w in group)),noise=reduce(vcat,(w.noise for w in group)))
end

# A scale perturbation changes the column by the prior molecules in its pressure group.
# The gradient is in the full retrieval coordinates, including zero entries for continuum.
function gas_column_product(window, species, profile, states, nlinear, x, covariance, A)
    dry_air = sum(window.dry)
    contribution = window.dry .* profile ./ dry_air
    mole_fraction = sum(contribution)
    gradient = zeros(eltype(x), length(x))
    for (i, state) in pairs(states)
        state.id in window.w.states && state.species == species || continue
        top, bottom = state.pressure_hpa
        layers = (top .< window.pressure) .& (window.pressure .<= bottom)
        weight = sum(contribution[layers])
        j = nlinear + i
        factor = scale(state.kind, x[j])
        mole_fraction += weight * (factor - 1)
        gradient[j] = state.kind isa GasLogScale ? weight * factor : weight
    end
    return (; dry_mole_fraction=mole_fraction, vertical_column=mole_fraction * dry_air,
              sigma=sqrt(max(0, dot(gradient, covariance, gradient))),
              averaging_kernel=A' * gradient)
end

valid_channel(y, sigma) = isfinite(y) && isfinite(sigma) && sigma > 0

function result(group, args, k, x, covariance, A, modeled, status, iterations)
    y, noise = args.y[:, k], args.noise[:, k]
    mask = valid_channel.(y, noise)
    residual = ifelse.(mask, y .- modeled, eltype(y)(NaN))
    dof = tr(A)
    measurement_dof = count(mask) - dof
    chi2 = measurement_dof > 0 ? sum(abs2, residual[mask] ./ noise[mask]) / measurement_dof : oftype(dof, NaN)

    p = length(args.linear)
    names = vcat(args.linear, [s.id for s in args.states])
    units = vcat(fill("radiance_coefficient", p), [s.unit for s in args.states])
    columns = Dict(w.w.id * "." * gas =>
                   gas_column_product(w, gas, vmr, args.states, p, x, covariance, A)
                   for w in group for (gas, vmr) in w.vmr)
    return (; names, units, state=x, covariance, averaging_kernel=A, modeled, residual, mask,
              chi2, dof, status, iterations, columns, used_previous=args.used_previous,
              detector_nm=reduce(vcat, (w.ref .+ w.d for w in group)),
              window_channel_count=[length(w.d) for w in group],
              nonlinear_prior_mean=args.μ[:, k], nonlinear_prior_sigma=args.σ[:, k],
              nonlinear_initial=args.initial[:, k])
end

function cpu_fit(group,args,alg,k)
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
        result(group,args,k,fill(T(NaN),p+q),fill(T(NaN),p+q,p+q),fill(T(NaN),p+q,p+q),fill(T(NaN),length(y)),status,0)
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
        make_design!(D,reshape(x[p+1:end],:,1))
        fit = D[:,:,1]*x[1:p]
        result(group,args,k,x,Matrix(sol.Ŝ),sol.A,fit,sol.converged ? :converged : :iteration_limit,sol.iterations)
    catch err
        err isa Union{SingularException,PosDefException,LAPACKException} || rethrow()
        failed(:rank_deficient)
    end
end
fit_group(group,args,alg,::CPU) = [cpu_fit(group,args,alg,k) for k in axes(args.y,2)]

function fit_group(group,args,alg,backend::NVIDIA)
    put(a) = to_backend(backend,a)
    T = eltype(args.y)
    b = size(args.y,2)
    p = length(args.linear)
    sol = OE.solve_batch(group_design(group,args.states,backend,1:b),put(args.y),put(args.noise),
        put(zeros(T,p,b)),put(fill(T(Inf),p,b)),put(args.μ),put(args.σ);
        initial=put(args.initial),lower=put(args.lo),upper=put(args.hi),steps=put(repeat(args.steps,1,b)),
        strategy=alg isa OE.GaussNewton ? :gauss_newton : :safeguarded,max_iter=alg.max_iter,tol=alg.tol)
    h = map(Array,sol)
    map(1:b) do k
        status = Symbol(replace(lowercase(string(h.status[k])),"batch"=>""))
        status = get(Dict(:rankdeficient=>:rank_deficient,:nomeasurements=>:no_measurements,
                          :iterationlimit=>:iteration_limit,:nodescent=>:no_descent),status,status)
        result(group,args,k,h.state[:,k],h.covariance[:,:,k],h.averaging_kernel[:,:,k],h.fitted[:,k],status,h.iterations[k])
    end
end

function save_walk!(history,scene,group,args,fit)
    for i in args.walks
        shift = args.states[i]
        key = (shift.id, scene.footprint)
        k = length(args.linear) + i
        accepted = fit.status == :converged && fit.chi2 <= shift.accept_chi2 &&
                   shift.lower * 0.95 < fit.state[k] < shift.upper * 0.95
        if accepted
            warm = Dict{String,eltype(fit.state)}()
            for w in group
                shift.id in w.w.states || continue
                for (j, state) in pairs(args.states)
                    state.id in w.w.states || continue
                    x = fit.state[length(args.linear) + j]
                    if state.kind isa GasLogScale && state.species == "H2O"
                        x += log(w.water_anchor)
                    end
                    warm[state.id] = x
                end
            end
            history[key] = (; frame=scene.frame, warm, sigma=sqrt(max(0,fit.covariance[k,k])))
        else
            delete!(history, key)
        end
    end
end

"""Fit independent window groups. Shared state IDs form a joint MAP problem."""
function retrieve_batch(recipe::Recipe,scenes;backend=CPU())
    history = Dict{Tuple{String,Int},Any}()
    map(scenes) do scene
        map(scene.groups) do group
            args = group_inputs(group,scene,history)
            fits = fit_group(group,args,recipe.algorithm,backend)
            save_walk!(history,scene,group,args,first(fits))
            (;windows=[w.w.id for w in group], frame=scene.frame,footprint=scene.footprint,fits)
        end
    end
end
"""Retrieve all window groups of one prepared scene."""
retrieve(recipe::Recipe,scene::SpectralScene;backend=CPU()) = only(retrieve_batch(recipe,(scene,);backend))
