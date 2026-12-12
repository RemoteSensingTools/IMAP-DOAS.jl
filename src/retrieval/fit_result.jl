# The result of one fit (`result`): state, covariance, averaging kernel, modeled and
# residual spectra and the per-window products.

valid_channel(y, sigma) = isfinite(y) && isfinite(sigma) && sigma > 0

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
    units = vcat([is_potassium_area_term(id) ? "radiance_nm" : "radiance_coefficient" for id in args.linear],
                 [s.unit for s in args.states])
    # The full state: the solver's linear block, then the nonlinear states, in
    # reported coordinates with priors, kinds and owning windows.
    terms = linear_terms(group)
    nonlinear_prior_mean = reported_state(Float64,args.states,0,args.μ[:, k])
    # Maps over the window tuple keep these homogeneous and inferable.
    window_ids = map(w -> w.window.id,group)
    window_linear_sigma = map(w -> reported_linear_prior_sigma(w.window.fit_space),group)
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
        columns[w.window.id * "." * gas] = gas_column_product(w,gas,profile,args.states,p,x,covariance,A)
    end
    # √d²: the remaining nonlinear Gauss–Newton step in posterior standard deviations.
    newton_decrement = sqrt(T(outcome.decrement))
    accepted = accepted_fit(args.acceptance,status,newton_decrement,chi2)
    sif_products = map(w -> sif_product(w.window.fit_space,w,names,x,covariance,status,accepted),group)
    potassium_products = Dict{String,PotassiumProduct{T}}(
        w.window.id => potassium_product(w,only(findall(==(potassium_area_term_name(w.window.id)),names)),names,x,covariance,A,accepted)
        for w in group if !isnothing(w.window.potassium))
    counter = @NamedTuple{iterations::Union{Int32,Int}}((iterations,))
    fit = (; names, units, sif_products, potassium_products, state=x, product_state, covariance, averaging_kernel=A, modeled, residual, mask,
              chi2, dof, status=batch_status(status), solver_status=status, accepted, stop_criterion=batch_criterion(outcome.criterion),
              newton_decrement, counter..., columns, used_previous=args.used_previous,
              detector_nm=reduce(vcat,map(w -> w.center_nm .+ w.detector_offset_nm,group)),
              window_channel_count=[length(w.detector_offset_nm) for w in group],
              full_state..., nonlinear_prior_mean, nonlinear_prior_sigma=args.σ[:, k],
              nonlinear_initial=reported_state(Float64,args.states,0,args.initial[:, k]),prior_trace=args.prior_trace,
              nonlinear_at_bound=nonlinear_at_bound(args,k,product_state))
    any(w -> w.window.fit_space isa LogRadianceSpace,group) || return fit
    return physical_fit(fit,group,k,noise)
end
