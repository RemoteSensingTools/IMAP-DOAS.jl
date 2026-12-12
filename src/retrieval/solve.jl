# Solver calls: the scalar CPU fit and the batched MAP solve (`batch_fit`,
# `batch_solve` → OptimalEstimationRetrievals `solve_batch`).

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
    failed(status) = failed_fit(output,group,args,k,T,p+q,length(y),status)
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
        function modeled(x)
            make_design!(D,reshape(x[p+1:end],:,1))
            return D[:,:,1]*x[1:p]
        end
        solved_fit(output,group,args,k,T,sol,status,criterion,modeled)
    catch err
        err isa Union{SingularException,PosDefException,LAPACKException} || rethrow()
        failed(OE.BatchRankDeficient)
    end
end
"""
    failed_fit(output, group, args, k, T, n, nchannels, status)
    solved_fit(output, group, args, k, T, sol, status, criterion, modeled)

What `cpu_fit` returns for sounding `k`: the full `result` when `output` is
`nothing`, or only the line-screen fields for a `LineScreenOutput`. A failed
fit has `n` NaN states; a solved one takes the OptimalEstimationRetrievals
solution `sol`, and `modeled(x)` evaluates the modeled spectrum only when
the full result needs it.
"""
failed_fit(::Nothing,group,args,k,::Type{T},n,nchannels,status) where T =
    result(group,args,k,fill(T(NaN),n),fill(T(NaN),n,n),fill(T(NaN),n,n),fill(T(NaN),nchannels),solver_outcome(status,0))
failed_fit(::LineScreenOutput,group,args,k,::Type{T},n,nchannels,status) where T =
    line_screen_output(args,fill(T(NaN),n),T(NaN),status,T(NaN))
solved_fit(::Nothing,group,args,k,::Type{T},sol,status,criterion,modeled) where T =
    result(group,args,k,sol.x̂,Matrix(sol.Ŝ),sol.A,modeled(sol.x̂),solver_outcome(status,sol.iterations,criterion,NaN))
solved_fit(output::LineScreenOutput,group,args,k,::Type{T},sol,status,criterion,modeled) where T =
    line_screen_output(args,sol.x̂,sol.Ŝ[output.area_index,output.area_index],status,T(NaN))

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
does. On CPU (the default of `ComputeBackend`) an affine likelihood, a coupled
profile prior or safeguarded bounds need it; other CPU fits use the dense
per-sounding solver.
"""
uses_batch_solver(group,args,alg,::NVIDIA) = true
function uses_batch_solver(group,args,alg,::ComputeBackend)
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
function fit_group(group,args,alg,backend::ComputeBackend,output=nothing;jacobian::NonlinearJacobian)
    affine = any(requires_affine,group)
    uses_batch_solver(group,args,alg,backend) && return batch_fit(group,args,alg,backend,affine,output;jacobian)
    return [cpu_fit(group,args,alg,k,output;jacobian) for k in axes(args.y,2)]
end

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
    linear_sigma = reduce(vcat,(fill(linear_prior_sigma(w.window.fit_space,T),nlinear(w.window)+length(w.window.detector_offsets),b) for w in group))
    return OE.solve_batch(design!,put(args.y),put(args.noise),put(zeros(T,p,b)),put(linear_sigma),put(args.μ),put(args.σ);
                          affine_offset,nonlinear_prior_root=device_prior_root(args.prior_root,put),
                          line_search=OE.batch_line_search(alg),stopping=BATCH_STOPPING,
                          initial=put(args.initial),lower=put(args.lo),upper=put(args.hi),max_iter=alg.max_iter,tol=alg.tol,
                          jacobian_options(jacobian,args,b,put)...)
end
# The root of the coupled nonlinear prior precision (profile modes), when the group has one.
device_prior_root(::Nothing,put) = nothing
device_prior_root(root,put) = put(root)
# Linear coefficients are free in radiance space and weakly constrained in log space.
linear_prior_sigma(::LogRadianceSpace,::Type{T}) where T = T(ARCHIVE_LOG_CONTINUUM_LINEAR_SIGMA)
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
