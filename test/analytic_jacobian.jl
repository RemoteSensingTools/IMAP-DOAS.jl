# Analytic nonlinear Jacobians against fourth-order central differences of the
# same design, for every state kind with an analytic derivative.
using IMAPDOAS, LinearAlgebra, Test, HDF5
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index
import OptimalEstimationRetrievals as OE
const IJac = IMAPDOAS

"""
Largest column error of the Float64 analytic Jacobian, relative to the
column's largest finite-difference value. With `LinearInterpolant`,
wavelength states (shift, calibration, solar stretch and velocity) use slopes
smoothed over one node spacing (`interpolant_slope`), so their columns are
compared with differences of the forward model built with `BoxSmoothedLinear`,
whose exact derivative those slopes are.
"""
const ANALYTIC_JACOBIAN_RTOL = 1e-6
"""
Fraction of each state's recipe step used for the reference differences. The
linear interpolants of the solar, gas and emission inputs have kinks at their
nodes; a short step keeps few samples straddling one.
"""
const REFERENCE_STEP_FRACTION = 1e-5
"""
Reference step fraction for states evaluated on kinks. The samples sit within
rounding, about 1e-10 of a grid step, of a node; central differences see the
symmetric slope only with a step far beyond that offset.
"""
const KINK_REFERENCE_STEP_FRACTION = 1e-3
"""Largest column error of the Float32 device Jacobian against the CPU Float64 analytic Jacobian."""
const FLOAT32_JACOBIAN_RTOL = 1e-4
# Rounding allowances, in units of eps, of an interpolated quadratic and its slope.
const CUBIC_VALUE_ULPS = 4
const CUBIC_SLOPE_ULPS = 64
const SMOOTHED_SLOPE_ULPS = 8
"""Offset of the evaluated state from the initial state, as a fraction of each state's step."""
const STATE_OFFSET_FRACTION = 0.37
"""
Largest state difference, in posterior σ, between analytic and finite-difference
Float64 fits. The analytic wavelength slopes are smoothed over one node spacing
(`interpolant_slope`), so the two Jacobians reach slightly different fixed points.
"""
const ANALYTIC_FIT_TOLERANCE = 0.01
"""Detector channels without a measurement in the masked dense-solver fit."""
const MASKED_CHANNELS = (3,4,17)
"""
Largest state difference, in posterior σ, between Float32 and Float64 analytic
fits with the safeguarded solver. Float32 resolves the solar stretch only to
about 0.3σ, which moves the correlated calibration, SIF and water states by
about 0.02σ; Float32 finite differences move them alike.
"""
const FLOAT32_FIT_TOLERANCE = 0.05

"""
State kind defined outside IMAPDOAS without an analytic derivative. The
forward model ignores it.
"""
struct UndifferentiatedKind <: IMAPDOAS.StateKind end

"""
State kind defined outside IMAPDOAS that the forward model ignores, with its
own analytic term. Extending the analytic Jacobian needs only a term type and
its `radiance_term` and `radiance_derivative` methods.
"""
struct InertKind <: IMAPDOAS.StateKind end
struct InertTerm <: IJac.RadianceTerm end
IJac.radiance_term(::InertKind,slot::IJac.StateSlot) = InertTerm()
IJac.radiance_derivative(::InertTerm,J,s,d) = (zero(d.P),zero(d.P))
for K in (UndifferentiatedKind,InertKind)
    @eval IJac.state_defaults(::$K) = (unit="1", lower=-Inf, step=0.01)
    # Neither moves the detector wavelengths.
    @eval IJac.detector_wavelength_role(::$K) = IJac.FixedDetectorWavelength()
end
# Product labels of the kinds defined here.
IJac.kind_label(::Type{UndifferentiatedKind}) = "undifferentiated_test_kind"
IJac.kind_label(::Type{InertKind}) = "inert_test_kind"

"""
Linear interpolant smoothed with a box of one node spacing on a uniform grid,
held constant outside the grid. Its exact derivative is the slope of
`LinearInterpolant` (`interpolant_slope`), so differences of a forward model
built with it check the wavelength columns of the analytic Jacobian exactly.
"""
struct BoxSmoothedLinear <: IJac.SpectralInterpolant end
IJac.prepare_interpolant(::BoxSmoothedLinear,grid,lengths,values) = values
IJac.stencil_reach(::BoxSmoothedLinear) = (1,2)
IJac.interpolant_slope(::BoxSmoothedLinear,args...) = IJac.interpolant_slope(LinearInterpolant(),args...)
function IJac.interpolant_value(::BoxSmoothedLinear,grid,values,k,f,b)
    v(i) = IJac.at_sounding(values,clamp(i,1,length(grid)),b)
    half = one(f)/2
    # Average of the interpolant over [u - 1/2, u + 1/2] in node units.
    if f >= half
        a = f-half
        return (1-a)*v(k) + (v(k+1)-v(k))*(1-a^2)/2 + a*v(k+1) + (v(k+2)-v(k+1))*a^2/2
    else
        c = half-f
        return c*v(k-1) + (v(k)-v(k-1))*(1-(1-c)^2)/2 + (1-c)*v(k) + (v(k+1)-v(k))*(1-c)^2/2
    end
end
"""
Natural cubic spline on a uniform grid, defined only here: its
`prepare_interpolant!` solves for the node curvatures of every spectrum or
optical-depth column with a KernelAbstractions Thomas solve, one work item per
column, in the working precision and on the values' backend, into storage from
`interpolant_workspace`. It exercises the preparation interface on CPU and
CUDA without changes to IMAPDOAS. Outside the grid it holds the end values.
"""
struct NaturalCubicSpline <: IJac.SpectralInterpolant end
IJac.stencil_reach(::NaturalCubicSpline) = (0,1)
# The natural spline's node equations M[i-1] + 4M[i] + M[i+1] = 6Δ²v[i] in node
# units, with zero curvature at both ends.
const SPLINE_DIAGONAL = 4
const SPLINE_RHS_SCALE = 6
# Thomas solve of one column `c` of the n × m node values; `sounding(c)` is its
# sounding, whose node count `lengths` gives (all nodes without lengths). The
# padding beyond a sounding's nodes keeps zero curvature.
@inline spline_nodes(::Nothing,n,b) = n
@inline spline_nodes(lengths,n,b) = lengths[b]
@kernel function natural_curvature!(curvature, sweep, values, lengths, per_sounding)
    c = @index(Global)
    T = eltype(curvature)
    n = size(values,1)
    m = spline_nodes(lengths,n,(c-1) ÷ per_sounding + 1)
    for i in 1:n
        curvature[i,c] = zero(T)
    end
    if m >= 3
        # Forward sweep over the interior nodes 2:m-1.
        for i in 2:m-1
            rhs = T(SPLINE_RHS_SCALE)*(values[i+1,c] - 2values[i,c] + values[i-1,c])
            pivot = T(SPLINE_DIAGONAL) - (i > 2 ? sweep[i-1,c] : zero(T))
            sweep[i,c] = one(T)/pivot
            curvature[i,c] = (rhs - (i > 2 ? curvature[i-1,c] : zero(T)))/pivot
        end
        for i in m-2:-1:2
            curvature[i,c] -= sweep[i,c]*curvature[i+1,c]
        end
    end
end
"""Curvature and sweep storage shaped like the values, on their backend."""
IJac.interpolant_workspace(::NaturalCubicSpline,values) = (; curvature=similar(values), sweep=similar(values))
function IJac.prepare_interpolant!(ws,::NaturalCubicSpline,grid,lengths,values)
    n = size(values,1)
    columns = length(values) ÷ n
    per_sounding = isnothing(lengths) ? 1 : columns ÷ length(lengths)
    flat(x) = reshape(x,n,columns)
    backend = KA.get_backend(values)
    # A kernel launch with an empty range fails on CUDA (no gas coefficients, say).
    columns > 0 && natural_curvature!(backend)(flat(ws.curvature),flat(ws.sweep),flat(values),lengths,per_sounding;ndrange=columns)
    return (; values, ws.curvature)
end
IJac.prepare_interpolant(scheme::NaturalCubicSpline,grid,lengths,values) =
    IJac.prepare_interpolant!(IJac.interpolant_workspace(scheme,values),scheme,grid,lengths,values)
function spline_coefficients(grid,prepared,k,b)
    at(x,i) = IJac.at_sounding(x,i,b)
    return at(prepared.values,k), at(prepared.values,k+1), at(prepared.curvature,k), at(prepared.curvature,k+1)
end
function IJac.interpolant_value(::NaturalCubicSpline,grid,prepared,k,f,b)
    p0, p1, m0, m1 = spline_coefficients(grid,prepared,k,b)
    g = 1-f
    return g*p0 + f*p1 + ((g^3-g)*m0 + (f^3-f)*m1)/6
end
function IJac.interpolant_slope(::NaturalCubicSpline,grid,prepared,k,f,x,b)
    p0, p1, m0, m1 = spline_coefficients(grid,prepared,k,b)
    g = 1-f
    slope = (p1-p0 + ((1-3g^2)*m0 + (3f^2-1)*m1)/6)/(grid[k+1]-grid[k])
    return grid[1] <= x <= grid[end] ? slope : zero(slope)
end

"""Scheme whose forward model has the exact derivative used for wavelength states of `scheme`."""
slope_reference(scheme) = scheme
slope_reference(::LinearInterpolant) = BoxSmoothedLinear()

"""The same prepared windows, evaluated with interpolation scheme `scheme`."""
with_interpolant(group,::Nothing) = group
with_interpolant(group,scheme) = map(w -> (; w..., interpolant=scheme),group)

"""Whether a state moves the sample wavelengths, so its derivative uses the smoothed slopes."""
wavelength_state(kind) = kind isa Union{Shift,WavelengthCalibration,IJac.SolarWavelengthState}

# Every state kind and window option the kernel differentiates: a fine-grid
# Legendre continuum, surface SIF, shift, two calibration orders, a solar
# stretch and a linear and a logarithmic gas scale.
# Optional detector offsets add columns that the Jacobian skips, `extra`
# states are appended to the window and `masked` channels have no measurement.
function rich_window_input(; precision=Float64, basis=Legendre(), placement=BeforeILS(), emission=SurfaceSIF(),
                           jacobian=AnalyticJacobian(), offsets=(), solver=OE.SafeguardedGaussNewton, extra=(), masked=(),
                           interpolant=IJac.DEFAULT_SPECTRAL_INTERPOLANT)
    window = Window(:rich; range_nm=(769.6,771.2), reference_nm=770.3, polynomial=Polynomial(basis,2),
                    continuum=placement, emission, detector_offsets=offsets,
                    states=(:shift,:linear,:quadratic,:stretch,:oxygen,:water,(Symbol(s.id) for s in extra)...))
    states = (State(:shift,Shift(); prior=Uninformative(1.5), lower=-15., upper=15., step=0.02),
              State(:linear,WavelengthCalibration(1); prior=Uninformative(0.8), lower=-30., upper=30., step=0.02),
              State(:quadratic,WavelengthCalibration(2); prior=Uninformative(-0.6), lower=-30., upper=30., step=0.02),
              State(:stretch,SolarStretch(); prior=Uninformative(1.00001), lower=0.99995, upper=1.00005, step=1e-6),
              State(:oxygen,GasScale(); species="O2", prior=Uninformative(0.9), lower=0.1, upper=3., step=0.001),
              State(:water,GasLogScale(); species="H2O", prior=Uninformative(0.2), lower=-2., upper=2., step=0.001),
              extra...)
    recipe = RetrievalModel((window,states...); nonlinear_jacobian=jacobian, spectral_interpolant=interpolant,
                            algorithm=solver(max_iter=30,tol=precision === Float32 ? 2e-5 : 1e-8))
    fine = collect(769.55:0.002:771.25)
    detector = fine[53:8:end-52]
    rest = collect(769.2:0.00025:771.6)
    gas = collect(769.2:0.001:771.6)
    bell(λ,c,w) = exp(-((λ-c)/w)^2)
    sun(λ) = 1 - 0.51bell(λ,769.91,0.023) - 0.32bell(λ,770.54,0.025) - 0.39bell(λ,771.04,0.020)
    oxygen(λ) = 0.21bell(λ,769.69,0.014) + 0.22bell(λ,770.03,0.021) + 0.27bell(λ,770.65,0.026)
    water(λ) = 0.06bell(λ,769.84,0.018) + 0.09bell(λ,770.41,0.017) + 0.05bell(λ,770.97,0.022)
    R = [abs(λ-d) <= 0.065 ? exp(-4log(2)*((λ-d)/0.036)^2) : 0.0 for d in detector, λ in fine]
    R ./= sum(R;dims=2)
    shape = [1 + 0.3*(λ-770.3) for λ in fine]
    input = Dict("wavelength_nm"=>fine,"detector_nm"=>detector,"response"=>R,
        "solar_wavelength_nm"=>rest,"solar"=>sun.(rest),"absorption_wavelength_nm"=>gas,
        "pressure_hpa"=>[600.],"optical_depth/O2"=>reshape(oxygen.(gas),:,1),"optical_depth/H2O"=>reshape(water.(gas),:,1),
        "incident_airmass"=>1.3,"viewing_airmass"=>1.1,"telluric_doppler_factor"=>1+2e-6,"solar_doppler_factor"=>1-3e-6,
        "radiance"=>zeros(length(detector)),"noise_sigma"=>fill(1e-3,length(detector)))
    emission isa NoEmission || merge!(input,Dict("sif_shape"=>shape,"sif_reference_nm"=>770.3))
    # Simulate the measurement away from the initial state.
    coefficients = [[0.8,0.05,-0.02,0.01][1:3+!(emission isa NoEmission)]; fill(0.003,length(offsets))]
    modeled = simulate(prepare(recipe,Dict("rich"=>input)),coefficients,[2.1,1.2,-0.9,1.000015,1.05,0.25,zeros(length(extra))...])
    input["radiance"] = modeled .+ 2e-4 .* sin.(1.7 .* eachindex(modeled))
    input["radiance"][collect(masked)] .= NaN
    return recipe, input
end
function rich_window_scene(; precision=Float64, options...)
    recipe, input = rich_window_input(;precision,options...)
    return recipe, prepare(recipe,Dict("rich"=>input);precision)
end

# Sixth-order central differences of the group model D(θ)c + offset(θ).
function reference_jacobian(design!,D,θ,c,steps,affine)
    n, q, b = size(D,1), size(θ,1), size(θ,2)
    p = size(c,1)
    model(x) = (design!(D,x); m = similar(D,n,b); for k in 1:b
                    m[:,k] = view(D,:,1:p,k)*view(c,:,k) .+ (affine ? view(D,:,p+1,k) : zero(view(D,:,1,k))) end; m)
    G = zeros(eltype(D),n,q,b)
    for s in 1:q, k in 1:b
        # A step exactly representable at θ keeps the stencil symmetric.
        h = (θ[s,k] + steps[s]) - θ[s,k]
        shifted(δ) = (x = copy(θ); x[s,k] += δ; model(x)[:,k])
        G[:,s,k] .= (45 .* (shifted(h) .- shifted(-h)) .- 9 .* (shifted(2h) .- shifted(-2h)) .+ (shifted(3h) .- shifted(-3h))) ./ (60h)
    end
    return G
end

"""
Per-state errors of the analytic Jacobian of every group of `scene` on
`backend`, relative to the largest reference value of each column, on measured
channels. The reference is sixth-order central differences of the CPU design,
or, with `reference_scene` (the same setup in Float64), its CPU analytic Jacobian.
With `interpolant`, the windows use that interpolation scheme; `state`
replaces the evaluated state matrix.
"""
function analytic_jacobian_errors(recipe, scene; backend=CPU(), reference_scene=nothing, offset=STATE_OFFSET_FRACTION,
                                  interpolant=nothing, state=nothing)
    errors = Dict{String,Float64}()
    reference = something(reference_scene,scene)
    for (prepared,prepared_base) in zip(scene.groups,reference.groups)
        group, base = with_interpolant(prepared,interpolant), with_interpolant(prepared_base,interpolant)
        args = IJac.group_inputs(base,reference,IJac.walk_history(eltype(first(base).y));acceptance=IJac.DEFAULT_FIT_ACCEPTANCE)
        ids = String[s.id for s in args.states]
        affine = any(IJac.requires_affine,group)
        R = eltype(args.y)
        n, p, q, b = size(args.y,1), length(args.linear), length(ids), size(args.y,2)
        # Fixture states can sit on interpolation nodes or layer edges, where
        # the model has kinks; evaluate a little off them unless `offset` is zero.
        θ = isnothing(state) ? clamp.(args.initial .+ offset .* args.steps,args.lo,args.hi) : state
        # Against a Float64 reference both Jacobians see the state rounded to the
        # tested precision, which isolates the arithmetic from the quantization
        # of the state itself (such as a Float32 solar stretch near one).
        isnothing(reference_scene) || (θ = R.(eltype(first(group).y).(θ)))
        reference_designs = IJac.window_designs(base,ids,CPU(),1:b)
        reference_design = IJac.group_design(reference_designs,base,CPU();affine_offset=affine)
        D = reference_design(zeros(R,n,p+affine,b),θ)
        # Least-squares coefficients make the contracted derivatives realistic.
        c = reduce(hcat,map(1:b) do k
            mask = IJac.valid_channel.(args.y[:,k],args.noise[:,k])
            target = args.y[mask,k] .- (affine ? D[mask,p+1,k] : zero(args.y[mask,k]))
            D[mask,1:p,k] \ target
        end)
        # The tested Jacobian, in the scene's precision on `backend`.
        T = eltype(first(group).y)
        put(x) = IJac.to_backend(backend,T.(x))
        designs = IJac.window_designs(group,ids,backend,1:b)
        design! = IJac.group_design(designs,group,backend;affine_offset=affine)
        jacobian! = IJac.group_jacobian(designs,group,ids,backend;affine_offset=affine)
        expected = Array(design!(put(zeros(T,n,p+affine,b)),put(θ)))
        Dj, G = put(zeros(T,n,p+affine,b)), put(zeros(T,n,q,b))
        jacobian!(Dj,G,put(θ),put(c))
        @test isequal(Array(Dj),expected)
        Ga = Array(G)
        Gr = if isnothing(reference_scene)
            fraction = iszero(offset) ? KINK_REFERENCE_STEP_FRACTION : REFERENCE_STEP_FRACTION
            reference_jacobian(reference_design,zeros(R,n,p+affine,b),θ,c,fraction .* args.steps,affine)
        else
            Gref = zeros(R,n,q,b)
            IJac.group_jacobian(reference_designs,base,ids,CPU();affine_offset=affine)(zeros(R,n,p+affine,b),Gref,θ,c)
            Gref
        end
        mask = IJac.valid_channel.(args.y,args.noise)
        for (s,id) in pairs(ids)
            ref = [Gr[i,s,k] for k in 1:b for i in 1:n if mask[i,k]]
            got = [Ga[i,s,k] for k in 1:b for i in 1:n if mask[i,k]]
            scale = maximum(abs,ref)
            errors[id] = max(get(errors,id,0.0),iszero(scale) ? maximum(abs,got) : maximum(abs,got .- ref)/scale)
        end
    end
    return errors
end

# Fixtures for every analytic derivative, as functions of the scene precision.
function analytic_jacobian_cases()
    cases = Pair{String,Function}[]
    for basis in (Legendre(),Chebyshev(),Monomial()), emission in (SurfaceSIF(),ApparentSIF())
        push!(cases,"BeforeILS $(nameof(typeof(basis))) $(nameof(typeof(emission)))" =>
                    (T -> rich_window_scene(;precision=T,basis,emission)))
    end
    push!(cases,"AfterILS" => (T -> rich_window_scene(;precision=T,placement=AfterILS())))
    push!(cases,"no emission, detector offset" =>
                (T -> rich_window_scene(;precision=T,emission=NoEmission(),offsets=(DetectorOffset(:straylight),))))
    push!(cases,"log radiance with relative SIF" => (T -> mixed_fit_scene(;precision=T)[1:2]))
    push!(cases,"AfterILS shift and log water" => (T -> ((r,s) = stacked_scenes(;precision=T); (r,first(s)))))
    push!(cases,"reflector, potassium width, solar velocity" =>
                (T -> ((r,s) = effective_surface_scenes(;precision=T); (r,first(s)))))
    push!(cases,"profile modes and log scale" => (T -> ((;recipe,scene) = profile_mode_problem(;precision=T); (recipe,scene))))
    push!(cases,"archived OCO subcolumns" => (T -> ((;model,scene) = archived_subcolumn_problem(;precision=T); (model,scene))))
    push!(cases,"state kind defined outside IMAPDOAS" =>
                (T -> rich_window_scene(;precision=T,extra=(State(:inert,InertKind();prior=GaussianPrior(0.,1.)),))))
    return cases
end

function check_analytic_jacobians(backend=CPU(); precision=Float64, rtol=ANALYTIC_JACOBIAN_RTOL,
                                  schemes=(CatmullRomInterpolant(),LinearInterpolant()))
    cases = analytic_jacobian_cases()
    # These fixtures start on kinks: the shift prior puts every sample on a gas
    # node, and the effective O₂ path prior sits on the Met surface edge. The
    # analytic slope there is the symmetric one that central differences see.
    kinks = ["AfterILS shift and log water","reflector, potassium width, solar velocity"]
    for (name,make) in cases, offset in (STATE_OFFSET_FRACTION,0.0), scheme in schemes
        offset == 0 && !(name in kinks) && continue
        @testset "$name, $(IJac.interpolation_name(scheme))$(offset == 0 ? " on kinks" : "")" begin
            recipe, scene = make(precision)
            kinds = Dict(s.id => s.kind for s in recipe.states)
            checked = 0
            function check(errors,selected)
                for (id,error) in errors
                    selected(kinds[id]) || continue
                    checked += 1
                    @test error <= rtol || (@info "analytic Jacobian" name scheme id error; false)
                end
            end
            if precision === Float64
                # Exact derivatives of the forward model of `scheme`; the wavelength
                # slopes of a linear interpolant against its box-smoothed model.
                reference = slope_reference(scheme)
                check(analytic_jacobian_errors(recipe,scene;backend,offset,interpolant=scheme),
                      reference === scheme ? Returns(true) : !wavelength_state)
                reference === scheme || !any(wavelength_state,values(kinds)) ||
                    check(analytic_jacobian_errors(recipe,scene;backend,offset,interpolant=reference),wavelength_state)
            else
                check(analytic_jacobian_errors(recipe,scene;backend,reference_scene=last(make(Float64)),offset,interpolant=scheme),
                      Returns(true))
            end
            @test checked == length(recipe.states)
        end
    end
end

# Columns at a retrieved, off-node state: exact against sixth-order
# differences in Float64, and on `backend` in `precision` against the CPU
# Float64 analytic Jacobian.
function check_retrieved_jacobians(backend=CPU(); precision=Float64, rtol=ANALYTIC_JACOBIAN_RTOL,
                                   schemes=(CatmullRomInterpolant(),LinearInterpolant()))
    for scheme in schemes
        @testset "retrieved state, $(IJac.interpolation_name(scheme))" begin
            recipe, scene64 = rich_window_scene(;interpolant=scheme)
            fit = only(only(retrieve(recipe,scene64)).fits)
            @test fit.status === :converged
            p = count(n -> startswith(n,"rich."),fit.names)
            state = reshape(fit.state[p+1:end],:,1)
            kinds = Dict(s.id => s.kind for s in recipe.states)
            errors = if precision === Float64
                exact = analytic_jacobian_errors(recipe,scene64;state,interpolant=scheme)
                reference = slope_reference(scheme)
                reference === scheme ? exact :
                    merge(filter(e -> !wavelength_state(kinds[first(e)]),exact),
                          filter(e -> wavelength_state(kinds[first(e)]),analytic_jacobian_errors(recipe,scene64;state,interpolant=reference)))
            else
                _, scene = rich_window_scene(;precision,interpolant=scheme)
                analytic_jacobian_errors(recipe,scene;backend,reference_scene=scene64,state,interpolant=scheme)
            end
            @test length(errors) == length(recipe.states)
            for (id,error) in errors
                @test error <= rtol || (@info "analytic Jacobian at the retrieved state" scheme id error; false)
            end
        end
    end
end

# A scheme defined outside IMAPDOAS with its own preparation step runs through
# a CPU retrieval, with analytic and finite-difference Jacobians.
function check_external_interpolant()
    scheme = NaturalCubicSpline()
    recipe, scene = rich_window_scene(;interpolant=scheme)
    @test recipe.spectral_interpolant === scheme
    @test only(only(scene.groups)).interpolant === scheme
    errors = analytic_jacobian_errors(recipe,scene)
    @test length(errors) == length(recipe.states) && all(<=(ANALYTIC_JACOBIAN_RTOL),values(errors))
    analytic = only(only(retrieve(recipe,scene)).fits)
    difference = only(only(retrieve(rich_window_scene(;interpolant=scheme,jacobian=FiniteDifferenceJacobian())...)).fits)
    @test analytic.status === difference.status === :converged
    σ = sqrt.(diag(difference.covariance))
    @test maximum(abs.(analytic.state .- difference.state) ./ σ) <= ANALYTIC_FIT_TOLERANCE
    # A tabulated SIF shape keeps the scheme's own prepared form (here values
    # and curvatures) and passes through its samples.
    offsets, samples = collect(EXTERNAL_SHAPE_OFFSETS), collect(EXTERNAL_SHAPE_VALUES)
    shape = IJac.TabulatedFluorescenceShape(offsets,samples,scheme,EXTERNAL_SHAPE_CENTER)
    @test shape.prepared isa NamedTuple
    @test all(isapprox(IJac.shape_value(shape,EXTERNAL_SHAPE_CENTER + o),v;rtol=EXTERNAL_SHAPE_RTOL) for (o,v) in zip(offsets,samples))
    check_external_scheme_product(scheme)
end

# A product written with an external scheme records only its name: the reader
# takes the scheme and rebuilds the tabulated SIF shape from the stored samples,
# and without it, or with another scheme, names the recorded one.
function check_external_scheme_product(scheme)
    recipe, scene = dense_covariance_mixed_fixture(;transform=r -> with_spectral_interpolant(r,scheme))
    @test recipe.spectral_interpolant === scheme
    fits = only(retrieve(recipe,scene)).fits
    @test only(fits).status === :converged
    check_product_round_trip(recipe,scene,fits;spectral_interpolant=scheme)
    mktempdir() do dir
        path = joinpath(dir,"fit.h5")
        group = only(scene.groups)
        h5open(path,"w") do f
            HDF5.attributes(f)["spectral_interpolation"] = IJac.interpolation_name(scheme)
            IJac.write_continuum_windows(f,recipe)
            g = create_group(f,"soundings/1/a+b/1")
            IJac.write_result(g,only(fits))
            IJac.write_fit_continuum(g,group)
        end
        h5open(path) do f
            g = f["soundings/1/a+b/1"]
            @test_throws "NaturalCubicSpline" continuum_model(g,"b")
            @test_throws "does not match" continuum_model(g,"b";spectral_interpolant=LinearInterpolant())
            # The log-radiance window has no tabulated shape and needs no scheme.
            @test continuum_model(g,"a").fluorescence isa IJac.RelativeFluorescence
        end
    end
end
# The same recipe with another spectral interpolation scheme.
with_spectral_interpolant(r,scheme) = IMAPDOAS.with_fields(r;spectral_interpolant=scheme)
const EXTERNAL_SHAPE_OFFSETS = -1.0:0.5:1.0
const EXTERNAL_SHAPE_VALUES = (0.8,0.9,1.0,1.2,1.1)
const EXTERNAL_SHAPE_CENTER = 758.0
const EXTERNAL_SHAPE_RTOL = 1e-12

# The stacked design of independently prepared soundings, with padded grids
# and per-sounding layers, against each sounding's own analytic Jacobian: a
# shift and log water on padded grids, and a reflector with potassium width and
# solar velocity on 3-D layer depths, with each scheme, including the test
# spline, whose device preparation needs no change to IMAPDOAS.
const STACKED_JACOBIAN_FIXTURES = ((stacked_scenes,(1,2,3,6)),(effective_surface_scenes,(1,2,3)))
function check_stacked_jacobian(backend; precision=Float64, rtol=precision === Float64 ? ANALYTIC_JACOBIAN_RTOL : FLOAT32_JACOBIAN_RTOL,
                                schemes=(CatmullRomInterpolant(),LinearInterpolant(),NaturalCubicSpline()))
    for (make,keep) in STACKED_JACOBIAN_FIXTURES, scheme in schemes
        recipe, scenes = make(;precision)
        _, scenes64 = make()
        groups = [with_interpolant(only(scenes[k].groups),scheme) for k in keep]
        groups64 = [with_interpolant(only(scenes64[k].groups),scheme) for k in keep]
        args = [IJac.group_inputs(g,scenes64[k],IJac.walk_history(Float64);acceptance=IJac.DEFAULT_FIT_ACCEPTANCE) for (g,k) in zip(groups64,keep)]
        ids = String[s.id for s in first(args).states]
        n, p, q, b = size(first(args).y,1), length(first(args).linear), length(ids), length(keep)
        affine = any(IJac.requires_affine,first(groups))
        θ = reduce(hcat,[clamp.(a.initial .+ STATE_OFFSET_FRACTION .* a.steps,a.lo,a.hi) for a in args])
        precision === Float64 || (θ = Float64.(precision.(θ)))
        c = repeat(range(0.85,0.01;length=p),1,b) .+ 0.01 .* (1:b)'
        reference = zeros(n,q,b)
        for k in 1:b
            designs = IJac.window_designs(groups64[k],ids,CPU(),1:1)
            G = zeros(n,q,1)
            IJac.group_jacobian(designs,groups64[k],ids,CPU();affine_offset=affine)(zeros(n,p+affine,1),G,θ[:,k:k],c[:,k:k])
            reference[:,:,k] = G[:,:,1]
        end
        T = precision
        put(x) = IJac.to_backend(backend,T.(x))
        designs = (IJac.stacked_window_design([only(g) for g in groups],ids,backend,IJac.design_response(backend,only(first(groups)))),)
        G = put(zeros(n,q,b))
        IJac.group_jacobian(designs,first(groups),ids,backend;affine_offset=affine)(put(zeros(n,p+affine,b)),G,put(θ),put(c))
        G = Array(G)
        @testset "stacked $(nameof(make)), $(IJac.interpolation_name(scheme))" begin
            for s in 1:q, k in 1:b
                @test maximum(abs,G[:,s,k] .- reference[:,s,k]) <= rtol*maximum(abs,reference[:,s,k])
            end
        end
    end
end

# Analytic and finite-difference Jacobians reach the same Float64 solution, and
# Float32 analytic fits the Float64 one. On CPU, Gauss–Newton without
# safeguards uses the dense per-sounding solver.
function check_analytic_fits(backend)
    for (name,make) in ("BeforeILS" => ((j,T) -> rich_window_scene(;jacobian=j,precision=T)),
                        "AfterILS" => ((j,T) -> rich_window_scene(;jacobian=j,precision=T,placement=AfterILS())),
                        "dense solver" => ((j,T) -> rich_window_scene(;jacobian=j,precision=T,solver=OE.GaussNewton)),
                        "dense solver, masked channels" =>
                            ((j,T) -> rich_window_scene(;jacobian=j,precision=T,solver=OE.GaussNewton,masked=MASKED_CHANNELS)))
        @testset "$name" begin
            analytic = only(only(retrieve(make(AnalyticJacobian(),Float64)...;backend)).fits)
            difference = only(only(retrieve(make(FiniteDifferenceJacobian(),Float64)...;backend)).fits)
            single = only(only(retrieve(make(AnalyticJacobian(),Float32)...;backend)).fits)
            @test analytic.status === difference.status === :converged
            σ = sqrt.(max.(0,diag(difference.covariance)))
            @test maximum(abs.(analytic.state .- difference.state) ./ σ) <= ANALYTIC_FIT_TOLERANCE
            # Float32 resolves a solar stretch near one only to about 6e-8 (see the
            # performance guide). The plain Gauss-Newton fit follows that rounding
            # without a safeguard and may wander to the iteration limit, as Float32
            # finite differences do, so only the safeguarded fits are compared.
            if !startswith(name,"dense solver")
                @test single.status === :converged
                kept = findall(!=("stretch"),analytic.names)
                @test maximum(abs.(single.state[kept] .- analytic.state[kept]) ./ σ[kept]) <= FLOAT32_FIT_TOLERANCE
            end
        end
    end
end

# The slope of the linear interpolant smoothed over one node spacing: bracket
# slopes at bracket centres, the mean of both neighbours on a node, half the
# end slope on an end node, zero half a spacing beyond the grid, and on a
# uniform grid the central difference of the interpolant over one spacing.
function check_interpolant_slope()
    scheme = LinearInterpolant()
    for T in (Float64,Float32)
        h = T(0.5)
        grid = T.(-1:0.5:1)
        values = T[0,1,3,6,10]
        bracketed(x) = IJac.bracket(grid,x)
        slope(x) = ((k,f) = bracketed(x); IJac.interpolant_slope(scheme,grid,values,k,f,x,1))
        value(x) = ((k,f) = bracketed(x); IJac.interpolant_value(scheme,grid,values,k,f,1))
        @test slope(T(-0.75)) == 2 && slope(T(0.25)) == 6       # bracket centres
        @test slope(T(0)) == 5                                   # interior node: mean of 4 and 6
        @test slope(T(-0.375)) == T(3.5)                         # a quarter bracket from the node
        @test slope(grid[1]) == 1 && slope(grid[end]) == 4       # end nodes
        @test slope(T(-1.25)) == 0 && slope(T(1.25)) == 0        # half a spacing beyond the grid
        @test slope(T(-1.1)) ≈ T(0.6)                            # within half a spacing beyond
        @test slope(prevfloat(T(0))) ≈ 5 && slope(nextfloat(T(0))) ≈ 5   # continuous across a node
        for x in range(T(-1.4),T(1.4);length=57)
            @test slope(x) ≈ (value(x+h/2)-value(x-h/2))/h atol=SMOOTHED_SLOPE_ULPS*eps(maximum(values))/h
        end
    end
    # Catmull–Rom passes through the nodes, reproduces a quadratic on interior
    # brackets, and its slope is the derivative of its value, continuous across
    # nodes and zero beyond the grid, where the value is held.
    # The same holds on a nonuniform grid, with spacings varying by a factor of
    # two, because the tangents are those of the parabola through three nodes.
    cubic = CatmullRomInterpolant()
    for T in (Float64,Float32), grid in (T.(-1:0.25:1),T.([-1,-0.8,-0.7,-0.45,-0.3,0,0.2,0.3,0.55,0.75,1]))
        values = grid.^2
        value(x) = ((k,f) = IJac.bracket(grid,x); IJac.interpolant_value(cubic,grid,values,k,f,1))
        slope(x) = ((k,f) = IJac.bracket(grid,x); IJac.interpolant_slope(cubic,grid,values,k,f,x,1))
        @test all(value(x) == x^2 for x in grid)
        for x in range(grid[2],grid[end-1];length=31)
            @test value(x) ≈ x^2 atol=CUBIC_VALUE_ULPS*eps(T)
            @test slope(x) ≈ 2x atol=CUBIC_SLOPE_ULPS*eps(T)
        end
        for x in grid[2:end-1]
            @test slope(prevfloat(x)) ≈ 2x atol=CUBIC_SLOPE_ULPS*eps(T)
            @test slope(nextfloat(x)) ≈ 2x atol=CUBIC_SLOPE_ULPS*eps(T)
        end
        @test slope(T(-1.1)) == 0 && slope(T(1.1)) == 0 && value(T(1.1)) == 1
    end
end

function check_jacobian_selection()
    recipe, _ = rich_window_scene()
    @test recipe.nonlinear_jacobian === AnalyticJacobian() && IJac.nonlinear_jacobian(recipe) === AnalyticJacobian()
    @test isempty(IJac.analytic_jacobian_gaps(recipe))
    forced, _ = rich_window_scene(;jacobian=FiniteDifferenceJacobian())
    @test IJac.nonlinear_jacobian(forced) === FiniteDifferenceJacobian()
    @test_throws TypeError rich_window_scene(;jacobian=:symbolic)
    table = Dict("recipe_version"=>1,"solver"=>Dict("jacobian"=>"finite_difference"),
        "windows"=>Dict("a"=>Dict("range_nm"=>[758.,759.],"states"=>["o2"])),
        "states"=>Dict("o2"=>Dict("kind"=>"scale","species"=>"O2","mean"=>1.,"sigma"=>1.)))
    @test Recipe(table).nonlinear_jacobian === FiniteDifferenceJacobian()
    @test Recipe(merge(table,Dict("solver"=>Dict()))).nonlinear_jacobian === AnalyticJacobian()
    @test_throws ArgumentError Recipe(merge(table,Dict("solver"=>Dict("jacobian"=>"automatic"))))
    # The interpolation scheme is chosen by name once, at parsing, and kept as a type parameter.
    @test Recipe(table).spectral_interpolant === CatmullRomInterpolant()
    linear = Recipe(merge(table,Dict("spectral_interpolation"=>"linear")))
    @test linear.spectral_interpolant === LinearInterpolant() && isconcretetype(typeof(linear))
    @test fieldtype(typeof(linear),:spectral_interpolant) === LinearInterpolant
    @test fieldtype(typeof(linear),:nonlinear_jacobian) === FiniteDifferenceJacobian
    @test_throws ArgumentError Recipe(merge(table,Dict("spectral_interpolation"=>"cubic_spline")))
    # The ABSCO lookup stencil is a separate typed choice, Catmull–Rom by default.
    AAm = IJac.AA
    @test Recipe(table).absco_interpolation === AAm.CatmullRomSpectralInterpolation()
    absco_linear = Recipe(merge(table,Dict("absco_interpolation"=>"linear")))
    @test absco_linear.absco_interpolation === AAm.LinearSpectralInterpolation() && isconcretetype(typeof(absco_linear))
    @test fieldtype(typeof(absco_linear),:absco_interpolation) === AAm.LinearSpectralInterpolation
    @test absco_linear.spectral_interpolant === CatmullRomInterpolant()
    @test_throws ArgumentError Recipe(merge(table,Dict("absco_interpolation"=>"cubic")))
    @test IJac.absco_interpolation_name(absco_linear.absco_interpolation) == "linear"
    # Rebuilding a recipe from its type keeps every policy the type names; the
    # acceptance parameters are passed, so a shorter rebuild is refused.
    policies = Recipe(merge(table,Dict("absco_interpolation"=>"linear","spectral_interpolation"=>"linear",
                                       "solver"=>Dict("jacobian"=>"finite_difference","acceptance"=>"decrement_bounded","acceptance_decrement_bound"=>0.2))))
    R = typeof(policies)
    fields = (policies.windows,policies.states,policies.algorithm,policies.spectroscopy,policies.solar,policies.detection)
    rebuilt = R(fields...,nothing,policies.acceptance)
    @test typeof(rebuilt) === R
    @test rebuilt.absco_interpolation === AAm.LinearSpectralInterpolation()
    @test rebuilt.spectral_interpolant === LinearInterpolant()
    @test rebuilt.nonlinear_jacobian === policies.nonlinear_jacobian === FiniteDifferenceJacobian()
    @test rebuilt.acceptance === policies.acceptance && rebuilt.acceptance.policy.bound == 0.2
    @test rebuilt.states === policies.states
    @test_throws ArgumentError R(fields...)
    @test_throws ArgumentError R(fields...,nothing)
    # A state kind or transport without an analytic derivative makes the whole
    # recipe fit with finite differences and names the reason.
    extension = (; nonlinear_jacobian=AnalyticJacobian(), radiative_transfer=NonScattering(),
                   states=[(;id="tilt",kind=UndifferentiatedKind()),(;id="o2",kind=GasScale())])
    @test !IJac.analytic_derivative(UndifferentiatedKind())
    @test IJac.analytic_jacobian_gaps(extension) == ["state tilt (UndifferentiatedKind)"]
    @test IJac.nonlinear_jacobian(extension) === FiniteDifferenceJacobian()
    @test IJac.nonlinear_jacobian(merge(extension,(;states=extension.states[2:2]))) === AnalyticJacobian()
    # A state kind defined outside IMAPDOAS joins the analytic Jacobian with
    # its own term, without changes to the kernel.
    @test IJac.analytic_derivative(InertKind())
    inert, _ = rich_window_scene(;extra=(State(:inert,InertKind();prior=GaussianPrior(0.,1.)),))
    @test IJac.nonlinear_jacobian(inert) === AnalyticJacobian()
    tilted, _ = rich_window_scene(;extra=(State(:tilt,UndifferentiatedKind();prior=GaussianPrior(0.,1.)),))
    @test IJac.nonlinear_jacobian(tilted) === FiniteDifferenceJacobian()
    @test occursin("Nonlinear Jacobian: analytic\n",sprint(inspect,recipe))
    @test occursin("Nonlinear Jacobian: finite_difference (requested analytic; no analytic derivative for state tilt (UndifferentiatedKind))",
                   sprint(inspect,tilted))
    # A recipe resolved to the analytic Jacobian never falls back for one group.
    _, scene = rich_window_scene()
    @test IJac.use_analytic(AnalyticJacobian(),only(scene.groups)) && !IJac.use_analytic(FiniteDifferenceJacobian(),only(scene.groups))
end

# Products record the requested and the used Jacobian, and why a recipe that
# requested the analytic one fell back to finite differences.
function check_jacobian_products()
    tilt = State(:tilt,UndifferentiatedKind();prior=GaussianPrior(0.,1.))
    reason = "no analytic derivative for state tilt (UndifferentiatedKind)"
    for (options,requested,used,why,scheme) in (((;),"analytic","analytic",nothing,"catmull_rom"),
                                         ((;extra=(tilt,)),"analytic","finite_difference",reason,"catmull_rom"),
                                         ((;jacobian=FiniteDifferenceJacobian()),"finite_difference","finite_difference",nothing,"catmull_rom"),
                                         # A scheme defined outside IMAPDOAS is named by its type.
                                         ((;interpolant=NaturalCubicSpline()),"analytic","analytic",nothing,"NaturalCubicSpline"))
        recipe, input = rich_window_input(;options...)
        mktempdir() do dir
            path = joinpath(dir,"rich.h5")
            h5open(path,"w") do file
                group = create_group(file,"windows/rich")
                for (name,value) in input
                    group[name] = value
                end
            end
            h5open(run_retrieval(Run(recipe;scene=path,output=joinpath(dir,"fit.h5")))) do file
                a = attributes(file)
                @test read(a["nonlinear_jacobian_requested"]) == requested
                @test read(a["nonlinear_jacobian"]) == used
                @test haskey(a,"nonlinear_jacobian_finite_difference_reason") == !isnothing(why)
                isnothing(why) || @test read(a["nonlinear_jacobian_finite_difference_reason"]) == why
                @test read(a["spectral_interpolation"]) == scheme
            end
        end
    end
end
