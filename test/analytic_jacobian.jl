# Analytic nonlinear Jacobians against sixth-order central differences of the
# same design, for every state kind with an analytic derivative.
using IMAPDOAS, LinearAlgebra, Test, HDF5
import OptimalEstimationRetrievals as OE
const IJac = IMAPDOAS
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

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

"""Scheme whose forward model has the exact derivative used for wavelength states of `scheme`."""
slope_reference(scheme) = scheme
slope_reference(::LinearInterpolant) = BoxSmoothedLinear()

"""The same prepared windows, evaluated with interpolation scheme `scheme`."""
with_interpolant(group,::Nothing) = group
with_interpolant(group,scheme) = map(w -> (; w..., interpolant=scheme),group)

"""Whether a state moves the sample wavelengths, so its derivative uses the smoothed slopes."""
wavelength_state(kind) = kind isa Union{Shift,WavelengthCalibration,IJac.SolarWavelengthState}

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

# Fixtures for every analytic derivative, as functions of the scene precision:
# each state kind, emission, placement and fit space once, and each continuum
# basis. Before the ILS the continuum is evaluated at the shifted and
# calibrated wavelengths, so its derivative enters the wavelength columns.
function analytic_jacobian_cases()
    cases = Pair{String,Function}[]
    for (basis,emission) in ((Legendre(),SurfaceSIF()),(Legendre(),ApparentSIF()),
                             (Chebyshev(),SurfaceSIF()),(Monomial(),ApparentSIF()))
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

@testset "Analytic nonlinear Jacobians" begin
    check_interpolant_slope()
    check_analytic_jacobians()
    extended_tests(() -> check_analytic_jacobians(;precision=Float32,rtol=FLOAT32_JACOBIAN_RTOL))
    check_retrieved_jacobians()
    extended_tests(() -> check_retrieved_jacobians(;precision=Float32,rtol=FLOAT32_JACOBIAN_RTOL))
    check_stacked_jacobian(CPU())
    check_stacked_jacobian(CPU();precision=Float32)
end
