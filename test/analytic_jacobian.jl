# Analytic nonlinear Jacobians against sixth-order central differences of the
# same design, for every state kind with an analytic derivative, each fit
# space, emission, placement and continuum basis, with the recipe's
# Catmull–Rom scheme; the smoothed slopes of the linear interpolant on the
# cases that exercise them. The reference machinery (`analytic_jacobian_errors`,
# `BoxSmoothedLinear`) is in fixtures.jl.
using IMAPDOAS, LinearAlgebra, Test, HDF5
import OptimalEstimationRetrievals as OE
const IJac = IMAPDOAS
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

# Rounding allowances, in units of eps, of an interpolated quadratic and its slope.
const CUBIC_VALUE_ULPS = 4
const CUBIC_SLOPE_ULPS = 64
const SMOOTHED_SLOPE_ULPS = 8

# Fixtures for every analytic derivative, as functions of the scene precision:
# each state kind, emission, placement and fit space once, and each continuum
# basis. A fixture returns the recipe and scene, and may add the state at which
# to check (otherwise the initial state, a little off its kinks). Before the ILS the continuum is evaluated at the shifted and
# calibrated wavelengths, so its derivative enters the wavelength columns.
function analytic_jacobian_cases()
    cases = Pair{String,Function}[]
    for (basis,emission) in ((Legendre(),SurfaceSIF()),(Chebyshev(),SurfaceSIF()),(Monomial(),ApparentSIF()))
        push!(cases,"BeforeILS $(nameof(typeof(basis))) $(nameof(typeof(emission)))" =>
                    (T -> rich_window_scene(;precision=T,basis,emission)))
    end
    push!(cases,"AfterILS" => (T -> rich_window_scene(;precision=T,placement=AfterILS())))
    push!(cases,"no emission, detector offset, state kind defined outside IMAPDOAS" => (T -> extension_window_scene(;precision=T)))
    push!(cases,"log radiance with relative SIF" => (T -> mixed_fit_scene(;precision=T)[1:2]))
    push!(cases,"AfterILS shift and log water" => (T -> ((r,s) = stacked_scenes(;precision=T); (r,first(s)))))
    push!(cases,"reflector, potassium width, solar velocity" =>
                (T -> ((r,s) = effective_surface_scenes(;precision=T); (r,first(s)))))
    push!(cases,"atmospheric velocity with a separate surface column" =>
                (T -> ((r,s) = effective_surface_scenes(;precision=T,atmospheric_velocity=true); (r,first(s)))))
    push!(cases,"detector shift with a large atmospheric velocity" => (T -> large_atmospheric_velocity_scene(;precision=T)))
    push!(cases,"reflector inside the atmosphere, curved layer depths" => (T -> curved_reflector_scene(;precision=T)))
    push!(cases,"profile modes and log scale" => (T -> ((;recipe,scene) = profile_mode_problem(;precision=T); (recipe,scene))))
    push!(cases,"archived OCO subcolumns" => (T -> ((;model,scene) = archived_subcolumn_problem(;precision=T); (model,scene))))
    return cases
end

# These fixtures start on kinks: the shift prior puts every sample on a gas
# node, and the effective O₂ path prior sits on the Met surface edge. The
# analytic slope there is the symmetric one that central differences see.
const KINK_CASES = ("AfterILS shift and log water","reflector, potassium width, solar velocity")
# Each case is checked with the recipes' Catmull–Rom scheme. The linear
# interpolant's wavelength columns use slopes smoothed over one node spacing:
# they are checked on the rich window, with shift, calibration and stretch
# columns, and on the shift case, whose samples sit on gas nodes, where the
# smoothed slope is the mean of both brackets. The test spline, defined
# outside IMAPDOAS, is checked on the rich window.
const RICH_CASE = "BeforeILS Legendre SurfaceSIF"
const LINEAR_SLOPE_CASES = (RICH_CASE,"AfterILS shift and log water")
checked_with(::CatmullRomInterpolant,name,linear_cases) = true
checked_with(::LinearInterpolant,name,linear_cases) = name in linear_cases
checked_with(::NaturalCubicSpline,name,linear_cases) = name == RICH_CASE

function check_analytic_jacobians(backend=CPU(); precision=Float64, rtol=ANALYTIC_JACOBIAN_RTOL,
                                  linear_cases=LINEAR_SLOPE_CASES)
    for (name,make) in analytic_jacobian_cases(), offset in (STATE_OFFSET_FRACTION,0.0),
            scheme in (CatmullRomInterpolant(),LinearInterpolant(),NaturalCubicSpline())
        offset == 0 && !(name in KINK_CASES) && continue
        checked_with(scheme,name,linear_cases) && check_jacobian_case(name,make,scheme,offset,backend,precision,rtol)
    end
end

function check_jacobian_case(name,make,scheme,offset,backend,precision,rtol)
    @testset "$name, $(IJac.interpolation_name(scheme))$(offset == 0 ? " on kinks" : "")" begin
        recipe, scene, at... = make(precision)
        state = isempty(at) ? nothing : only(at)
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
            check(analytic_jacobian_errors(recipe,scene;backend,offset,state,interpolant=scheme),
                  reference === scheme ? Returns(true) : !wavelength_state)
            reference === scheme || !any(wavelength_state,values(kinds)) ||
                check(analytic_jacobian_errors(recipe,scene;backend,offset,state,interpolant=reference),wavelength_state)
        else
            check(analytic_jacobian_errors(recipe,scene;backend,reference_scene=make(Float64)[2],offset,state,interpolant=scheme),
                  Returns(true))
        end
        @test checked == length(recipe.states)
    end
end

# Columns at a retrieved, off-node state: exact against sixth-order
# differences in Float64, and on `backend` in `precision` against the CPU
# Float64 analytic Jacobian.
function check_retrieved_jacobians(backend=CPU(); precision=Float64, rtol=ANALYTIC_JACOBIAN_RTOL,
                                   schemes=(CatmullRomInterpolant(),))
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
# shift and log water on padded grids, with Catmull–Rom's four-node stencil
# and with the test spline, whose device preparation of per-sounding grid
# lengths needs no change to IMAPDOAS; and a reflector with potassium width
# and solar velocity on 3-D layer depths. `schemes` replaces each fixture's own.
const STACKED_JACOBIAN_FIXTURES = ((stacked_scenes,(1,2,3,6),(CatmullRomInterpolant(),NaturalCubicSpline())),
                                   (effective_surface_scenes,(1,2,3),(CatmullRomInterpolant(),)))
const STACKED_SCHEMES = (CatmullRomInterpolant(),LinearInterpolant(),NaturalCubicSpline())
function check_stacked_jacobian(backend; precision=Float64, rtol=precision === Float64 ? ANALYTIC_JACOBIAN_RTOL : FLOAT32_JACOBIAN_RTOL,
                                schemes=nothing)
    for (make,keep,own) in STACKED_JACOBIAN_FIXTURES, scheme in something(schemes,own)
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
    # The smoothed slope reads both neighbouring brackets, so interpolation
    # grids keep one node left and two right of their spectral support.
    @test IJac.stencil_reach(scheme) == (1,2)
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
    # Float32 against the Float64 analytic Jacobian, as the device suites check
    # every case, on the rich window; its Float32 preparation pads the rest-frame
    # support of the calibrated grids.
    check_jacobian_case(RICH_CASE,Dict(analytic_jacobian_cases())[RICH_CASE],CatmullRomInterpolant(),
                        STATE_OFFSET_FRACTION,CPU(),Float32,FLOAT32_JACOBIAN_RTOL)
    check_retrieved_jacobians()
    check_stacked_jacobian(CPU())
    # Every case with each scheme, Float32 against Float64 and the stacked
    # design with every scheme in both precisions.
    extended_tests() do
        every = first.(analytic_jacobian_cases())
        check_analytic_jacobians(;linear_cases=every)
        check_analytic_jacobians(;precision=Float32,rtol=FLOAT32_JACOBIAN_RTOL,linear_cases=every)
        check_retrieved_jacobians(;schemes=(CatmullRomInterpolant(),LinearInterpolant()))
        check_retrieved_jacobians(;precision=Float32,rtol=FLOAT32_JACOBIAN_RTOL,schemes=(CatmullRomInterpolant(),LinearInterpolant()))
        check_stacked_jacobian(CPU();schemes=STACKED_SCHEMES)
        check_stacked_jacobian(CPU();precision=Float32,schemes=STACKED_SCHEMES)
    end
end
