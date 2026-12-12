# Analytic and finite-difference Jacobians reach the same fit, and a Float32
# analytic fit the Float64 one. An interpolation scheme defined outside
# IMAPDOAS runs through retrieval, analytic Jacobians and products. The
# reference Jacobian comes from analytic_jacobian.jl.
using IMAPDOAS, LinearAlgebra, Test, HDF5
import OptimalEstimationRetrievals as OE
const IJac = IMAPDOAS
isdefined(@__MODULE__, :stacked_scenes) || include("fixtures.jl")
isdefined(@__MODULE__, :analytic_jacobian_errors) || include(drop_testsets, "analytic_jacobian.jl")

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

@testset "Analytic and finite-difference fits" begin
    check_analytic_fits(CPU())
    check_external_interpolant()
end
