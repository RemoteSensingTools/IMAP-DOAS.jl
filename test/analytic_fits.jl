# Analytic and finite-difference Jacobians reach the same fit, with the
# safeguarded batched solver and with the dense per-sounding solver, and a
# Float32 analytic fit the Float64 one. An interpolation scheme defined outside
# IMAPDOAS runs through retrieval and products; its analytic Jacobian is
# checked in analytic_jacobian.jl.
using IMAPDOAS, LinearAlgebra, Test, HDF5
import OptimalEstimationRetrievals as OE
const IJac = IMAPDOAS
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

"""
Largest state difference, in posterior σ, between analytic and finite-difference
Float64 fits. The analytic wavelength slopes are smoothed over one node spacing
(`interpolant_slope`), so the two Jacobians reach slightly different fixed points.
"""
const ANALYTIC_FIT_TOLERANCE = 0.01
"""Detector channels without a measurement in the masked dense-solver fit."""
const MASKED_CHANNELS = (3,4,17)
# FLOAT32_FIT_TOLERANCE (fixtures.jl) bounds the Float32 fit. Float32
# resolves the working-precision solar stretch only to about 0.3σ, which
# moves the correlated calibration, SIF and water states by about 0.02σ;
# Float32 finite differences move them alike.

# Analytic and finite-difference Jacobians reach the same Float64 solution:
# with the safeguarded batched solver, and on CPU with Gauss–Newton without
# safeguards, which uses the dense per-sounding solver, here with masked channels.
function check_analytic_fits(backend)
    for (name,make) in ("BeforeILS" => (j -> rich_window_scene(;jacobian=j)),
                        "dense solver, masked channels" =>
                            (j -> rich_window_scene(;jacobian=j,solver=OE.GaussNewton,masked=MASKED_CHANNELS)))
        @testset "$name" begin
            analytic = only(only(retrieve(make(AnalyticJacobian())...;backend)).fits)
            difference = only(only(retrieve(make(FiniteDifferenceJacobian())...;backend)).fits)
            @test analytic.status === difference.status === :converged
            σ = sqrt.(max.(0,diag(difference.covariance)))
            @test maximum(abs.(analytic.state .- difference.state) ./ σ) <= ANALYTIC_FIT_TOLERANCE
        end
    end
end

# A Float32 analytic fit reaches the Float64 one with the safeguarded solver.
# test/cuda.jl runs this check on the device; on the CPU, frozen_numbers.jl
# compares the Float32 and Float64 fits of the rich window. Float32 resolves a
# solar stretch near one only to about 6e-8 (see the performance guide). The
# plain Gauss-Newton fit follows that rounding without a safeguard and may
# wander to the iteration limit, as Float32 finite differences do, so only
# the safeguarded fits are compared.
function check_float32_fit(backend)
    @testset "Float32 analytic fit" begin
        analytic = only(only(retrieve(rich_window_scene()...;backend)).fits)
        difference = only(only(retrieve(rich_window_scene(;jacobian=FiniteDifferenceJacobian())...;backend)).fits)
        single = only(only(retrieve(rich_window_scene(;precision=Float32)...;backend)).fits)
        σ = sqrt.(max.(0,diag(difference.covariance)))
        @test single.status === :converged
        kept = findall(!=("stretch"),analytic.names)
        @test maximum(abs.(single.state[kept] .- analytic.state[kept]) ./ σ[kept]) <= FLOAT32_FIT_TOLERANCE
    end
end

# A scheme defined outside IMAPDOAS with its own preparation step: a tabulated
# SIF shape keeps the scheme's own prepared form (here values and curvatures)
# and passes through its samples, and a retrieval with it writes a product.
function check_external_interpolant()
    scheme = NaturalCubicSpline()
    offsets, samples = collect(EXTERNAL_SHAPE_OFFSETS), collect(EXTERNAL_SHAPE_VALUES)
    shape = IJac.TabulatedFluorescenceShape(offsets,samples,scheme,EXTERNAL_SHAPE_CENTER)
    @test shape.prepared isa NamedTuple
    @test all(isapprox(IJac.shape_value(shape,EXTERNAL_SHAPE_CENTER + o),v;rtol=EXTERNAL_SHAPE_RTOL) for (o,v) in zip(offsets,samples))
    check_external_scheme_product(scheme)
end

# With the external scheme, analytic and finite-difference Jacobians reach the
# same CPU fit of the rich window.
function check_external_interpolant_fits()
    scheme = NaturalCubicSpline()
    analytic = only(only(retrieve(rich_window_scene(;interpolant=scheme)...)).fits)
    difference = only(only(retrieve(rich_window_scene(;interpolant=scheme,jacobian=FiniteDifferenceJacobian())...)).fits)
    @test analytic.status === difference.status === :converged
    σ = sqrt.(diag(difference.covariance))
    @test maximum(abs.(analytic.state .- difference.state) ./ σ) <= ANALYTIC_FIT_TOLERANCE
end

# A product written by `run_retrieval` with an external scheme records only its
# name: the reader takes the scheme and rebuilds the tabulated SIF shape from
# the stored samples, and without it, or with another scheme, names the recorded one.
function check_external_scheme_product(scheme)
    recipe, inputs = dense_covariance_mixed_input(;transform=r -> with_spectral_interpolant(r,scheme))
    scene = prepare(recipe,inputs)
    @test recipe.spectral_interpolant === scheme
    @test all(w -> w.interpolant === scheme,only(scene.groups))
    fits = only(retrieve(recipe,scene)).fits
    @test only(fits).status === :converged
    check_product_round_trip(recipe,scene,fits;spectral_interpolant=scheme)
    mktempdir() do dir
        input = joinpath(dir,"scene.h5")
        h5open(input,"w") do f
            for (id,window) in inputs, (name,value) in window
                f["windows/$id/$name"] = value
            end
        end
        format = IJac.RetrievalIO.CDF5()
        # A detector-polynomial continuum is rebuilt from the stored detector samples.
        path = run_retrieval(Run(recipe;scene=input,output=joinpath(dir,"fit.nc"),product=ColumnarOutput(format,AllSpectra())))
        @test IJac.RetrievalIO.read_attributes(format,path)["spectral_interpolation"] == IJac.interpolation_name(scheme)
        @test_throws "NaturalCubicSpline" continuum_model(format,path,1,"b")
        @test_throws "does not match" continuum_model(format,path,1,"b";spectral_interpolant=LinearInterpolant())
        # The log-radiance window has no tabulated shape and needs no scheme.
        @test continuum_model(format,path,1,"a").fluorescence isa IJac.RelativeFluorescence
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
    extended_tests(check_external_interpolant_fits)
end
