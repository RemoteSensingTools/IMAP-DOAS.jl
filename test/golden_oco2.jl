# The bundled OCO-2 golden soundings: raw apparent SIF and every fitted state,
# covariance and spectrum against the recorded reference fits, with the
# original solver (finite-difference Jacobians, linear interpolation) and the
# default one (analytic Jacobians, Catmull–Rom), and the shift walk between
# frames. These protect the results of real measurements.
using IMAPDOAS, LinearAlgebra, Test
using TOML: parsefile
include(joinpath(@__DIR__,"..","examples","oco2","compare_golden.jl"))
# The golden reference is the original solver: finite-difference Jacobians and
# linear spectral interpolation.
function golden_recipe(path;jacobian="finite_difference",interpolation="linear")
    science = parsefile(path)
    get!(science,"solver",Dict{String,Any}())["jacobian"] = jacobian
    science["spectral_interpolation"] = interpolation
    return Recipe(science;directory=dirname(path))
end
# Golden products keep the spectra, averaging kernels and prior trace the comparisons read.
const GOLDEN_FORMAT = IMAPDOAS.RetrievalIO.CDF5()
golden_run(recipe,ref,output) = IMAPDOAS.with_fields(Run(recipe,ref.recipe_path,ref.scene,output,CPU(),Float64);
                                                    product=ColumnarOutput(GOLDEN_FORMAT,AllSpectra();omit=()))
"""The fits of every row of a golden product, by window."""
golden_fits(product) = Dict(w => read_fit(GOLDEN_FORMAT,product,collect(eachindex(
    IMAPDOAS.RetrievalIO.read_variable(GOLDEN_FORMAT,product,"sounding_id"))),w) for w in ("w758","w770"))
# Product attributes of a golden run: the solver choices, and a converged
# criterion of the resolution stopping rule for every fit.
const GOLDEN_STOP_CRITERIA = ("step_tolerance","cost_resolution","stationary_without_descent","exact_linear")
function check_golden_attributes(product,jacobian,interpolation)
    a = IMAPDOAS.RetrievalIO.read_attributes(GOLDEN_FORMAT,product)
    @test a["nonlinear_jacobian_requested"] == a["nonlinear_jacobian"] == jacobian
    @test !haskey(a,"nonlinear_jacobian_finite_difference_reason")
    @test a["spectral_interpolation"] == interpolation
    @test a["absco_interpolation"] == "catmull_rom"
    for fits in values(golden_fits(product)), fit in fits
        @test fit.status == "converged"
        @test fit.stop_criterion in GOLDEN_STOP_CRITERIA
    end
end
@testset "OCO-2 raw golden spectra and retrievals" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    mktempdir() do dir
        run = golden_run(golden_recipe(ref.recipe_path),ref,joinpath(dir,"sif.nc"))
        product = run_retrieval(run)
        @test OCO2GoldenCheck.compare_golden(ref.scene,product) === nothing
        check_golden_attributes(product,"finite_difference","linear")
        first_shift = explain_prior(GOLDEN_FORMAT,run.output,"shift758";sounding_index=1)
        second_shift = explain_prior(GOLDEN_FORMAT,run.output,"shift758";sounding_index=2)
        @test isnothing(first_shift.center) && isinf(first_shift.sigma)
        @test second_shift.sequence_status == "previous_accepted"
        @test second_shift.initial_source == "previous_posterior"
        @test second_shift.previous_sounding_id == first_shift.sounding_id
        @test second_shift.center ≈ first_shift.fitted
        # The product stores the posterior sigma in Float32.
        @test second_shift.sigma ≈ hypot(first_shift.posterior_sigma,0.2) rtol=eps(Float32)
    end
end

# Measured differences of analytic fits from the finite-difference, linear
# reference, with a margin of about 1.3–1.5. The linear analytic Jacobian uses
# the smoothed wavelength slope: shift770 moves by 0.032σ, the 770 nm
# covariance by 0.057. Catmull–Rom interpolation also changes the forward
# model. Linear interpolation of the fixture's optical depths adds absorption at
# line cores, so the 770 nm reflector pressure moves by up to 0.64σ (measured),
# with its forward-model initialization (0.62σ); every other state moves by at
# most 0.038σ, and the fitted radiance by 0.018 noise RMS.
const ANALYTIC_LINEAR_GOLDEN_TOLERANCES = Dict("state_posterior_sigma"=>0.05,"covariance_posterior_sigma_product"=>0.08,
    "fitted_radiance_noise_rms"=>0.006,"historical_fitted_radiance_noise_rms"=>0.006,"prior_and_initial_posterior_sigma"=>0.025)
const CATMULL_ROM_GOLDEN_TOLERANCES = Dict("state_posterior_sigma"=>0.055,
    "state_posterior_sigma_by_state"=>Dict("pressure770"=>0.85),"gas_initial_posterior_sigma"=>0.85,
    "covariance_posterior_sigma_product"=>0.1,"fitted_radiance_noise_rms"=>0.025,"historical_fitted_radiance_noise_rms"=>0.025,
    "historical_relative_sif_absolute"=>1.5e-4,"reduced_chi_squared_absolute"=>0.02,"prior_and_initial_posterior_sigma"=>0.03)
# Analytic against finite-difference Catmull–Rom fits of the same forward model:
# 0.0019σ measured.
const CATMULL_ROM_JACOBIAN_STATE_TOLERANCE = 0.003

# Largest state difference of two golden products, in posterior σ of `reference`.
function golden_state_difference(reference,result)
    a, b = golden_fits(reference), golden_fits(result)
    return maximum(maximum(abs.(y.state .- x.state) ./ x.posterior_sigma) for w in keys(a) for (x,y) in zip(a[w],b[w]))
end

@testset "OCO-2 golden retrievals with analytic Jacobians" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    mktempdir() do dir
        fit(jacobian,interpolation) = run_retrieval(golden_run(golden_recipe(ref.recipe_path;jacobian,interpolation),ref,
                                                               joinpath(dir,"$jacobian-$interpolation.nc")))
        linear = fit("analytic","linear")
        @test OCO2GoldenCheck.compare_golden(ref.scene,linear;tolerances=ANALYTIC_LINEAR_GOLDEN_TOLERANCES) === nothing
        cubic = fit("analytic","catmull_rom")
        @test OCO2GoldenCheck.compare_golden(ref.scene,cubic;tolerances=CATMULL_ROM_GOLDEN_TOLERANCES) === nothing
        @test golden_state_difference(fit("finite_difference","catmull_rom"),cubic) <= CATMULL_ROM_JACOBIAN_STATE_TOLERANCE
        # The default solver against its recorded CPU Float64 fits, within the
        # tolerances recorded with them.
        @test isfinite(OCO2GoldenCheck.compare_reference(cubic))
        for (path,interpolation) in ((linear,"linear"),(cubic,"catmull_rom"))
            check_golden_attributes(path,"analytic",interpolation)
        end
    end
end
