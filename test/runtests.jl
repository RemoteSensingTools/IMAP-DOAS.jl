using Test
using IMAPDOAS
using HDF5
using LinearAlgebra
using JET
using TOML: parsefile

include("test_groups.jl")

include("quality.jl")
include("source_references.jl")
include("example_recipes.jl")
include("acceptance.jl")
@testset "Fit acceptance and bound flags" begin
    check_fit_acceptance()
end
include("components.jl")
include("model.jl")
include("model_comparison.jl")
include("priors.jl")
include("physical_priors.jl")
include("scene_fields.jl")
include("sequence_priors.jl")
include("prior_audit.jl")
include("software_provenance.jl")
include("solar_stretch.jl")
include("continuum_polynomial.jl")
include("transport.jl")
include("wavelength_calibration.jl")
include("spectral_shapes.jl")
include("prepared_retrieval.jl")
include("profile_prior.jl")
@testset "Correlated profile CPU inference" begin
    (;full,g) = profile_prior_fixture()
    for precision in (Float32,Float64)
        scene = prepare(full,Dict("fts"=>g);precision)
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false retrieve(full,scene)
    end
end
include("profile_modes_physics.jl")
include("archived_oco_subcolumns.jl")
include("layer_optics.jl")
include("column_ratios.jl")
include("truth_recovery.jl")
include("continuum_model.jl")
include("effective_oxygen_pressure.jl")
include("effective_surface_emission.jl")
@testset "Effective reflected and physical surface paths" begin
    check_effective_surface_emission(CPU())
    check_effective_surface_emission(CPU();precision=Float32)
end
include("direct_sun_recovery.jl")
@testset "Independent synthetic spectra and known states" begin
    check_truth_recovery(CPU())
    check_full_state(CPU())
    check_full_state(CPU();precision=Float32)
    check_dense_covariance_mixed()
    check_continuum_model()
    check_state_kind_labels()
    check_continuum_polynomials(CPU())
    check_spectral_shapes(CPU())
    check_sif_shape_normalization()
    check_prepared_retrieval(CPU())
    check_profile_prior(CPU())
    check_profile_modes_physics(CPU())
    extended_tests(() -> check_profile_modes_physics(CPU();precision=Float32))
    check_transport(CPU())
    check_wavelength_calibration(CPU())
    extended_tests(() -> check_wavelength_calibration(CPU();precision=Float32))
    check_transport_config()
    check_wavelength_calibration_config()
    check_solar_stretch(CPU())
    extended_tests(() -> check_solar_stretch(CPU();precision=Float32))
    check_solar_stretch_config()
    check_solar_stretch(CPU();coordinate=ResidualSolarVelocity())
    extended_tests(() -> check_solar_stretch(CPU();precision=Float32,coordinate=ResidualSolarVelocity()))
    check_solar_velocity_config()
    check_direct_sun_recovery(CPU())
end
include("stacked_retrieval.jl")
@testset "Independent soundings in one batched solve" begin
    for T in (Float64,Float32)
        check_stacked_retrieval(CPU();precision=T)
        check_stacked_streaming(CPU();precision=T)
        check_first_guess(CPU();precision=T)
        groups,inputs,alg = stacked_fit_inputs(;precision=T)
        responses = IdDict{Any,Any}()
        fits = @inferred IMAPDOAS.stacked_fit(groups,inputs,alg,CPU(),responses;jacobian=AnalyticJacobian())
        @test eltype(eltype(fits)) |> isconcretetype
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false IMAPDOAS.stacked_fit(groups,inputs,alg,CPU(),responses;jacobian=AnalyticJacobian())
    end
    check_stacked_reflector(CPU())
end

include("absorption.jl")
# The provider tests define their own helpers and an `I` alias, so they run in a module.
module ProviderTests
include("providers.jl")
end
include("isotopologues.jl")
include("solar.jl")
include("historical_sif.jl")
include("analytic_jacobian.jl")
@testset "Analytic nonlinear Jacobians" begin
    check_jacobian_selection()
    check_jacobian_products()
    check_interpolant_slope()
    check_analytic_jacobians()
    extended_tests(() -> check_analytic_jacobians(;precision=Float32,rtol=FLOAT32_JACOBIAN_RTOL))
    check_retrieved_jacobians()
    extended_tests(() -> check_retrieved_jacobians(;precision=Float32,rtol=FLOAT32_JACOBIAN_RTOL))
    check_external_interpolant()
    check_analytic_fits(CPU())
    check_stacked_jacobian(CPU())
    check_stacked_jacobian(CPU();precision=Float32)
end
include("trial_design.jl")
@testset "Historical 757 nm log-radiance retrieval" begin
    check_historical_sif(CPU())
    check_historical_sif(CPU();precision=Float32)
    check_mixed_fit_spaces(CPU())
    for precision in (Float32,Float64)
        recipe,scene,a,b = mixed_fit_scene(;precision)
        fits = @inferred retrieve(recipe,scene)
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false retrieve(recipe,scene)
        fit = only(only(fits).fits)
        @test fit.status === :converged
        @test eltype(fit.state) === precision
        @test fit.iterations isa Int32
        @test fit.modeled ≈ precision.([a;b])
        @test fit.fit_noise_sigma ≈ precision.([0.001 ./ a;fill(0.001,24)])
    end
    _,scene,_,_ = mixed_fit_scene()
    group = only(scene.groups)
    history = IMAPDOAS.walk_history(Float64)
    @inferred IMAPDOAS.layout(group)
    JET.@test_opt target_modules=(IMAPDOAS,) IMAPDOAS.group_inputs(group,scene,history;acceptance=IMAPDOAS.DEFAULT_FIT_ACCEPTANCE)
    check_oxygen_line_sampling()
end
@testset "Independent log-radiance and radiance groups retain their types" begin
    for precision in (Float32,Float64)
        recipe,scene,_,_ = mixed_fit_scene(;precision,independent=true)
        groups = scene.groups
        @test groups isa AbstractVector && length(groups) == 2
        @test isequal(groups[[2,1]],[groups[2],groups[1]])
        fits = @inferred retrieve(recipe,scene)
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false retrieve(recipe,scene)
        @test all(isconcretetype,Base.uniontypes(eltype(fits)))
        @test [only(g.fits).status for g in fits] == [:converged,:no_measurements]
        manual = SpectralScene(Tuple(groups),scene.frame,scene.footprint)
        @test retrieve(recipe,manual) isa Tuple
    end
end

include("potassium.jl")
include("width.jl")
include("potassium_detection.jl")
include("quick_potassium.jl")
@testset "Fitted intrinsic potassium linewidth" begin
    check_potassium_width(CPU())
    check_dense_covariance_potassium_offset()
    check_float32_width(CPU())
    for T in (Float32,Float64)
        check_screened_width(CPU(),T)
    end
end
include("screened_retrieval.jl")
include("fire.jl")
include("fire_footprints.jl")
include("direct_sun.jl")
include("batched_layer_optics.jl")
include("native_oco.jl")

# Columnar products, each file in its own module (they define helpers and constants).
for file in ("writers.jl", "writers_scenarios.jl", "writers_native.jl", "writers_quick_potassium.jl", "writers_continuum.jl", "l1b_operation_mode.jl")
    @eval module $(Symbol(:Columnar_, first(splitext(file))))
        include($(joinpath(@__DIR__, file)))
    end
end

@testset "Scientific recipes, shared states and the public run path" begin
    mktempdir() do dir
        recipe = joinpath(dir,"science.toml")
        scene = joinpath(dir,"observations.h5")
        base = """
        recipe_version = 1
        [states.water]
        kind = "scale"
        species = "H2O"
        mean = 1.0
        sigma = 2.0
        [windows.a]
        range_nm = [760,761]
        continuum_degree = 1
        emission = "apparent"
        states = ["water"]
        """
        write(recipe,base)
        g = collect(range(760,761,length=97))
        ids = 1:4:97
        tau = @. 1.6*exp(-((g-760.49)/0.017)^2)+0.25*exp(-((g-760.7)/0.041)^2)
        sol = @. 0.9-0.33*exp(-((g-760.22)/0.02)^2)
        R = zeros(length(ids),length(g))
        for (i,k) in pairs(ids)
            ix = max(1,k-2):min(length(g),k+2)
            R[i,ix] .= 1/length(ix)
        end
        expected = R*(sol.*exp.(-2*1.16*tau).*(0.78 .+ 0.03.*(2 .* (g.-760.5)))) .+ 0.016
        h5open(scene,"w") do f
            for w in ("a","b")
                node=create_group(f,"windows/$w")
                node["wavelength_nm"]=g
                node["detector_nm"]=g[ids]
                node["response"]=R
                node["solar"]=sol
                node["pressure_hpa"]=[800.]
                node["optical_depth/H2O"]=reshape(tau,:,1)
                node["radiance"]=expected
                node["noise_sigma"]=fill(1e-4,length(expected))
            end
        end
        r=read_recipe(recipe)
        obs=only(prepare(r,scene))
        @test simulate(obs,[0.78,0.03,0.016],[1.16]) ≈ expected atol=1e-12
        @test !(R*exp.(-2*1.16*tau) ≈ exp.(-2*1.16*(R*tau)))
        fit=only(only(retrieve(r,obs)).fits)
        @test fit.status==:converged
        @test fit.state ≈ [0.78,0.03,0.016,1.16] atol=2e-5
        @test fit.residual ≈ expected-fit.modeled
        @test issymmetric(fit.covariance)
        @test abs(fit.covariance[1,3])>0
        jac = hcat(R*(sol.*exp.(-2*1.16*tau)),R*(sol.*exp.(-2*1.16*tau).*2 .* (g.-760.5)),ones(length(ids)),
                   R*((-2*tau).*sol.*exp.(-2*1.16*tau).*(0.78 .+ 0.03.*(2 .* (g.-760.5)))))
        precision = Diagonal([0.,0,0,1/4])
        cov = inv(jac'*jac/1e-8 + precision)
        @test fit.covariance ≈ cov rtol=5e-5
        extra = """
        [windows.b]
        range_nm=[760,761]
        continuum_degree=1
        emission="apparent"
        states=["water"]
        """
        write(recipe,base*extra)
        joint=read_recipe(recipe)
        joined=only(only(retrieve(joint,only(prepare(joint,scene)))).fits)
        @test size(joined.covariance)==(7,7)
        stacked = [jac[:,1:3] zeros(length(ids),3) jac[:,4]; zeros(length(ids),3) jac]
        @test joined.covariance ≈ inv(stacked'*stacked/1e-8+Diagonal([zeros(6);0.25])) rtol=5e-5
        write(recipe,base*replace(extra,"water"=>"a.P0")*"""
        [states."a.P0"]
        kind="scale"
        species="H2O"
        mean=1
        sigma=2
        """)
        independent=read_recipe(recipe)
        @test length(retrieve(independent,only(prepare(independent,scene))))==2
        run=joinpath(dir,"run.toml")
        write(run,"run_version=1\nrecipe=\"science.toml\"\nscene=\"observations.h5\"\noutput=\"fit.h5\"\n")
        config=read_run(run)
        @test validate(config)===config
        main(["inspect",run])
        main(["run",run])
        h5open(config.output) do f
            @test read(f["soundings/1/a/1/state"])≈fit.state
        end
        @test explain_prior(config.output,"a.P0").window == "b"
        @test_throws ArgumentError run_retrieval(config)
        write(recipe,base*"tyop=1\n")
        @test_throws "windows.a.tyop" read_recipe(recipe)
    end
end

@testset "Sensor and surface emission" begin
    mktempdir() do dir
        path = joinpath(dir,"water.toml")
        λ = collect(range(760,761,length=34))
        τ = @. 0.2+0.1*sin(8*(λ-760))
        tab = Dict("wavelength_nm"=>λ,"detector_nm"=>λ,"response"=>Matrix(1.0I,34,34),
                   "radiance"=>ones(34),"noise_sigma"=>ones(34),"solar"=>ones(34),
                   "pressure_hpa"=>[700.],"optical_depth/H2O"=>reshape(τ,:,1),
                   "incident_airmass"=>1.7,"viewing_airmass"=>1.3)
        for (plane,transmission) in (("surface",exp.(-1.3τ)),("apparent",ones(34)))
            write(path,"""
            recipe_version=1
            [windows.red]
            range_nm=[760,761]
            emission="$plane"
            fixed_gases=["H2O"]
            """)
            r=read_recipe(path)
            obs=prepare(r,Dict("red"=>tab))
            @test simulate(obs,[1.,0.08],Float64[]) ≈ exp.(-3τ).+0.08.*transmission
            bad=copy(tab)
            bad["radiance"]=reshape(ones(34),1,:)
            @test_throws DimensionMismatch prepare(r,Dict("red"=>bad))
        end
    end
end

const methanesat_example = joinpath(@__DIR__, "..", "examples", "methanesat")
include(joinpath(methanesat_example, "verify.jl"))
# The MethaneSAT scenes are not distributed with the repository; skip when absent.
methanesat_scene(file) = joinpath(methanesat_example, parsefile(joinpath(methanesat_example, file))["scene"])
@testset "Independent MethaneSAT retrieval: $file" for file in ("run.toml", "run_aod025.toml")
    if isfile(methanesat_scene(file))
        verify(read_run(joinpath(methanesat_example, file)))
    else
        @test_skip isfile(methanesat_scene(file))
    end
end
include(joinpath(@__DIR__,"..","examples","oco2","compare_golden.jl"))
# The golden reference is the original solver: finite-difference Jacobians and
# linear spectral interpolation.
function golden_recipe(path;jacobian="finite_difference",interpolation="linear")
    science = parsefile(path)
    get!(science,"solver",Dict{String,Any}())["jacobian"] = jacobian
    science["spectral_interpolation"] = interpolation
    return Recipe(science;directory=dirname(path))
end
# Product attributes of a golden run: the solver choices, and a converged
# criterion of the resolution stopping rule for every fit.
const GOLDEN_STOP_CRITERIA = ("step_tolerance","cost_resolution","stationary_without_descent","exact_linear")
function check_golden_attributes(product,jacobian,interpolation)
    h5open(product) do file
        a = attributes(file)
        @test read(a["nonlinear_jacobian_requested"]) == read(a["nonlinear_jacobian"]) == jacobian
        @test !haskey(a,"nonlinear_jacobian_finite_difference_reason")
        @test read(a["spectral_interpolation"]) == interpolation
        @test read(a["absco_interpolation"]) == "catmull_rom"
        for i in keys(file["soundings"]), w in ("w758","w770")
            fit = attributes(file["soundings/$i/$w/1"])
            @test read(fit["status"]) == "converged"
            @test read(fit["stop_criterion"]) in GOLDEN_STOP_CRITERIA
        end
    end
end
@testset "OCO-2 raw golden spectra and retrievals" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    mktempdir() do dir
        run = Run(golden_recipe(ref.recipe_path),ref.recipe_path,ref.scene,joinpath(dir,"sif.h5"),CPU(),Float64)
        product = run_retrieval(run)
        @test OCO2GoldenCheck.compare_golden(ref.scene,product) === nothing
        check_golden_attributes(product,"finite_difference","linear")
        first_shift = explain_prior(run.output,"shift758";sounding_index=1)
        second_shift = explain_prior(run.output,"shift758";sounding_index=2)
        @test isnothing(first_shift.center) && isinf(first_shift.sigma)
        @test second_shift.sequence_status == "previous_accepted"
        @test second_shift.initial_source == "previous_posterior"
        @test second_shift.previous_sounding_id == first_shift.sounding_id
        @test second_shift.center ≈ first_shift.fitted
        @test second_shift.sigma ≈ hypot(first_shift.posterior_sigma,0.2)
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
    h5open(reference) do a
        h5open(result) do b
            maximum(keys(a["soundings"])) do i
                maximum(("w758","w770")) do w
                    x, y = a["soundings/$i/$w/1"], b["soundings/$i/$w/1"]
                    maximum(abs.(read(y["state"]) .- read(x["state"])) ./ sqrt.(diag(read(x["covariance"]))))
                end
            end
        end
    end
end

@testset "OCO-2 golden retrievals with analytic Jacobians" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    mktempdir() do dir
        fit(jacobian,interpolation) = run_retrieval(Run(golden_recipe(ref.recipe_path;jacobian,interpolation),ref.recipe_path,ref.scene,
                                                        joinpath(dir,"$jacobian-$interpolation.h5"),CPU(),Float64))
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


@testset "Prepared OCO sequence follows native frame metadata" begin
    run = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    mktempdir() do dir
        renamed = joinpath(dir,"sequence.h5")
        h5open(renamed,"w") do output
            dst = create_group(output,"soundings")
            h5open(run.scene) do input
                for (key,frame) in zip(("1","2","10"),5305:5307)
                    HDF5.copy_object(input,"soundings/00$frame",dst,key)
                end
            end
        end
        scenes = prepare(run.recipe,renamed)
        @test [s.frame for s in scenes] == [5305,5306,5307]
        @test scenes[1].sounding_id == 2025071511271934
    end
end
