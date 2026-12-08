using Test
using IMAPDOAS
using HDF5
using LinearAlgebra
using JET

include("quality.jl")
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
include("effective_oxygen_pressure.jl")
include("effective_surface_emission.jl")
@testset "Effective reflected and physical surface paths" begin
    check_effective_surface_emission(CPU())
    check_effective_surface_emission(CPU();precision=Float32)
end
include("direct_sun_recovery.jl")
@testset "Independent synthetic spectra and known states" begin
    check_truth_recovery(CPU())
    check_continuum_polynomials(CPU())
    check_spectral_shapes(CPU())
    check_profile_prior(CPU())
    check_profile_modes_physics(CPU())
    check_profile_modes_physics(CPU();precision=Float32)
    check_transport(CPU())
    check_wavelength_calibration(CPU())
    check_wavelength_calibration(CPU();precision=Float32)
    check_transport_config()
    check_wavelength_calibration_config()
    check_solar_stretch(CPU())
    check_solar_stretch(CPU();precision=Float32)
    check_solar_stretch_config()
    check_solar_stretch(CPU();coordinate=ResidualSolarVelocity())
    check_solar_stretch(CPU();precision=Float32,coordinate=ResidualSolarVelocity())
    check_solar_velocity_config()
    check_direct_sun_recovery(CPU())
end

include("absorption.jl")
include("isotopologues.jl")
include("solar.jl")
include("historical_sif.jl")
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
    JET.@test_opt target_modules=(IMAPDOAS,) IMAPDOAS.group_inputs(group,scene,history)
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
@testset "Fitted intrinsic potassium linewidth" begin
    check_potassium_width(CPU())
    check_float32_width(CPU())
    for T in (Float32,Float64)
        check_screened_width(CPU(),T)
    end
end
include("screened_retrieval.jl")
include("fire.jl")
include("fire_footprints.jl")
include("direct_sun.jl")
include("native_oco.jl")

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
@testset "Independent MethaneSAT retrieval: $file" for file in ("run.toml", "run_aod025.toml")
    verify(read_run(joinpath(methanesat_example, file)))
end
include(joinpath(@__DIR__,"..","examples","oco2","compare_golden.jl"))
@testset "OCO-2 raw golden spectra and retrievals" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    mktempdir() do dir
        run = Run(ref.recipe,ref.recipe_path,ref.scene,joinpath(dir,"sif.h5"),CPU(),Float64)
        @test OCO2GoldenCheck.compare_golden(ref.scene,run_retrieval(run)) === nothing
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
