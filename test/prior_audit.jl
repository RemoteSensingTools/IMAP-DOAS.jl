using Test, IMAPDOAS, HDF5, LinearAlgebra

@testset "A product explains its priors without reopening the inputs" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","spectroscopy","run.toml"))
    mktempdir() do dir
        # This copy lets us remove the source after the run.
        scene = joinpath(dir,"observations.h5")
        cp(ref.scene,scene)
        file = run_retrieval(Run(ref.recipe,ref.recipe_path,scene,joinpath(dir,"result.h5"),CPU(),Float64))
        rm(scene)
        a = explain_prior(file,"co2_scale")
        @test a == explain_prior(file,a.sounding_id,"co2_scale")
        @test a.center == a.initial == 1
        @test a.base_center == a.center && a.base_sigma == a.sigma == 0.4
        @test a.initial_source == a.base_center_source
        @test a.base_center_source == "gas_reference:prior_vmr/CO2"
        @test a.sigma_source == "specified"
        @test a.sequence_status == "independent" && !a.warm_started
        @test a.fitted ≈ 1.04 atol=1e-3
        @test !isempty(a.rule["reason"])
        @test length(a.provenance["scene_sha256"]) == 64
        @test_throws ArgumentError explain_prior(file,"unknown")
        @test_throws ArgumentError explain_prior(file,-123,"co2_scale")
        @test_throws ArgumentError explain_prior(file,"co2_scale";sounding_index=2)
        @test_throws ArgumentError explain_prior(file,"co2_scale";column=0)
        @test_throws ArgumentError explain_prior(file,"co2.P0")
        # Old spectra remain readable with HDF5, but have no recorded source history.
        h5open(joinpath(dir,"old.h5"),"w") do f
            f["dummy"] = 1
        end
        @test_throws "no prior audit" explain_prior(joinpath(dir,"old.h5"),"co2_scale")
    end
end

@testset "A finite prior survives conversion to solver precision" begin
    state = (;id="shift",kind=Shift(),lower=-5.,step=0.05)
    inputs(sigma; upper=5., state=state) = IMAPDOAS.solver_inputs(Float32,state,
        ResolvedPrior(0.,sigma,upper,"specified","specified"))
    @test inputs(0.2)[2] == 0.2f0
    @test inputs(Inf)[2] == Inf32
    for sigma in (1e39, 1e-50, 1e20, 1e-30, 1e-21)
        @test_throws "cannot be represented" inputs(sigma)
    end
    @test_throws "cannot be represented" inputs(1.; upper=1e-49, state=(;state...,lower=-1e-49))
    # The solar stretch is fitted as s - 1, which Float32 resolves near zero.
    stretch = (;id="stretch",kind=SolarStretch(),lower=0.99995,step=1e-6)
    center, sigma, lower, upper, step = IMAPDOAS.solver_inputs(Float32,stretch,
        ResolvedPrior(1.00001,1e-3,1.00005,"specified","specified"))
    @test (center, sigma, lower, upper, step) == Float32.((1.00001-1, 1e-3, 0.99995-1, 1.00005-1, 1e-6))
    @test center != 0 && Float32(1.00001) - 1 != center
end

