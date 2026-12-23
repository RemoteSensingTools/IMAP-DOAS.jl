# A product records how it was made: the recipe used for the fit (from a file,
# a dictionary or a typed model) and the source of every prior, which it
# explains without reopening the inputs.
using Test, IMAPDOAS
using IMAPDOAS.RetrievalIO: CDF5, read_attributes
import TOML
using SHA: sha256

# explain_prior reads the prior trace, which products omit unless asked.
const TRACED = ColumnarOutput(CDF5(); omit=())
traced(run) = IMAPDOAS.with_fields(run; product=TRACED)
explained_sigma(path) = explain_prior(CDF5(),path,"co2_scale").sigma

@testset "Products record the recipe used for the fit" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","spectroscopy","run.toml"))
    original = "# Preserve the exact source text\n" * read(ref.recipe_path,String)
    mktempdir() do dir
        cp(joinpath(dirname(ref.recipe_path),"co2_example.par"),joinpath(dir,"co2_example.par"))
        recipe_path = joinpath(dir,"science.toml")
        write(recipe_path,original)
        run_path = joinpath(dir,"run.toml")
        open(run_path,"w") do io
            TOML.print(io,Dict("run_version"=>1,"recipe"=>"science.toml","scene"=>ref.scene,
                "output"=>"changed.nc","product"=>Dict("omit"=>String[])))
        end
        job = read_run(run_path)
        replacement = replace(original,"value = 0.4"=>"value = 0.7")
        @test replacement != original
        write(recipe_path,replacement)
        changed = run_retrieval(job)
        rm(recipe_path)
        missing = run_retrieval(Run(job.recipe,job.recipe_path,job.scene,joinpath(dir,"removed.nc"),CPU(),Float64)|>traced)
        for output in (changed,missing)
            attrs = read_attributes(CDF5(),output)
            @test attrs["recipe_source"] == "file"
            # Products keep the names of local files, not their directories.
            @test attrs["recipe_path"] == basename(recipe_path)
            @test attrs["recipe_directory"] == basename(dir)
            @test attrs["recipe_toml"] == original
            @test attrs["recipe_sha256"] == bytes2hex(sha256(original))
            @test explained_sigma(output) == 0.4
        end

        config = TOML.parse(replacement)
        recipe = Recipe(config;directory=dir)
        config["states"]["co2_scale"]["prior"]["uncertainty"]["value"] = 0.9
        output = run_retrieval(Run(recipe,recipe_path,job.scene,joinpath(dir,"dictionary.nc"),CPU(),Float64)|>traced)
        attrs = read_attributes(CDF5(),output)
        @test attrs["recipe_source"] == "dictionary"
        text = attrs["recipe_toml"]
        @test TOML.parse(text)["states"]["co2_scale"]["prior"]["uncertainty"]["value"] == 0.7
        @test attrs["recipe_sha256"] == bytes2hex(sha256(text))
        @test !haskey(attrs,"recipe_path")
        hashes = IMAPDOAS.SOFTWARE_SOURCE_SHA256
        @test attrs["software_source_hash_scheme"] == "sha256-tree-v1"
        @test attrs["julia_version"] == string(VERSION)
        @test attrs["imapdoas_source_sha256"] == hashes.imapdoas
        @test attrs["optimal_estimation_source_sha256"] == hashes.optimal_estimation
        @test attrs["atmospheric_absorption_source_sha256"] == hashes.atmospheric_absorption
        @test !haskey(attrs,"instrument_operator_source_sha256")
        @test explained_sigma(output) == 0.7

        fields = (recipe.windows,recipe.states,recipe.algorithm,recipe.spectroscopy,recipe.solar,recipe.detection)
        # A parameterized acceptance policy is never reset by a typed rebuild.
        @test_throws ArgumentError typeof(recipe)(fields...)
        @test typeof(recipe)(fields...,nothing,recipe.acceptance).snapshot === nothing
        loose = IMAPDOAS.ReducedChi2Ceiling(IMAPDOAS.DecrementBounded(0.2),IMAPDOAS.DEFAULT_REDUCED_CHI2_CEILING)
        rebuilt = typeof(recipe)(fields...,nothing,loose)
        @test rebuilt.acceptance === loose && rebuilt.acceptance.policy.bound == 0.2
        programmatic = Recipe(fields...)
        output = run_retrieval(Run(programmatic,recipe_path,job.scene,joinpath(dir,"programmatic.nc"),CPU(),Float64)|>traced)
        attrs = read_attributes(CDF5(),output)
        @test attrs["recipe_source"] == "programmatic"
        @test !haskey(attrs,"recipe_toml")
        @test !haskey(attrs,"recipe_sha256")
        @test explained_sigma(output) == 0.7
    end
end

@testset "A product explains its priors without reopening the inputs" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","spectroscopy","run.toml"))
    mktempdir() do dir
        # This copy lets us remove the source after the run.
        scene = joinpath(dir,"observations.h5")
        cp(ref.scene,scene)
        file = run_retrieval(Run(ref.recipe;scene,output=joinpath(dir,"result.nc"),product=TRACED))
        rm(scene)
        a = explain_prior(CDF5(),file,"co2_scale")
        @test a == explain_prior(CDF5(),file,a.sounding_id,"co2_scale")
        @test a.center == a.initial == 1
        @test a.base_center == a.center && a.base_sigma == a.sigma == 0.4
        @test a.initial_source == a.base_center_source
        @test a.base_center_source == "gas_reference:prior_vmr/CO2"
        @test a.sigma_source == "specified"
        @test a.sequence_status == "independent" && !a.warm_started
        @test a.fitted ≈ 1.04 atol=1e-6             # as the noise-free fit of the same scene in model.jl
        @test !isempty(a.rule["reason"])
        @test length(a.provenance["scene_sha256"]) == 64
        @test_throws ArgumentError explain_prior(CDF5(),file,"unknown")
        @test_throws ArgumentError explain_prior(CDF5(),file,-123,"co2_scale")
        @test_throws ArgumentError explain_prior(CDF5(),file,"co2_scale";sounding_index=2)
        @test_throws ArgumentError explain_prior(CDF5(),file,"co2.P0")
        # A product written without the prior trace says what explain_prior needs.
        lean = run_retrieval(Run(ref.recipe;scene=ref.scene,output=joinpath(dir,"lean.nc"),product=ColumnarOutput(CDF5())))
        @test_throws "leaves out the prior trace" explain_prior(CDF5(),lean,"co2_scale")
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

