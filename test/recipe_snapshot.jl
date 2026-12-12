using Test, IMAPDOAS, HDF5
import TOML
using SHA: sha256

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
                "output"=>"changed.h5"))
        end
        job = read_run(run_path)
        replacement = replace(original,"value = 0.4"=>"value = 0.7")
        @test replacement != original
        write(recipe_path,replacement)
        changed = run_retrieval(job)
        rm(recipe_path)
        missing = run_retrieval(Run(job.recipe,job.recipe_path,job.scene,joinpath(dir,"removed.h5"),CPU(),Float64))
        for output in (changed,missing)
            h5open(output) do h
                attrs = attributes(h)
                @test read(attrs["recipe_source"]) == "file"
                @test read(attrs["recipe_path"]) == recipe_path
                @test read(attrs["recipe_directory"]) == dir
                @test read(attrs["recipe_toml"]) == original
                @test read(attrs["recipe_sha256"]) == bytes2hex(sha256(original))
            end
            @test explain_prior(output,"co2_scale").sigma == 0.4
        end

        config = TOML.parse(replacement)
        recipe = Recipe(config;directory=dir)
        config["states"]["co2_scale"]["prior"]["uncertainty"]["value"] = 0.9
        output = run_retrieval(Run(recipe,recipe_path,job.scene,joinpath(dir,"dictionary.h5"),CPU(),Float64))
        h5open(output) do h
            attrs = attributes(h)
            @test read(attrs["recipe_source"]) == "dictionary"
            text = read(attrs["recipe_toml"])
            @test TOML.parse(text)["states"]["co2_scale"]["prior"]["uncertainty"]["value"] == 0.7
            @test read(attrs["recipe_sha256"]) == bytes2hex(sha256(text))
            @test !haskey(attrs,"recipe_path")
            hashes = IMAPDOAS.SOFTWARE_SOURCE_SHA256
            @test read(attrs["software_source_hash_scheme"]) == "sha256-tree-v1"
            @test read(attrs["julia_version"]) == string(VERSION)
            @test read(attrs["imapdoas_source_sha256"]) == hashes.imapdoas
            @test read(attrs["optimal_estimation_source_sha256"]) == hashes.optimal_estimation
            @test read(attrs["atmospheric_absorption_source_sha256"]) == hashes.atmospheric_absorption
            @test !haskey(attrs,"instrument_operator_source_sha256")
        end
        @test explain_prior(output,"co2_scale").sigma == 0.7

        fields = (recipe.windows,recipe.states,recipe.algorithm,recipe.spectroscopy,recipe.solar,recipe.detection)
        # A parameterized acceptance policy is never reset by a typed rebuild.
        @test_throws ArgumentError typeof(recipe)(fields...)
        @test typeof(recipe)(fields...,nothing,recipe.acceptance).snapshot === nothing
        loose = IMAPDOAS.ReducedChi2Ceiling(IMAPDOAS.DecrementBounded(0.2),IMAPDOAS.DEFAULT_REDUCED_CHI2_CEILING)
        rebuilt = typeof(recipe)(fields...,nothing,loose)
        @test rebuilt.acceptance === loose && rebuilt.acceptance.policy.bound == 0.2
        programmatic = Recipe(fields...)
        output = run_retrieval(Run(programmatic,recipe_path,job.scene,joinpath(dir,"programmatic.h5"),CPU(),Float64))
        h5open(output) do h
            attrs = attributes(h)
            @test read(attrs["recipe_source"]) == "programmatic"
            @test !haskey(attrs,"recipe_toml")
            @test !haskey(attrs,"recipe_sha256")
        end
        @test explain_prior(output,"co2_scale").sigma == 0.7
    end
end
