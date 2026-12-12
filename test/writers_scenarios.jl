# Columnar products of recipes beyond one plain window: fire splits with
# fire-only potassium, potassium detection screens, and column ratios with
# cloud decisions. Each run must declare every value its HDF5 product holds,
# at the position the HDF5 names give, without schema violations.

using Test, IMAPDOAS, HDF5, LinearAlgebra
const RetrievalIO = IMAPDOAS.RetrievalIO
isdefined(@__MODULE__, :compare_with_hdf5) || include(joinpath(@__DIR__, "columnar_equivalence.jl"))
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

"""Run `recipe` on `scene` into HDF5 and CDF-5 products; every HDF5 value declared and equal."""
function columnar_matches_hdf5(recipe, scene, dir, name; spectra=AllSpectra())
    h5 = run_retrieval(Run(recipe; scene, output=joinpath(dir, name * ".h5")))
    o = ColumnarOutput(RetrievalIO.CDF5(), spectra; batch_rows=2)
    run = Run(recipe; scene, output=joinpath(dir, name * ".nc"), product=o)
    nc = run_retrieval(run)
    d = IMAPDOAS.describe_product(run, o)
    check = compare_with_hdf5(d, h5, ColumnarReader(o.format, nc))
    @test isempty(check.undeclared)
    @test isempty(check.mismatches)
    @test check.compared > 0
    isempty(check.mismatches) || foreach(println, first(check.mismatches, 10))
    isempty(check.undeclared) || println("undeclared: ", sort!(collect(check.undeclared)))
    header = RetrievalIO.read_classic_header(nc)
    @test header.attributes["schema_violation_count"] == 0
    @test header.attributes["product_qa"] == "passed"
    return (; d, h5, nc, check)
end

"""Scene file of single-spectrum soundings: `spectra[i]` is a Dict of window ID => observation Dict."""
function scene_file(path, spectra; ids=100 .* eachindex(spectra), fire=falses(length(spectra)))
    h5open(path, "w") do f
        for (i, windows) in enumerate(spectra)
            node = create_group(f, "soundings/$i")
            attributes(node)["sounding_id"] = ids[i]
            attributes(node)["is_fire"] = UInt8(fire[i])
            for (w, obs) in windows
                g = create_group(node, "windows/$w")
                foreach(((k, v),) -> g[k] = v, obs)
            end
        end
    end
    return path
end

@testset "Columnar products of fire, potassium and column-ratio recipes" begin
    mktempdir() do dir
        @testset "fire splits with fire-only potassium" begin
            science = joinpath(dir, "fire.toml")
            write(science, """
                recipe_version=1
                [windows.red]
                range_nm=[769.96,770.26]
                emission="apparent"
                [windows.red.potassium]
                center_nm=770.11
                gaussian_hwhm_nm=0.01
                lorentz_hwhm_nm=0.0
                fire_only=true
                """)
            λ = collect(769.96:0.002:770.26)
            solar = @. 1 - 0.4 * exp(-((λ - 770.05) / 0.02)^2)
            profile = @. sqrt(log(2) / π) / 0.01 * exp(-log(2) * ((λ - 770.11) / 0.01)^2)
            obs(i) = Dict("red" => Dict("wavelength_nm" => λ, "detector_nm" => λ,
                "response" => Matrix{Float64}(I, length(λ), length(λ)), "solar" => solar,
                "radiance" => 0.8 .* solar .+ (i in (2, 3) ? 1e-3 .* profile : 0.015), "noise_sigma" => fill(0.001, length(λ))))
            scene = scene_file(joinpath(dir, "fire-scene.h5"), obs.(1:4); fire=[false, true, true, false])
            r = columnar_matches_hdf5(read_recipe(science), scene, dir, "fire")
            g = only(r.d.groups)
            # One group holds both variants; each row marks the states it fitted.
            @test issubset(["red.P0", "red.sif", "red.potassium_area"], g.states)
            fitted = RetrievalIO.read_variable(RetrievalIO.CDF5(), r.nc, "red__state_fitted")
            names = g.states
            @test [fitted[findfirst(==("red.potassium_area"), names), k] for k in 1:4] == [0, 1, 1, 0]
            @test RetrievalIO.read_variable(RetrievalIO.CDF5(), r.nc, "red__fit_present") == [1, 1, 1, 1]
            @test [fitted[findfirst(==("red.sif"), names), k] for k in 1:4] == [1, 0, 0, 1]
            @test RetrievalIO.read_variable(RetrievalIO.CDF5(), r.nc, "is_fire") == [0, 1, 1, 0]
        end

        @testset "potassium detection screen" begin
            table, inputs = width_observation()
            line = table["windows"]["red"]["potassium"]
            line["detection"] = Dict("min_snr" => 3.0, "lorentz_hwhm_pm" => [7.5, 15.0, 30.0])
            line["fire_only"] = true
            table["windows"]["red"]["emission"] = "apparent"
            red = inputs["red"]
            background = red["response"] * (0.8 .* red["solar"])
            spectra = [Dict("red" => red), Dict("red" => merge(red, Dict("radiance" => background)))]
            scene = scene_file(joinpath(dir, "potassium-scene.h5"), spectra)
            r = columnar_matches_hdf5(Recipe(table), scene, dir, "potassium")
            @test RetrievalIO.read_variable(RetrievalIO.CDF5(), r.nc, "potassium_candidate") == [1, 0]
        end

        @testset "column ratios and cloud decisions" begin
            run = read_run(joinpath(@__DIR__, "..", "examples", "spectroscopy", "run.toml"))
            config = IMAPDOAS.TOML.parse(run.recipe.snapshot.text)
            config["column_ratios"] = Dict("reference" => Dict("species" => "CO2", "numerator" => "co2", "reference" => true))
            recipe = Recipe(config; directory=dirname(run.recipe_path))
            r = columnar_matches_hdf5(recipe, run.scene, dir, "ratios"; spectra=NoSpectra())
            value = RetrievalIO.read_variable(RetrievalIO.CDF5(), r.nc, "column_ratios__reference__value")
            @test only(value) ≈ 1.04 atol = 0.01
        end
    end
end
