# Every recipe and run TOML under examples/ parses and validates without the
# measured inputs it names, so an example cannot rot unnoticed. Paths to L1B,
# Met, ABSCO and scene files are only resolved when a run is prepared; solar
# spline bands are read with the recipe, so examples that name them are staged
# next to small synthetic bands.
using Test, IMAPDOAS
using Printf: @sprintf
using TOML: parsefile
import AtmosphericAbsorption as AA
# Run files with an [oco] table bind the native reader.
import InstrumentOperator

const EXAMPLES_ROOT = normpath(joinpath(@__DIR__, "..", "examples"))

"""
TOML files under examples/ that are neither recipes nor runs, with what reads
them. A new example TOML must be a recipe, a run, or listed here with a reason.
"""
const AUXILIARY_EXAMPLE_TOMLS = Dict(
    "oco2/analytic_reference.toml" => "recorded golden fits read by OCO2GoldenCheck.compare_reference (test/golden_oco2.jl)",
    "oco2/mechanistic_reference.toml" => "recorded reference of examples/oco2/study_red_layers.jl",
    "oco2/potassium_fp4.toml" => "recipe fragment merged into the golden recipe by test/cuda.jl and examples/oco2/check_potassium.jl",
    "oco2/replay_detector.toml" => "detector pixel map named by a run's oco.detector_pixel_map",
    "oco2/spike_pixels_oco2_58704a.toml" => "spike-pixel table written by examples/oco2/calibrate_spike_pixels.jl",
    "oco2/spike_pixels_oco3_30538a.toml" => "spike-pixel table written by examples/oco2/calibrate_spike_pixels.jl",
    "oco2/legacy/oco_v42_4.toml" => "archived OCO v42_4 settings read by the legacy comparison scripts",
    "oco2/legacy/operational_58704a.toml" => "operational input list of the legacy four-window comparison",
    "oco2/native/mission_detector.toml" => "detector pixel map named by a run's oco.detector_pixel_map",
    "oco2/native/oco3_b11_detector.toml" => "detector pixel map named by a run's oco.detector_pixel_map",
)

"""Recipes whose solar spline bands are not distributed: staged with synthetic bands by `staged_example`."""
const SOLAR_SPLINE_EXAMPLES = ("oco2/native/modern_sif_recipe.toml", "oco2/native/modern_sif_run.toml",
                               "oco2/native/modern_sif_atmospheric_velocity_recipe.toml",
                               "oco2/native/three_window_recipe.toml")

function example_tomls()
    found = String[]
    for (directory, _, files) in walkdir(EXAMPLES_ROOT), file in files
        endswith(file, ".toml") && !(file in ("Project.toml", "Manifest.toml")) || continue
        push!(found, relpath(joinpath(directory, file), EXAMPLES_ROOT))
    end
    return sort!(found)
end

"""The reader of an example TOML by its version key, or `nothing` for an auxiliary file."""
example_reader(table) = haskey(table, "recipe_version") ? read_recipe : haskey(table, "run_version") ? read_run : nothing

# One synthetic solar line, as in test/solar.jl; the band limits (nm) cover the three windows.
function write_solar_bands(directory, names_and_ranges)
    line_path = joinpath(directory, "solar_fixture.out")
    write(line_path, @sprintf("%3d%13.6f%9.5f%9.5f%9.5f%9.5f%9.5f%9.5f\n", 56, 12975.0, 0.7, 0.6, 0.08, 0.09, 0.14, 0.13))
    for (name, (lo, hi)) in names_and_ranges
        band = AA.generate_solar_transmission("fixture", lo, hi, 0.35; linelist=line_path, spacing=0.001, line_margin=90)
        AA.save_solar_transmission(joinpath(directory, name), band)
    end
end

"""Copy the modern SIF recipe and run next to synthetic solar bands in `directory`; return the run path."""
function staged_modern_sif(directory)
    source = joinpath(EXAMPLES_ROOT, "oco2", "native")
    for file in ("modern_sif_recipe.toml", "modern_sif_run.toml", "modern_sif_atmospheric_velocity_recipe.toml",
                 "three_window_recipe.toml")
        cp(joinpath(source, file), joinpath(directory, file))
    end
    files = parsefile(joinpath(source, "modern_sif_recipe.toml"))["solar"]["files"]
    write_solar_bands(directory, zip(files, ((756.5, 760.5), (768.5, 773.5))))
    return joinpath(directory, "modern_sif_run.toml")
end

@testset "Example recipes and runs parse without their data" begin
    tomls = example_tomls()
    readers = Dict(file => example_reader(parsefile(joinpath(EXAMPLES_ROOT, file))) for file in tomls)
    auxiliary = sort!([file for file in tomls if readers[file] === nothing])
    # Every example TOML is a recipe, a run, or a listed auxiliary file.
    @test auxiliary == sort!(collect(keys(AUXILIARY_EXAMPLE_TOMLS)))
    # Examples that need solar spline bands are parsed next to staged bands in the next testset.
    parsed_in_place = setdiff(tomls, auxiliary, SOLAR_SPLINE_EXAMPLES)
    @test length(parsed_in_place) >= 16
    @testset "$file" for file in parsed_in_place
        @test readers[file](joinpath(EXAMPLES_ROOT, file)) isa Union{Recipe,Run}
    end
end

@testset "Modern three-window OCO-2 SIF example" begin
    mktempdir() do directory
        run = read_run(staged_modern_sif(directory))
        recipe = run.recipe
        standalone = read_recipe(joinpath(directory, "modern_sif_recipe.toml"))
        @test [w.id for w in standalone.windows] == [w.id for w in recipe.windows]

        # Run settings: the documented production configuration.
        @test run.backend === NVIDIA(FootprintConvolution())
        @test run.precision === Float32 && run.sounding_batch_size == 128
        @test run.layer_optics isa BatchedLayerOptics && run.float32_table_nodes isa ErrorTableNodes
        @test run.emission_screen === PotassiumResidualScreen()
        @test run.product isa ColumnarOutput && run.product.spectra isa NoSpectra
        @test run.scene.frames == [5305, 5306] && run.scene.grid_step_nm == 0.00025
        @test sort!(collect(keys(run.scene.detector_pixels))) == ["capped", "fluorescence_757nm", "fluorescence_771nm"]
        @test run.scene.detector_pixels["fluorescence_757nm"][0] == 38:89
        @test run.scene.detector_pixels["capped"][8] == 897:995
        @test run.scene.excluded_detector_pixels.pixels == Dict((1, 1) => [46])

        # Windows: two log-radiance SIF windows and the capped O2 window.
        windows = Dict(w.id => w for w in recipe.windows)
        @test sort!([w.id for w in recipe.windows]) == ["capped", "fluorescence_757nm", "fluorescence_771nm"]
        @test windows["fluorescence_757nm"].range_nm == (758.12, 759.25)
        @test windows["fluorescence_771nm"].range_nm == (769.55, 770.35)
        @test windows["capped"].range_nm == (771.08, 772.30)
        for id in ("fluorescence_757nm", "fluorescence_771nm")
            w = windows[id]
            @test w.fit_space isa LogRadianceSpace && w.continuum isa AfterILS && w.emission isa ApparentSIF
            @test w.instrument isa MeasuredResponse
        end
        @test windows["capped"].fit_space isa RadianceSpace && windows["capped"].continuum isa BeforeILS
        @test (windows["fluorescence_757nm"].degree, windows["fluorescence_771nm"].degree, windows["capped"].degree) == (3, 2, 2)
        @test windows["fluorescence_757nm"].fixed_gases == ["O2"]
        @test windows["fluorescence_771nm"].fixed_gases == ["O2", "H2O"] && windows["capped"].fixed_gases == ["H2O"]
        @test windows["fluorescence_771nm"].states == ["shift_771", "sif_771", "reflector_pressure_771", "solar_velocity_771"]

        # States: every window state is declared, with its kind, bounds and prior.
        states = Dict(s.id => s for s in recipe.states)
        @test issetequal(keys(states), reduce(vcat, [w.states for w in recipe.windows]))
        kind(id) = states[id].kind
        @test kind("shift_757") isa Shift && kind("shift_771") isa Shift && kind("capped_shift") isa Shift
        @test kind("sif_757") isa RelativeSIF && kind("sif_771") isa RelativeSIF
        @test kind("h2o_757") isa GasScale && kind("capped_oxygen") isa GasScale
        @test kind("solar_velocity_757") isa ResidualSolarVelocity && kind("solar_velocity_771") isa ResidualSolarVelocity
        pressure = states["reflector_pressure_771"]
        @test pressure.kind isa ReflectorPressure{EffectiveOxygenPath} && pressure.kind.policy.maximum_pressure_factor == 1.3
        @test pressure.lower == 100.0 && pressure.step == 1.0 && pressure.unit == "hPa"
        @test pressure.prior isa GaussianPrior
        @test pressure.prior.center == SceneField("prior_mean/reflector_pressure_771"; unit="hPa")
        @test pressure.prior.uncertainty == Specified(300.0)
        @test (states["shift_757"].lower, states["shift_757"].upper, states["shift_757"].step) == (-15.0, 15.0, 0.05)
        @test (states["capped_shift"].lower, states["capped_shift"].upper) == (-20.0, 20.0)
        @test states["capped_oxygen"].species == "O2" && states["h2o_757"].species == "H2O"
        @test (states["capped_oxygen"].lower, states["capped_oxygen"].upper, states["capped_oxygen"].step) == (0.0, 5.0, 0.002)
        @test states["solar_velocity_771"].unit == "m/s" && states["solar_velocity_771"].upper == 100.0

        # Solver, interpolation and inputs.
        @test recipe.algorithm isa IMAPDOAS.OE.SafeguardedGaussNewton && recipe.algorithm.max_iter == 35
        @test recipe.algorithm.tol == 1e-5
        @test recipe.nonlinear_jacobian isa AnalyticJacobian && recipe.spectral_interpolant isa CatmullRomInterpolant
        @test recipe.solar isa SolarSplineBands && length(recipe.solar.bands) == 2
        @test sort!(collect(keys(recipe.spectroscopy))) == ["H2O", "O2"]
        @test sprint(inspect, recipe) isa String

        # The variant adds one residual atmospheric velocity, with the default
        # prior, to each SIF window and changes nothing else.
        variant = read_recipe(joinpath(directory, "modern_sif_atmospheric_velocity_recipe.toml"))
        added = Dict("fluorescence_757nm" => "atmospheric_velocity_757", "fluorescence_771nm" => "atmospheric_velocity_771")
        for w in variant.windows
            @test w.states == [windows[w.id].states; get(added, w.id, String[])]
            @test all(f -> isequal(getfield(w, f), getfield(windows[w.id], f)), filter(!=(:states), fieldnames(typeof(w))))
        end
        variant_states = Dict(s.id => s for s in variant.states)
        @test all(s -> variant_states[s.id] == s, recipe.states)
        for id in values(added)
            s = variant_states[id]
            @test s.kind isa ResidualAtmosphericVelocity && s.unit == "m/s" && (s.lower, s.upper) == (-100.0, 100.0)
            @test (s.mean, s.sigma) == (IMAPDOAS.ATMOSPHERIC_VELOCITY_DEFAULTS.center_m_s, IMAPDOAS.ATMOSPHERIC_VELOCITY_DEFAULTS.sigma_m_s)
        end

        # The three-window recipe of the throughput benchmarks fits an O2
        # scale where the modern recipe does not: in the 757 nm window, where
        # the modern recipe holds O2 at its Met column, and in the 771 nm
        # window, instead of the reflector pressure. Nothing else differs.
        benchmark = read_recipe(joinpath(directory, "three_window_recipe.toml"))
        benchmark_states = Dict(s.id => s for s in benchmark.states)
        for id in ("oxygen_757", "oxygen_771")
            @test benchmark_states[id].kind isa GasScale && benchmark_states[id].species == "O2"
        end
        modern_table, benchmark_table = (parsefile(joinpath(directory, f)) for f in ("modern_sif_recipe.toml", "three_window_recipe.toml"))
        modern_757, benchmark_757 = (pop!(t["windows"], "fluorescence_757nm") for t in (modern_table, benchmark_table))
        @test modern_757["fixed_gases"] == ["O2"]
        @test benchmark_757["states"] == insert!(copy(modern_757["states"]), 3, "oxygen_757")
        @test benchmark_757 == merge(delete!(modern_757, "fixed_gases"), Dict("states" => benchmark_757["states"]))
        modern_771, benchmark_771 = (pop!(t["windows"], "fluorescence_771nm") for t in (modern_table, benchmark_table))
        @test benchmark_771 == merge(modern_771, Dict("fixed_gases" => ["H2O"],
                                                      "states" => replace(modern_771["states"], "reflector_pressure_771" => "oxygen_771")))
        pop!(modern_table["states"], "reflector_pressure_771")
        foreach(id -> pop!(benchmark_table["states"], id), ("oxygen_757", "oxygen_771"))
        @test benchmark_table == modern_table
    end
end

@testset "Every example Julia script parses" begin
    scripts = [joinpath(root, file) for (root, _, files) in walkdir(EXAMPLES_ROOT) for file in files if endswith(file, ".jl")]
    @test !isempty(scripts)
    @testset "$(relpath(script, EXAMPLES_ROOT))" for script in scripts
        parsed = Meta.parseall(read(script, String); filename=script)
        @test !any(x -> x isa Expr && x.head in (:error, :incomplete), parsed.args)
    end
end
