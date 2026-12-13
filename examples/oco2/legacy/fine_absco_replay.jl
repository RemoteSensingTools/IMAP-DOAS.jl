#!/usr/bin/env julia
# Run one member of a matched, four-window ABSCO retrieval experiment.
using IMAPDOAS
import InstrumentOperator
using TOML

const GAS_WINDOWS = ("weak_co2_band", "strong_co2_band")
const OXYGEN_WINDOWS = ("fluorescence_757nm", "fluorescence_771nm")
const GAS_SOURCES = ("CO2", "H2O")

function absolute_file!(table, key, directory)
    haskey(table, key) || return
    table[key] = abspath(directory, table[key])
    isfile(table[key]) || error("missing $key file $(table[key])")
end

function replay_absco(source, output, name, carbon, water; frames=nothing, gas_step_pm=nothing)
    occursin(r"^[a-zA-Z0-9_][a-zA-Z0-9_-]*$", name) || error("invalid trial name: $name")
    run = TOML.parsefile(source)
    run_dir = dirname(abspath(source))
    absolute_file!(run, "recipe", run_dir)
    recipe_path = run["recipe"]
    recipe_dir = dirname(recipe_path)
    recipe = TOML.parsefile(recipe_path)
    native = run["oco"]
    for key in ("l1b", "met", "detector_pixel_map")
        haskey(native, key) && native[key] isa String && absolute_file!(native, key, run_dir)
    end
    for provider in values(get(native, "gas_vmr", Dict()))
        provider isa AbstractDict && absolute_file!(provider, "file", run_dir)
    end
    solar = recipe["solar"]
    absolute_file!(solar, "file", recipe_dir)
    if haskey(solar, "files")
        solar["files"] = [abspath(recipe_dir, path) for path in solar["files"]]
        all(isfile, solar["files"]) || error("a solar band file is missing")
    end
    for (gas, specification) in recipe["spectroscopy"]
        absolute_file!(specification, "file", recipe_dir)
        haskey(specification, "file") || error("expected staged four-window ABSCO LUTs for $gas")
    end
    for (gas, replacement) in zip(GAS_SOURCES, (carbon, water))
        replacement == "-" && continue
        file = abspath(replacement)
        isfile(file) || error("missing staged $gas LUT: $file")
        recipe["spectroscopy"][gas]["file"] = file
    end

    haskey(native, "continue_from") && error("start all trials without a sequence predecessor")
    steps = native["window_grid_step_nm"]
    all(w -> haskey(steps, w), (GAS_WINDOWS..., OXYGEN_WINDOWS...)) || error("set all four integration spacings")
    expected = native["frames"]
    expected == round.(Int, range(1, 6702; length=64)) || error("start with the 64-frame orbit 58704a gas-grid run")
    native["footprints"] == collect(1:8) || error("select all eight footprints")
    if !isnothing(frames)
        !isempty(frames) && issorted(frames) && allunique(frames) && all(in(1:6702), frames) ||
            error("select unique orbit 58704a frames from 1 through 6702 in ascending order")
        native["frames"] = frames
    end
    if !isnothing(gas_step_pm)
        isfinite(gas_step_pm) && gas_step_pm > 0 || error("invalid gas integration spacing")
        for window in GAS_WINDOWS
            steps[window] = gas_step_pm / 1000
        end
    end
    run["backend"] == "cpu" && run["precision"] == "Float64" || error("use the Float64 CPU gas-grid run")

    root = abspath(output)
    mkpath(root)
    trial_path = joinpath(root, "$name.toml")
    recipe_path = joinpath(root, "$name-recipe.toml")
    run["recipe"] = recipe_path
    run["output"] = joinpath(root, "$name.nc")
    # The scorers read the spectra and, for the upper-CO2 prior replays, the prior trace.
    run["product"] = Dict("spectra" => "all", "omit" => String[])
    any(ispath, (trial_path, recipe_path, run["output"])) && error("choose a new trial name in $root")
    for (path, contents) in ((recipe_path, recipe), (trial_path, run))
        open(io -> TOML.print(io, contents; sorted=true), path, "w")
    end
    job = read_run(trial_path)
    seconds = @elapsed println(run_retrieval(job))
    println("Retrieval wall time, including preparation and product output (s) = $seconds")
end

function replay_absco_cli(args)
    length(args) >= 5 || error("usage: fine_absco_replay.jl BASE.toml OUT NAME CO2.jls|- H2O.jls|- [--frames=1,107,...] [--gas-step-pm=0.0625]")
    frames = gas_step_pm = nothing
    for option in args[6:end]
        if startswith(option, "--frames=")
            frames = parse.(Int, split(split(option, '='; limit=2)[2], ','))
        elseif startswith(option, "--gas-step-pm=")
            gas_step_pm = parse(Float64, split(option, '='; limit=2)[2])
        else
            error("unknown option $option")
        end
    end
    replay_absco(args[1:5]...; frames, gas_step_pm)
end

if abspath(PROGRAM_FILE) == @__FILE__
    replay_absco_cli(ARGS)
end
