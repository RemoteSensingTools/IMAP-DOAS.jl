#!/usr/bin/env julia
# Run from the repository root with --project=examples/oco2/native -t16.
# Use staged run TOMLs from fine_absco_replay.jl with absolute input paths.
using IMAPDOAS
import InstrumentOperator
using TOML

const UPPER_CO2_PROFILES = ("carbon_weak", "carbon_strong")

function replay_upper_co2_prior(source, output, sigma)
    isfinite(sigma) && sigma > 0 || error("sigma must be finite and positive")
    percentage = round(100 * sigma; sigdigits=8)
    run = TOML.parsefile(source)
    run["backend"] == "cpu" && run["precision"] == "Float64" ||
        error("expected a Float64 CPU baseline: $source")
    recipe_path = run["recipe"]
    isabspath(recipe_path) || error("expected an absolute recipe path in $source")
    recipe = TOML.parsefile(recipe_path)
    for id in UPPER_CO2_PROFILES
        profile = recipe["profiles"][id]
        prior = profile["prior"]
        profile["species"] == "CO2" && first(profile["oco_pressure_fractions"]) == [0.0, 0.35] &&
            prior["kind"] == "profile_gaussian" && first(prior["mean"]) == 1.0 ||
            error("expected a unit-centered CO2 prior for the top archived subcolumn: $id")
        prior["covariance"][1][1] = sigma^2
        prior["reason"] = "The uppermost CO2 multiplier has a $percentage% one-sigma prior. " *
            "The middle and lower subcolumns retain the baseline prior."
    end

    prefix, extension = splitext(abspath(output))
    extension == ".nc" || error("expected a netCDF output path ending in .nc")
    run_path = prefix * ".toml"
    run["recipe"] = prefix * "-recipe.toml"
    run["output"] = prefix * extension
    # score_upper_co2_prior.py reads the spectra and the prior trace.
    run["product"] = Dict("spectra" => "all", "omit" => String[])
    any(ispath, (run_path, run["recipe"], run["output"])) &&
        error("choose an unused output path: $output")

    mkpath(dirname(prefix))
    for (path, contents) in ((run["recipe"], recipe), (run_path, run))
        open(io -> TOML.print(io, contents; sorted=true), path, "w")
    end
    job = read_run(run_path)
    for id in UPPER_CO2_PROFILES
        state = only(filter(s -> s.id == id * "_layer1", job.recipe.states))
        IMAPDOAS.configured_mean(state.prior, state) == 1.0 &&
            IMAPDOAS.configured_sigma(state.prior) ≈ sigma ||
            error("unexpected parsed upper CO2 prior: $id")
    end
    println("Running $output with upper CO2 prior 1.0 ± $sigma from $source")
    flush(stdout)
    seconds = @elapsed run_retrieval(job)
    println("Completed $output in $(round(seconds; digits=1)) s")
    flush(stdout)
end

function main(args)
    length(args) >= 3 && isodd(length(args)) ||
        error("usage: replay_upper_co2_prior.jl SIGMA STAGED_BASE.toml OUT.nc [STAGED_BASE.toml OUT.nc ...]")
    sigma = parse(Float64, first(args))
    for i in 2:2:length(args)
        replay_upper_co2_prior(args[i], args[i+1], sigma)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
