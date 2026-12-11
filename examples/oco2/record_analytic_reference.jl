#!/usr/bin/env julia
# Record the CPU Float64 retrieval of the golden OCO-2 scene with the default
# solver (analytic Jacobians, Catmull–Rom spectral interpolation) as the
# reference that `OCO2GoldenCheck.compare_reference` checks CPU and CUDA runs
# against. Rerun it, and review the differences, whenever the forward model or
# the solver changes the golden fits by design.
#
# usage: julia --project=test examples/oco2/record_analytic_reference.jl [PRODUCT]
# Without PRODUCT the scene is retrieved with run.toml first.
using IMAPDOAS, HDF5
using LinearAlgebra: diag
using SHA: sha256
using TOML

const DIRECTORY = @__DIR__
const REFERENCE = joinpath(DIRECTORY, "analytic_reference.toml")
const RUN = joinpath(DIRECTORY, "run.toml")

"""Tolerances of the CPU and CUDA Float64 comparison, in the reference's units."""
const REFERENCE_TOLERANCES = Dict(
    # State difference in posterior standard deviations.
    "state_posterior_sigma" => 0.01,
    # Relative difference of the posterior standard deviations.
    "posterior_sigma_relative" => 0.01,
    # Absolute difference of the reduced chi-square.
    "reduced_chi_squared_absolute" => 0.01)

file_sha256(path) = bytes2hex(open(sha256, path))

function reference_fits(product)
    fits = Dict{String,Any}[]
    h5open(product) do file
        soundings = file["soundings"]
        for key in sort(collect(keys(soundings))), window in sort(collect(keys(soundings[key])))
            fit = soundings["$key/$window/1"]
            push!(fits, Dict{String,Any}(
                "sounding" => key, "window" => window,
                "sounding_id" => read(attributes(fit)["sounding_id"]),
                "status" => read(attributes(fit)["status"]),
                "names" => read(fit["names"]),
                "state" => read(fit["state"]),
                "posterior_sigma" => sqrt.(diag(read(fit["covariance"]))),
                "reduced_chi_squared" => read(fit["chi2"])))
        end
    end
    return fits
end

function record(product)
    run = read_run(RUN)
    manifest = h5open(product) do file
        a = attributes(file)
        Dict{String,Any}("nonlinear_jacobian" => read(a["nonlinear_jacobian"]),
                         "spectral_interpolation" => read(a["spectral_interpolation"]))
    end
    reference = Dict{String,Any}(
        "reference_version" => 1,
        "precision" => "Float64",
        "backend" => "cpu",
        "solver" => manifest,
        "bundled_files" => Dict(basename(p) => file_sha256(p) for p in (run.scene, run.recipe_path)),
        "tolerances" => REFERENCE_TOLERANCES,
        "fits" => reference_fits(product))
    open(REFERENCE, "w") do io
        println(io, "# CPU Float64 golden OCO-2 fits with the default solver, written by record_analytic_reference.jl.")
        TOML.print(io, reference; sorted=true)
    end
    println("Wrote ", REFERENCE)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        mktempdir() do dir
            run = read_run(RUN)
            job = IMAPDOAS.with_fields(run; output=joinpath(dir, "reference.h5"), backend=CPU(), precision=Float64,
                                       sounding_batch_size=IMAPDOAS.default_sounding_batch_size(CPU()))
            record(run_retrieval(job))
        end
    else
        record(only(ARGS))
    end
end
