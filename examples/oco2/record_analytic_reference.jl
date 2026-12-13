#!/usr/bin/env julia
# Record the CPU Float64 retrieval of the golden OCO-2 scene with the default
# solver (analytic Jacobians, Catmull–Rom spectral interpolation) as the
# reference that `OCO2GoldenCheck.compare_reference` checks CPU and CUDA runs
# against. Rerun it, and review the differences, whenever the forward model or
# the solver changes the golden fits by design.
#
# usage: julia --project=test examples/oco2/record_analytic_reference.jl [PRODUCT]
# Without PRODUCT the scene is retrieved with run.toml first.
using IMAPDOAS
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

const FORMAT = IMAPDOAS.RetrievalIO.CDF5()

# Every fit of the product, row by row (`sounding` is the 1-based row) and fit group by fit group.
function reference_fits(product)
    fits = Dict{String,Any}[]
    ids = IMAPDOAS.RetrievalIO.read_variable(FORMAT, product, "sounding_id")
    groups = sort(IMAPDOAS.text_list(IMAPDOAS.RetrievalIO.read_attributes(FORMAT, product)["fit_groups"]))
    stored = Dict(g => read_fit(FORMAT, product, collect(eachindex(ids)), g) for g in groups)
    for row in eachindex(ids), window in groups
        fit = stored[window][row]
        isnothing(fit) && continue
        push!(fits, Dict{String,Any}(
            "sounding" => string(row), "window" => window, "sounding_id" => ids[row], "status" => fit.status,
            "names" => fit.names, "state" => fit.state, "posterior_sigma" => Float64.(fit.posterior_sigma),
            "reduced_chi_squared" => Float64(fit.chi2)))
    end
    return fits
end

function record(product)
    run = read_run(RUN)
    a = IMAPDOAS.RetrievalIO.read_attributes(FORMAT, product)
    manifest = Dict{String,Any}("nonlinear_jacobian" => a["nonlinear_jacobian"],
                                "spectral_interpolation" => a["spectral_interpolation"])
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
            job = IMAPDOAS.with_fields(run; output=joinpath(dir, "reference.nc"), backend=CPU(), precision=Float64,
                                       sounding_batch_size=IMAPDOAS.default_sounding_batch_size(CPU()))
            record(run_retrieval(job))
        end
    else
        record(only(ARGS))
    end
end
