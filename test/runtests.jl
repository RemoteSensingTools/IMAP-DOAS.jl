# Runs the test files below, each in a module of its own, so the files share
# no state and their order does not matter. With more than one job the files
# are spread over worker processes (stdlib Distributed), slowest first, and
# each file's output is printed whole when it finishes.
#
#     Pkg.test()                                  # every file, one job per CPU thread
#     Pkg.test(test_args=["--jobs=1"])            # serially, in this process
#     Pkg.test(test_args=["priors.jl"])           # one or more files
#     Pkg.test(test_args=["extended"])            # a group of test_groups.jl
#
# README.md in this directory maps each principle the suite checks to its file.
using Distributed: WorkerPool, addprocs, remotecall_fetch, remotecall_wait, rmprocs
using LinearAlgebra: BLAS
using Printf: @printf

include("run_file.jl")
include("test_groups.jl")

"""
Test files: quality.jl first, so that its JET analysis of the package sees no
methods added by other test files; then slowest first, so that the longest
ones start at once.
"""
const TEST_FILES = [
    "quality.jl",
    "analytic_jacobian.jl",
    "analytic_fits.jl",
    "jacobian_choice.jl",
    "native_oco.jl",
    "width.jl",
    "writers_continuum.jl",
    "stacked_retrieval.jl",
    "historical_sif.jl",
    "potassium_detection.jl",
    "writers_scenarios.jl",
    "profile_prior.jl",
    "golden_oco2.jl",
    "batched_layer_optics.jl",
    "model.jl",
    "native_sequence_checkpoint.jl",
    "fire.jl",
    "truth_recovery.jl",
    "writers_native.jl",
    "screened_retrieval.jl",
    "writers.jl",
    "continuum_polynomial.jl",
    "effective_surface_emission.jl",
    "effective_oxygen_pressure.jl",
    "sequence_priors.jl",
    "model_comparison.jl",
    "solar.jl",
    "writers_quick_potassium.jl",
    "isotopologues.jl",
    "recipe_snapshot.jl",
    "prior_audit.jl",
    "absorption.jl",
    "column_ratios.jl",
    "archived_oco_subcolumns.jl",
    "solar_stretch.jl",
    "potassium.jl",
    "profile_modes_physics.jl",
    "direct_sun_recovery.jl",
    "transport.jl",
    "spectral_shapes.jl",
    "trial_design.jl",
    "priors.jl",
    "providers.jl",
    "example_recipes.jl",
    "prepared_retrieval.jl",
    "wavelength_calibration.jl",
    "scene_fields.jl",
    "direct_sun.jl",
    "continuum_model.jl",
    "physical_priors.jl",
    "quick_potassium.jl",
    "layer_optics.jl",
    "components.jl",
    "fire_footprints.jl",
    "l1b_operation_mode.jl",
    "acceptance.jl",
    "source_references.jl",
    "software_provenance.jl",
]

"""Files in this directory that are not test files: helpers and the CUDA suites."""
const HELPER_FILES = ["runtests.jl", "run_file.jl", "test_groups.jl", "fixtures.jl", "columnar_equivalence.jl",
                      "cuda.jl", "cuda_fp32.jl", "footprint_response.jl", "batched_layer_run.jl"]
unlisted = setdiff(filter(endswith(".jl"), readdir(@__DIR__)), TEST_FILES, HELPER_FILES)
isempty(unlisted) || error("add $(unlisted) to TEST_FILES or HELPER_FILES in runtests.jl")

"""Memory of one worker: the largest peak resident set of a test file (3.1 GiB), with margin."""
const MEMORY_PER_JOB_BYTES = round(Int, 3.5 * 2^30)

const JOBS_ARGUMENT = r"^--jobs=(\d+)$"

"""Files named in `args`, or every test file. Other arguments must name a test group or the job count."""
function selected_files(args)
    named = filter(endswith(".jl"), args)
    unknown = filter(a -> !(a in TEST_FILES || haskey(TEST_GROUPS, a) || occursin(JOBS_ARGUMENT, a)), args)
    isempty(unknown) || throw(ArgumentError("unknown test arguments $(unknown); the test files are $(TEST_FILES)"))
    return isempty(named) ? TEST_FILES : named
end

"""Jobs requested with `--jobs=N`, else one per CPU thread that fits in memory; at most one per file."""
function job_count(args, files)
    requested = [parse(Int, m[1]) for m in match.(JOBS_ARGUMENT, args) if m !== nothing]
    jobs = isempty(requested) ? min(Sys.CPU_THREADS, Int(Sys.total_memory() ÷ MEMORY_PER_JOB_BYTES)) : last(requested)
    return clamp(jobs, 1, length(files))
end

"""Run `files` with `jobs` processes; return each file's name, outcome and seconds."""
function run_files(files, jobs)
    paths = joinpath.(@__DIR__, files)
    if jobs == 1
        return map(files, paths) do file, path
            seconds = @elapsed passed = run_test_file(path)
            (; file, passed, seconds)
        end
    end
    # Workers run with this process's threads, one BLAS thread and its arguments.
    # JET's package analysis (quality.jl) uses Revise, which initializes on a
    # worker only when asked to.
    workers = addprocs(jobs; exeflags="--threads=$(Threads.nthreads())", env=["JULIA_REVISE_WORKER_ONLY" => "1"])
    pool = WorkerPool(workers)
    setup = quote
        include($(joinpath(@__DIR__, "run_file.jl")))
        using LinearAlgebra: BLAS
        BLAS.set_num_threads(1)
        append!(empty!(ARGS), $ARGS)
    end
    try
        foreach(w -> remotecall_wait(Core.eval, w, Main, setup), workers)
        logs = mktempdir()
        return asyncmap(files, paths; ntasks=jobs) do file, path
            log = joinpath(logs, file * ".log")
            seconds = @elapsed passed = try
                remotecall_fetch(run_test_file, pool, path, log)
            catch err   # the worker died (out of memory, say)
                open(io -> showerror(io, err), log, "a")
                false
            end
            # One call, so the blocks of two files do not interleave.
            print(stdout, "━━ ", file, "\n", read(log, String))
            (; file, passed, seconds)
        end
    finally
        rmprocs(workers)
    end
end

# One BLAS thread everywhere, so a file computes the same serially and in parallel.
BLAS.set_num_threads(1)
files = selected_files(ARGS)
results = run_files(files, job_count(ARGS, files))
for r in results
    @printf("%-36s %-6s %8.1f s\n", r.file, r.passed ? "passed" : "FAILED", r.seconds)
end
failed = [r.file for r in results if !r.passed]
isempty(failed) || error("failed test files: ", join(failed, ", "))
