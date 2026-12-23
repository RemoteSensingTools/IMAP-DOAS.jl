# Runs the test files below, each in a module of its own, so the files share
# no state and their order does not matter. The files are spread over worker
# processes (stdlib Distributed), slowest first, and each file's output is
# printed whole when it finishes. A tuple of files runs in order on one
# worker, so the later files reuse the code the earlier ones compiled.
#
#     Pkg.test()                                  # every file, one job per CPU thread
#     Pkg.test(test_args=["--jobs=1"])            # serially, in one worker
#     Pkg.test(test_args=["priors.jl"])           # one or more files
#     Pkg.test(test_args=["extended"])            # a group of test_groups.jl
#     Pkg.test(test_args=["--optimize=2"])        # workers compile with -O2 (default -O1)
#     Pkg.test(test_args=["--shard=1/2"])         # the first of two halves of the files
#
# README.md in this directory maps each principle the suite checks to its file.
using Distributed: WorkerPool, addprocs, remotecall_fetch, remotecall_wait, rmprocs
using LinearAlgebra: BLAS
using Printf: @printf

# Workers run `run_test_file`; the name must exist here to be called there.
include("run_file.jl")
include("test_groups.jl")

"""
Test files: quality.jl first, so that its JET analysis of the package sees no
methods added by other test files; then slowest first, so that the longest
ones start at once. A tuple runs on one worker in order: frozen_numbers.jl
evaluates the Float32 designs whose compilation float32_purity.jl inspects,
and native_sif_recipe.jl reads through the reader native_blocks.jl compiles.
"""
const TEST_FILES = [
    "quality.jl",
    "native_oco.jl",
    "analytic_jacobian.jl",
    "writers_continuum.jl",
    "writers.jl",
    "potassium_detection.jl",
    ("float32_purity.jl", "frozen_numbers.jl"),
    "golden_oco2.jl",
    "model.jl",
    "historical_sif.jl",
    "batched_layer_optics.jl",
    "stacked_retrieval.jl",
    "analytic_fits.jl",
    "profile_prior.jl",
    "native_sequence_checkpoint.jl",
    "continuum_polynomial.jl",
    "sequence_priors.jl",
    "writers_native.jl",
    "solar_stretch.jl",
    "atmospheric_velocity.jl",
    "solar.jl",
    "direct_sun.jl",
    "truth_recovery.jl",
    "transport.jl",
    "width.jl",
    "profile_modes_physics.jl",
    "wavelength_calibration.jl",
    "jacobian_choice.jl",
    "effective_oxygen_pressure.jl",
    "archived_oco_subcolumns.jl",
    "priors.jl",
    ("native_blocks.jl", "native_sif_recipe.jl"),
    "spectral_shapes.jl",
    "example_recipes.jl",
    "isotopologues.jl",
    "providers.jl",
    "fire.jl",
    "potassium.jl",
    "continuum_model.jl",
    "scene_fields.jl",
    "effective_surface_emission.jl",
    "absorption.jl",
    "quick_potassium.jl",
    "trial_design.jl",
    "column_ratios.jl",
    "prepared_retrieval.jl",
    "physical_priors.jl",
    "fire_footprints.jl",
    "host_pipeline.jl",
    "components.jl",
    "recipe_snapshot.jl",
    "l1b_operation_mode.jl",
    "source_references.jl",
    "layer_optics.jl",
    "command_line.jl",
    "hydrostatic_layers.jl",
    "acceptance.jl",
    "software_provenance.jl",
]

"""Files in this directory that are not test files: helpers and the CUDA suites."""
const HELPER_FILES = ["runtests.jl", "run_file.jl", "test_groups.jl", "fixtures.jl", "product_checks.jl",
                      "cuda.jl", "cuda_fp32.jl", "footprint_response.jl", "batched_layer_run.jl"]
"""The files of an entry of `TEST_FILES`, in order."""
job_files(file::String) = [file]
job_files(files::Tuple) = collect(files)
"""Every test file."""
const ALL_TEST_FILES = reduce(vcat, job_files.(TEST_FILES))
unlisted = setdiff(filter(endswith(".jl"), readdir(@__DIR__)), ALL_TEST_FILES, HELPER_FILES)
isempty(unlisted) || error("add $(unlisted) to TEST_FILES or HELPER_FILES in runtests.jl")

"""Memory of one worker: the largest peak resident set of a test file (3.1 GiB), with margin."""
const MEMORY_PER_JOB_BYTES = round(Int, 3.5 * 2^30)
"""Memory kept for this process and `Pkg.test`'s, which only hand out files and print."""
const MAIN_PROCESS_MEMORY_BYTES = 2^30
"""
A job without a result after this long fails its files by name, and the others go on.
The slowest job takes about 5 minutes on one core at -O1, 15 in the extended group at -O2.
"""
const JOB_DEADLINE_SECONDS = 60 * 60
"""Workers compile with basic optimizations unless `--optimize=N` asks otherwise (see `run_files`)."""
const DEFAULT_OPTIMIZATION = 1

const JOBS_ARGUMENT = r"^--jobs=(\d+)$"
const OPTIMIZE_ARGUMENT = r"^--optimize=([0-3])$"
const SHARD_ARGUMENT = r"^--shard=(\d+)/(\d+)$"

"""
Jobs of the files named in `args`, in the order of `TEST_FILES`, or of every
test file; a job is the files one worker runs in order. Other arguments must
name a test group, the job count, the optimization level or a shard.
"""
function selected_jobs(args)
    option(a) = haskey(TEST_GROUPS, a) || any(p -> occursin(p, a), (JOBS_ARGUMENT, OPTIMIZE_ARGUMENT, SHARD_ARGUMENT))
    unknown = filter(a -> !(a in ALL_TEST_FILES || option(a)), args)
    isempty(unknown) || throw(ArgumentError("unknown test arguments $(unknown); the test files are $(ALL_TEST_FILES)"))
    named = any(in(ALL_TEST_FILES), args) ? args : ALL_TEST_FILES
    return shard(args, filter(!isempty, [filter(in(named), job_files(entry)) for entry in TEST_FILES]))
end

"""Every `n`-th of `jobs` from the `k`-th with `--shard=k/n`: the slowest come first, so the `n` shards take about as long."""
function shard(args, jobs)
    given = filter(!isnothing, match.(SHARD_ARGUMENT, args))
    isempty(given) && return jobs
    k, n = parse.(Int, last(given).captures)
    1 <= k <= n || throw(ArgumentError("--shard=k/n needs k from 1 to n"))
    return jobs[k:n:end]
end

"""The number of the last argument matching `pattern`, or `default`."""
function number_argument(args, pattern, default)
    given = [parse(Int, m[1]) for m in match.(pattern, args) if m !== nothing]
    return isempty(given) ? default : last(given)
end

"""Workers requested with `--jobs=N`, else one per CPU thread that fits in memory; at most one per job."""
function job_count(args, jobs)
    fit = Int((Sys.total_memory() - MAIN_PROCESS_MEMORY_BYTES) ÷ MEMORY_PER_JOB_BYTES)
    return clamp(number_argument(args, JOBS_ARGUMENT, min(Sys.CPU_THREADS, fit)), 1, length(jobs))
end

"""
Run `jobs`, each a list of files for one worker, with `workers` processes that
compile at the `-O` level `optimization`; return each file's name, outcome and seconds.
"""
function run_files(jobs, workers, optimization)
    # Workers run with this process's threads, one BLAS thread and its arguments.
    # Nearly all of the suite's time is compiling the type combinations of its
    # recipes, and the tests check results, not speed, so by default workers
    # compile with basic optimizations (-O1): about half the compile time of
    # Julia's default -O2. JET's package analysis (quality.jl) uses Revise,
    # which initializes on a worker only when asked to.
    procs = addprocs(workers; exeflags=`--threads=$(Threads.nthreads()) -O$optimization`,
                     env=["JULIA_REVISE_WORKER_ONLY" => "1"])
    pool = WorkerPool(procs)
    setup = quote
        include($(joinpath(@__DIR__, "run_file.jl")))
        using LinearAlgebra: BLAS
        BLAS.set_num_threads(1)
        append!(empty!(ARGS), $ARGS)
    end
    try
        foreach(w -> remotecall_wait(Core.eval, w, Main, setup), procs)
        dir = mktempdir()
        results = asyncmap(jobs; ntasks=workers) do files
            paths, logs = joinpath.(@__DIR__, files), joinpath.(dir, files .* ".log")
            seconds = @elapsed outcomes = try
                # A worker past the deadline stays busy and leaves the pool;
                # `rmprocs` stops it at the end.
                result = @async remotecall_fetch(run_test_files, pool, paths, logs)
                timedwait(() -> istaskdone(result), JOB_DEADLINE_SECONDS) === :ok ? fetch(result) :
                    failed_job(logs, "no result after $JOB_DEADLINE_SECONDS s")
            catch err   # the worker died (out of memory, say)
                failed_job(logs, sprint(showerror, err))
            end
            # One call per file, so the blocks of two files do not interleave.
            foreach((file, log) -> print(stdout, "━━ ", file, "\n", read(log, String)), files, logs)
            [(; file, o.passed, seconds=something(o.seconds, seconds)) for (file, o) in zip(files, outcomes)]
        end
        return reduce(vcat, results)
    finally
        rmprocs(procs)
    end
end

"""Append `message` to the log of every file of a job that gave no result; each failed, timed by the job."""
function failed_job(logs, message)
    foreach(log -> open(io -> println(io, message), log, "a"), logs)
    return [(passed=false, seconds=nothing) for _ in logs]
end

# One BLAS thread everywhere, so a file computes the same serially and in parallel.
BLAS.set_num_threads(1)
jobs = selected_jobs(ARGS)
results = run_files(jobs, job_count(ARGS, jobs), number_argument(ARGS, OPTIMIZE_ARGUMENT, DEFAULT_OPTIMIZATION))
for r in results
    @printf("%-36s %-6s %8.1f s\n", r.file, r.passed ? "passed" : "FAILED", r.seconds)
end
failed = [r.file for r in results if !r.passed]
isempty(failed) || error("failed test files: ", join(failed, ", "))
