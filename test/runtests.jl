# Runs the test files below, each in a module of its own, so the files share
# no state and their order does not matter. The files are spread over worker
# processes (stdlib Distributed), slowest first, and each file's output is
# printed whole when it finishes.
#
#     Pkg.test()                                  # every file, one job per CPU thread
#     Pkg.test(test_args=["--jobs=1"])            # serially, in one worker
#     Pkg.test(test_args=["priors.jl"])           # one or more files
#     Pkg.test(test_args=["extended"])            # a group of test_groups.jl
#     Pkg.test(test_args=["--optimize=2"])        # workers compile with -O2 (default -O1)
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
ones start at once.
"""
const TEST_FILES = [
    "quality.jl",
    "native_oco.jl",
    "analytic_jacobian.jl",
    "writers_continuum.jl",
    "writers.jl",
    "potassium_detection.jl",
    "frozen_numbers.jl",
    "float32_purity.jl",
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
    "native_blocks.jl",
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
    "acceptance.jl",
    "software_provenance.jl",
]

"""Files in this directory that are not test files: helpers and the CUDA suites."""
const HELPER_FILES = ["runtests.jl", "run_file.jl", "test_groups.jl", "fixtures.jl", "product_checks.jl",
                      "cuda.jl", "cuda_fp32.jl", "footprint_response.jl", "batched_layer_run.jl"]
unlisted = setdiff(filter(endswith(".jl"), readdir(@__DIR__)), TEST_FILES, HELPER_FILES)
isempty(unlisted) || error("add $(unlisted) to TEST_FILES or HELPER_FILES in runtests.jl")

"""Memory of one worker: the largest peak resident set of a test file (3.1 GiB), with margin."""
const MEMORY_PER_JOB_BYTES = round(Int, 3.5 * 2^30)
"""Memory kept for this process and `Pkg.test`'s, which only hand out files and print."""
const MAIN_PROCESS_MEMORY_BYTES = 2^30
"""
A file without a result after this long fails by name, and the others go on.
The slowest file takes about 5 minutes on one core at -O1, 15 in the extended group at -O2.
"""
const FILE_DEADLINE_SECONDS = 60 * 60
"""Workers compile with basic optimizations unless `--optimize=N` asks otherwise (see `run_files`)."""
const DEFAULT_OPTIMIZATION = 1

const JOBS_ARGUMENT = r"^--jobs=(\d+)$"
const OPTIMIZE_ARGUMENT = r"^--optimize=([0-3])$"

"""
Files named in `args`, in the order of `TEST_FILES`, or every test file. Other
arguments must name a test group, the job count or the optimization level.
"""
function selected_files(args)
    option(a) = haskey(TEST_GROUPS, a) || occursin(JOBS_ARGUMENT, a) || occursin(OPTIMIZE_ARGUMENT, a)
    unknown = filter(a -> !(a in TEST_FILES || option(a)), args)
    isempty(unknown) || throw(ArgumentError("unknown test arguments $(unknown); the test files are $(TEST_FILES)"))
    named = filter(in(args), TEST_FILES)
    return isempty(named) ? TEST_FILES : named
end

"""The number of the last argument matching `pattern`, or `default`."""
function number_argument(args, pattern, default)
    given = [parse(Int, m[1]) for m in match.(pattern, args) if m !== nothing]
    return isempty(given) ? default : last(given)
end

"""Jobs requested with `--jobs=N`, else one per CPU thread that fits in memory; at most one per file."""
function job_count(args, files)
    fit = Int((Sys.total_memory() - MAIN_PROCESS_MEMORY_BYTES) ÷ MEMORY_PER_JOB_BYTES)
    return clamp(number_argument(args, JOBS_ARGUMENT, min(Sys.CPU_THREADS, fit)), 1, length(files))
end

"""
Run `files` with `jobs` processes that compile at the `-O` level `optimization`; return
each file's name, outcome and seconds.
"""
function run_files(files, jobs, optimization)
    paths = joinpath.(@__DIR__, files)
    # Workers run with this process's threads, one BLAS thread and its arguments.
    # Nearly all of the suite's time is compiling the type combinations of its
    # recipes, and the tests check results, not speed, so by default workers
    # compile with basic optimizations (-O1): about half the compile time of
    # Julia's default -O2. JET's package analysis (quality.jl) uses Revise,
    # which initializes on a worker only when asked to.
    workers = addprocs(jobs; exeflags=`--threads=$(Threads.nthreads()) -O$optimization`,
                       env=["JULIA_REVISE_WORKER_ONLY" => "1"])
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
                # A worker past the deadline stays busy and leaves the pool;
                # `rmprocs` stops it at the end.
                result = @async remotecall_fetch(run_test_file, pool, path, log)
                timedwait(() -> istaskdone(result), FILE_DEADLINE_SECONDS) === :ok ? fetch(result) :
                    (open(io -> println(io, "no result after $FILE_DEADLINE_SECONDS s"), log, "a"); false)
            catch err   # the worker died (out of memory, say)
                open(io -> (showerror(io, err); println(io)), log, "a")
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
results = run_files(files, job_count(ARGS, files), number_argument(ARGS, OPTIMIZE_ARGUMENT, DEFAULT_OPTIMIZATION))
for r in results
    @printf("%-36s %-6s %8.1f s\n", r.file, r.passed ? "passed" : "FAILED", r.seconds)
end
failed = [r.file for r in results if !r.passed]
isempty(failed) || error("failed test files: ", join(failed, ", "))
