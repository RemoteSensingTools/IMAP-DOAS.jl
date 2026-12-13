# One process of tier 3 (throughput.jl starts it pinned to its cores):
#
#   julia -t THREADS --project=examples/cuda throughput_worker.jl CONFIG BARRIER
#
# Warms on the orbit of tier 2, waits until every process is warm, then takes
# the next unclaimed granule from the shared queue (largest first) until none
# is left, once per repetition. Prints one tab-separated line per event,
# starting with EVENT, for throughput.jl. BARRIER is a directory on a local
# disk shared by the processes; products go to a local directory too.
include("common.jl")

"""Seconds between looks at the barrier directory."""
const BARRIER_POLL_S = 0.05
"""First field of an event line."""
const EVENT = "EVENT"

"""Print one event line: `EVENT`, the kind and the fields, separated by tabs."""
event(kind, fields...) = (println(join((EVENT, kind, fields...), '\t')); flush(stdout))

"""Mark this process ready for `tag` and wait until all `n` processes are."""
function wait_for_all(barrier, tag, n)
    touch(joinpath(barrier, "$tag-$(getpid())"))
    while count(startswith("$tag-"), readdir(barrier)) < n
        sleep(BARRIER_POLL_S)
    end
end

"""
Claim granule `i` of repetition `rep` for this process: creating the
directory succeeds in exactly one process; the others see it exist.
"""
claim(barrier, rep, i) = try
    mkdir(joinpath(barrier, "claim-$rep-$i"))
    true
catch err
    claimed_elsewhere(err)
end
claimed_elsewhere(err::Base.IOError) = err.code == Base.UV_EEXIST ? false : throw(err)
claimed_elsewhere(err) = throw(err)

function main(args)
    config, barrier = read_config(args[1]), args[2]
    g, o = config.granules, config.orbit
    products = mktempdir()
    BLAS.set_num_threads(1)
    CUDA.allowscalar(false)
    event("GPU", getpid(), gpu())
    warm = stage_run(config, g.recipe, o.l1b, o.met, joinpath(products, "warm.nc"), o.warmup_frames, g.run_settings)
    run_retrieval(warm)
    rm(warm.output; force=true)
    for rep in 1:g.repetitions
        GC.gc()
        CUDA.synchronize()
        wait_for_all(barrier, "ready-$rep", g.processes)
        event("GO", rep, @sprintf("%.3f", time()))
        stages, measure = stage_timer()
        gc0, bytes0 = Base.gc_num(), Base.gc_bytes()
        for (i, (l1b, met, _)) in enumerate(g.granules)
            claim(barrier, rep, i) || continue
            run = stage_run(config, g.recipe, joinpath(g.directory, l1b), joinpath(g.directory, met),
                            joinpath(products, "granule.nc"), nothing, g.run_settings)
            start = time()
            run_retrieval(run; measure)
            CUDA.synchronize()
            event("GRANULE", rep, l1b, @sprintf("%.3f", start), @sprintf("%.3f", time()), product_slots(run.output))
            rm(run.output; force=true)
        end
        event("PROC", rep, @sprintf("%.3f", (Base.gc_bytes() - bytes0) / BYTES_PER_GB),
              @sprintf("%.3f", (Base.gc_num().total_time - gc0.total_time) / NS_PER_S))
        foreach(((stage, s),) -> event("STAGE", rep, stage, @sprintf("%.3f", s)), stages)
    end
    return 0
end

run_entry(main, ARGS)
