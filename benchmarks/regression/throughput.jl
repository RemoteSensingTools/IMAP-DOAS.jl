# Tier 3 of the regression benchmarks (docs/src/regression.md): the 12 JJA
# granules shared by warmed processes, each pinned to its own cores.
#
#   julia --project=examples/cuda benchmarks/regression/throughput.jl [--config FILE] [--reference FILE] [--record]
#
# Starts one throughput_worker.jl per core set of the configuration with
# `taskset`. The rate of a repetition is all slots divided by the time from
# the common start to the last granule's end. The fastest repetition is
# compared with the recorded one. Products are deleted after each granule.
#
# Exit status: 0 within the timing tolerance, 1 slower, 2 missing input or
# wrong setting, 3 a run failed.
include("common.jl")

"""Seconds between looks at the running workers."""
const WORKER_POLL_S = 1.0

"""
Start the workers, wait for them and return their event lines, split into
fields. If one fails, the others are stopped. Each worker's output goes to
`throughput-p<i>.out` and `.err` in the runs directory.
"""
function run_workers(config, options)
    g = config.granules
    taskset = Sys.which("taskset")
    isnothing(taskset) && throw(SetupError("tier 3 pins its processes with `taskset`, which is not on the PATH"))
    # On a local disk: the processes poll it.
    barrier = mktempdir(; prefix="imapdoas-barrier-")
    worker, project = joinpath(@__DIR__, "throughput_worker.jl"), dirname(Base.active_project())
    logs = [joinpath(mkpath(config.runs), "throughput-p$i") for i in 1:g.processes]
    processes = map(1:g.processes) do i
        cmd = `$taskset -c $(g.core_sets[i]) $(Base.julia_cmd()) -t $(g.threads) --startup-file=no --project=$project $worker $(options.config) $barrier`
        run(pipeline(addenv(cmd, "OPENBLAS_NUM_THREADS" => "1"); stdout="$(logs[i]).out", stderr="$(logs[i]).err"); wait=false)
    end
    while any(process_running, processes)
        any(p -> process_exited(p) && !success(p), processes) && (foreach(kill, filter(process_running, processes)); break)
        sleep(WORKER_POLL_S)
    end
    foreach(wait, processes)
    failed = ["$(logs[i]).err" for (i, p) in enumerate(processes) if !success(p)]
    isempty(failed) || error("a throughput worker failed; the others were stopped. See " * join(failed, ", "))
    return [split(line, '\t')[2:end] for log in logs for line in eachline("$log.out") if startswith(line, "EVENT\t")]
end

"""Rate, allocation, garbage collection and stage sums of each repetition."""
function repetitions(events, config)
    map(1:config.granules.repetitions) do rep
        of(kind) = [e[3:end] for e in events if e[1] == kind && parse(Int, e[2]) == rep]
        go = minimum(parse(Float64, e[1]) for e in of("GO"))
        granules = of("GRANULE")  # l1b, start, end, slots
        wall = maximum(parse(Float64, e[3]) for e in granules) - go
        slots = sum(parse(Int, e[4]) for e in granules)
        stages = Dict{String,Float64}()
        foreach(e -> stages[e[1]] = get(stages, e[1], 0.0) + parse(Float64, e[2]), of("STAGE"))
        procs = of("PROC")  # host GB, GC seconds
        (; wall_s=wall, slots, granules=length(granules), slots_per_s=slots / wall,
         host_alloc_GB=sum(parse(Float64, e[1]) for e in procs),
         gc_fraction=sum(parse(Float64, e[2]) for e in procs) / (config.granules.processes * wall), stages)
    end
end

"""The GPU description the first worker reported."""
worker_gpu(events) = first(e[3] for e in events if e[1] == "GPU")

function main(args)
    options = parse_options(args)
    config = read_config(options.config)
    g, o = config.granules, config.orbit
    recipe = config.recipes[g.recipe]
    require_files([o.l1b, o.met], "warm-up orbit input")
    require_files([joinpath(g.directory, f) for (l1b, met, _) in g.granules for f in (l1b, met)], "granule")
    require_files([recipe.recipe; recipe.run_template; collect(values(config.spectroscopy))], "recipe or spectroscopy file")
    reference = read_reference(options.reference)
    recorded = get(reference, "granules", nothing)
    isnothing(recorded) && !options.record &&
        throw(SetupError("no recorded granule throughput in $(options.reference); run with --record"))
    # The driver leaves the GPU to the workers: no CUDA context here.
    println("throughput benchmark: ", revision(), "; ", host(), "; ", now())
    println("  config ", config.path, "; ", g.processes, " processes × ", g.threads, " threads; recipe ", g.recipe,
            "; ", length(g.granules), " granules in ", g.directory)
    events = run_workers(config, options)
    reps = repetitions(events, config)
    println("  GPU: ", worker_gpu(events))
    expected = sum(last, g.granules)
    for (k, r) in enumerate(reps)
        @printf("  repetition %d: %d granules, %d slots in %.1f s = %.1f slots/s; host %.1f GB, GC %.2f of the process time\n",
                k, r.granules, r.slots, r.wall_s, r.slots_per_s, r.host_alloc_GB, r.gc_fraction)
        r.slots == expected || println("  repetition $k processed $(r.slots) slots, the configuration lists $expected")
    end
    best = argmax(r -> r.slots_per_s, reps)
    if options.record
        reference["granules"] = Dict{String,Any}(
            "slots" => best.slots, "slots_per_s" => round(best.slots_per_s; digits=RECORDED_DIGITS),
            "repetitions_slots_per_s" => [round(r.slots_per_s; digits=RECORDED_DIGITS) for r in reps],
            "host_alloc_GB" => round(best.host_alloc_GB; digits=RECORDED_DIGITS),
            "gc_fraction" => round(best.gc_fraction; digits=FRACTION_DIGITS),
            "stages" => Dict(k => round(v; digits=RECORDED_DIGITS) for (k, v) in best.stages),
            "revision" => revision(), "machine" => "$(host()); $(worker_gpu(events))", "date" => string(now()),
            "processes" => g.processes, "threads" => g.threads, "timing_tolerance" => config.timing_tolerance)
        write_reference(options.reference, reference)
        println("recorded the reference in ", options.reference)
        return 0
    end
    rate = throughput_verdict(best.slots_per_s, recorded["slots_per_s"], config.timing_tolerance)
    @printf("  fastest repetition: %.1f slots/s, reference %.1f (ratio %.3f): %s\n",
            best.slots_per_s, recorded["slots_per_s"], rate.ratio, rate.verdict)
    @printf("  host allocation: %.1f GB, reference %.1f GB; GC fraction %.2f, reference %.2f\n",
            best.host_alloc_GB, recorded["host_alloc_GB"], best.gc_fraction, recorded["gc_fraction"])
    print_stages(best.stages, recorded["stages"])
    passed = !rate.slower && best.slots == expected
    println(passed ? "RESULT: throughput within the tolerance" : "RESULT: FAILED (see above)")
    return passed ? 0 : 1
end

run_entry(main, ARGS)
