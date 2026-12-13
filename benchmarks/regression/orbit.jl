# Tier 2 of the regression benchmarks (docs/src/regression.md): one OCO-2
# orbit through every configured recipe on `cuda_footprint`, Float32.
#
#   julia -t 16 --project=examples/cuda benchmarks/regression/orbit.jl [--config FILE] [--reference FILE] [--record]
#
# Each recipe runs once on a few frames to compile, then `repetitions` times on
# the whole orbit. The last product is compared variable by variable with the
# recorded reference product, identified by its SHA-256. A product that
# differs is reported per state in posterior σ, with the flag changes. The
# fastest repetition is compared with the recorded throughput.
#
# Exit status: 0 identical and within the tolerances, 1 otherwise, 2 missing
# input or wrong setting, 3 a run failed. `--record` stores the products (by
# SHA-256 under the configured references directory) and timings as the new
# reference.
include("common.jl")

"""Time `name` on the orbit; returns the fastest repetition and the product path."""
function orbit_run(config, name)
    o = config.orbit
    product = joinpath(config.runs, "orbit-$name.nc")
    warm = stage_run(config, name, o.l1b, o.met, joinpath(config.runs, "warm-$name.nc"), o.warmup_frames, o.run_settings)
    run_retrieval(warm)
    rm(warm.output; force=true)
    run = stage_run(config, name, o.l1b, o.met, product, nothing, o.run_settings)
    timings = [timed_run(run) for _ in 1:o.repetitions]
    foreach(t -> @printf("  repetition: %.1f s, %d slots, %.1f slots/s, host %.1f GB, GC %.2f\n",
                         t.wall_s, t.slots, t.slots_per_s, t.host_alloc_GB, t.gc_fraction), timings)
    return argmax(t -> t.slots_per_s, timings), product
end

"""
The recorded reference product of `name`, after checking that it exists and
has the recorded SHA-256. Checked before the long runs start.
"""
function reference_product(name, recorded)
    reference = expanduser(recorded["product"])
    isfile(reference) || throw(SetupError("reference product of `$name` is missing: $reference"))
    sha = file_sha256(reference)
    sha == recorded["sha256"] ||
        throw(SetupError("reference product $reference of `$name` has SHA-256 $sha, not the recorded $(recorded["sha256"])"))
    return reference
end

"""Compare the product of `name` with its recorded reference; `true` when identical."""
function check_product(name, product, reference)
    c = compare_products(reference, product)
    if c.identical
        println("  product: all $(c.compared) variables identical to $reference")
        println("  run provenance attributes not compared: ", join(c.provenance, ", "))
        return true
    end
    println("  product DIFFERS from $reference")
    isempty(c.differ) || println("  variables that differ: ", join(c.differ, ", "))
    isempty(c.layouts) || println("  variables whose type, dimensions or attributes differ: ", join(c.layouts, ", "))
    isempty(c.attributes) || println("  global attributes that differ: ", join(c.attributes, ", "))
    isempty(c.only_reference) || println("  only in the reference: ", join(c.only_reference, ", "))
    isempty(c.only_candidate) || println("  only in the new product: ", join(c.only_candidate, ", "))
    worst = sigma_report(stdout, reference, product)
    @printf("  largest state difference: %.3e σ of the reference posterior\n", worst)
    println("  If the change is intended, run again with --record and commit benchmarks/regression/reference.toml.")
    return false
end

"""
Compare a timing with the recorded one; `true` unless it is slower beyond
the timing tolerance or allocates more on the host beyond the allocation
tolerance.
"""
function check_timing(timing, recorded, config)
    # A product recorded by another run (the products of step 3) comes without a timing.
    haskey(recorded, "slots_per_s") || (println("  throughput: no recorded timing; run with --record"); return false)
    rate = throughput_verdict(timing.slots_per_s, recorded["slots_per_s"], config.timing_tolerance)
    alloc = timing.host_alloc_GB / recorded["host_alloc_GB"]
    @printf("  throughput: %.1f slots/s, reference %.1f (ratio %.3f): %s\n",
            timing.slots_per_s, recorded["slots_per_s"], rate.ratio, rate.verdict)
    @printf("  host allocation: %.1f GB, reference %.1f GB (ratio %.3f, tolerance %.2f)\n",
            timing.host_alloc_GB, recorded["host_alloc_GB"], alloc, config.allocation_tolerance)
    @printf("  GC fraction: %.2f, reference %.2f\n", timing.gc_fraction, recorded["gc_fraction"])
    print_stages(timing.stages, recorded["stages"])
    return !rate.slower && alloc <= 1 + config.allocation_tolerance
end

"""
The reference entry of a recipe run: its product, stored under the
references directory by SHA-256, and its timing.
"""
function recorded_entry(config, name, product, timing)
    sha = file_sha256(product)
    stored = joinpath(mkpath(config.references), "orbit-$name-$(first(sha, SHA_PREFIX_DIGITS)).nc")
    isfile(stored) && file_sha256(stored) == sha || cp(product, stored; force=true)
    return Dict{String,Any}("product" => contractuser(stored), "sha256" => sha, "slots" => timing.slots,
                            "slots_per_s" => round(timing.slots_per_s; digits=RECORDED_DIGITS),
                            "host_alloc_GB" => round(timing.host_alloc_GB; digits=RECORDED_DIGITS),
                            "gc_fraction" => round(timing.gc_fraction; digits=FRACTION_DIGITS),
                            "wall_s" => round(timing.wall_s; digits=FRACTION_DIGITS),
                            "stages" => Dict(k => round(v; digits=RECORDED_DIGITS) for (k, v) in timing.stages))
end

"""Whether a recording run replaces a reference that failed its check with `err`: only a missing or changed product."""
replaceable(err::SetupError, record) = record
replaceable(err, record) = false

"""
The reference products of the recipes, checked before any run: a recipe
without one fails unless the run records. With `--record`, a reference that
is missing or changed is reported and replaced.
"""
function reference_products(recorded, recipes, record)
    references = Dict{String,String}()
    for name in recipes
        if !haskey(recorded, name)
            record || throw(SetupError("no recorded reference for recipe `$name`; run with --record"))
            continue
        end
        try
            references[name] = reference_product(name, recorded[name])
        catch err
            replaceable(err, record) || rethrow()
            println("  ", sprint(showerror, err), "; recording a new one")
        end
    end
    return references
end

function main(args)
    options = parse_options(args)
    config = read_config(options.config)
    o = config.orbit
    require_files([o.l1b, o.met], "orbit input")
    require_files([[config.recipes[n].recipe for n in o.recipes]; [config.recipes[n].run_template for n in o.recipes];
                   collect(values(config.spectroscopy))], "recipe or spectroscopy file")
    Threads.nthreads() == o.threads ||
        throw(SetupError("the orbit benchmark is recorded with $(o.threads) Julia threads; start julia with -t $(o.threads)"))
    reference = read_reference(options.reference)
    recorded = get(reference, "orbit", Dict{String,Any}())
    references = reference_products(recorded, o.recipes, options.record)
    BLAS.set_num_threads(1)
    CUDA.allowscalar(false)
    println("orbit benchmark: ", revision(), "; ", machine(), "; ", now())
    println("  config ", config.path, "; reference ", options.reference, "; L1B ", o.l1b)
    passed, entries = true, Dict{String,Any}()
    for name in o.recipes
        println("recipe ", name, " (", config.recipes[name].recipe, ")")
        timing, product = orbit_run(config, name)
        if haskey(references, name)
            identical = check_product(name, product, references[name])
            fast = check_timing(timing, recorded[name], config)
            passed &= identical & fast
        end
        options.record && (entries[name] = recorded_entry(config, name, product, timing))
    end
    if options.record
        reference["orbit"] = merge(recorded, entries)
        reference["orbit_recorded"] = Dict("revision" => revision(), "machine" => machine(), "date" => string(now()),
                                           "l1b" => contractuser(o.l1b), "timing_tolerance" => config.timing_tolerance,
                                           "allocation_tolerance" => config.allocation_tolerance)
        write_reference(options.reference, reference)
        println("recorded the reference in ", options.reference)
        return 0
    end
    println(passed ? "RESULT: every product identical, throughput within the tolerance" : "RESULT: FAILED (see above)")
    return passed ? 0 : 1
end

run_entry(main, ARGS)
