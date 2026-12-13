# Shared pieces of the GPU regression benchmarks, tiers 2 and 3
# (docs/src/regression.md): the configuration and the recorded reference as
# typed values, a native run staged from a recipe and run template of this
# repository, one timed run, and the comparison of two products and of two
# timings. orbit.jl, throughput.jl and throughput_worker.jl include this file.
using IMAPDOAS, InstrumentOperator, CUDA, LinearAlgebra, Printf, Statistics, TOML, Dates
using SHA: sha256

const RIO = IMAPDOAS.RetrievalIO
"""Format of the products the run templates write (`[product] format = "netcdf"`)."""
const PRODUCT_FORMAT = RIO.CDF5()
const REPOSITORY = normpath(joinpath(@__DIR__, "..", ".."))
const DEFAULT_CONFIG = joinpath(@__DIR__, "config.toml")
const DEFAULT_REFERENCE = joinpath(@__DIR__, "reference.toml")
"""Exit status when an input is missing or a setting is wrong (a failed comparison exits with 1)."""
const SETUP_ERROR_STATUS = 2
"""Exit status when a run fails with an error."""
const RUN_ERROR_STATUS = 3
"""Quantile of the state differences reported besides their maximum."""
const REPORTED_QUANTILE = 0.999
"""Bytes per gigabyte of the reported host allocation."""
const BYTES_PER_GB = 1e9
"""Nanoseconds per second."""
const NS_PER_S = 1e9
"""Decimal digits of the recorded rates, allocations and stage sums (slots/s, GB, s)."""
const RECORDED_DIGITS = 1
"""Decimal digits of the recorded wall times and fractions."""
const FRACTION_DIGITS = 3
"""Hex digits of a product's SHA-256 in the name it is stored under."""
const SHA_PREFIX_DIGITS = 12
"""
Global product attributes that record where and when a run ran, not what it
computed: they differ between any two runs and are not compared.
"""
const RUN_PROVENANCE = ("date_created", "imapdoas_source_sha256", "recipe_directory", "recipe_path", "solar_band_paths")

"""A missing input or a wrong setting: printed as one message, without a stack trace."""
struct SetupError <: Exception
    message::String
end
Base.showerror(io::IO, e::SetupError) = print(io, e.message)

"""Exit status of a failed entry script: a `SetupError` prints its message, any other error its stack trace."""
setup_status(err::SetupError) = (println(stderr, "benchmark setup: ", err.message); SETUP_ERROR_STATUS)
setup_status(err) = (Base.display_error(stderr, err, catch_backtrace()); RUN_ERROR_STATUS)

"""Run `main(args)` and exit with its status, with 2 after a `SetupError` and 3 after any other error."""
run_entry(main, args) = exit(try
    main(args)
catch err
    setup_status(err)
end)

#### Configuration

"""A path written in a configuration file: `~` is the home directory, a relative path is relative to the file."""
config_path(path::AbstractString, directory) = (p = expanduser(path); isabspath(p) ? normpath(p) : normpath(joinpath(directory, p)))

"""The value of `key` in `table`, or a `SetupError` that names the file and table."""
function setting(table, key, where)
    haskey(table, key) || throw(SetupError("$where has no `$key`"))
    return table[key]
end

"""A recipe of this repository and the run template it is run with."""
struct BenchmarkRecipe
    recipe::String
    run_template::String
end

"""Tier 2: one orbit, run `repetitions` times per recipe after a warm-up on a few frames."""
struct OrbitBenchmark
    l1b::String
    met::String
    recipes::Vector{String}
    warmup_frames::UnitRange{Int}
    repetitions::Int
    threads::Int
    run_settings::Dict{String,Any}
end

"""Tier 3: granules shared by processes pinned to their own cores, each warmed on the orbit of tier 2."""
struct GranuleBenchmark
    directory::String
    granules::Vector{Tuple{String,String,Int}}
    recipe::String
    repetitions::Int
    processes::Int
    threads::Int
    core_sets::Vector{String}
    run_settings::Dict{String,Any}
end

"""Data and settings of the GPU regression benchmarks, read from config.toml."""
struct BenchmarkConfig
    path::String
    spectroscopy::Dict{String,String}
    recipes::Dict{String,BenchmarkRecipe}
    orbit::OrbitBenchmark
    granules::GranuleBenchmark
    runs::String
    references::String
    timing_tolerance::Float64
    allocation_tolerance::Float64
end

"""Read the benchmark configuration at `path`."""
function read_config(path)
    isfile(path) || throw(SetupError("no benchmark configuration at $path"))
    toml, dir = TOML.parsefile(path), dirname(abspath(path))
    file(p) = config_path(p, dir)
    spectroscopy = Dict(String(k) => file(v) for (k, v) in setting(toml, "spectroscopy", path))
    recipes = Dict(String(k) => BenchmarkRecipe(file(setting(v, "recipe", "[recipes.$k]")), file(setting(v, "run", "[recipes.$k]")))
                   for (k, v) in setting(toml, "recipes", path))
    o = setting(toml, "orbit", path)
    frames = setting(o, "warmup_frames", "[orbit]")
    length(frames) == 2 || throw(SetupError("[orbit] warmup_frames is [first, last] in $path"))
    first_frame, last_frame = frames
    orbit = OrbitBenchmark(file(setting(o, "l1b", "[orbit]")), file(setting(o, "met", "[orbit]")), setting(o, "recipes", "[orbit]"),
                           first_frame:last_frame, setting(o, "repetitions", "[orbit]"),
                           setting(o, "threads", "[orbit]"), get(o, "run", Dict{String,Any}()))
    g = setting(toml, "granules", path)
    queue = [(setting(q, "l1b", "[[granules.queue]]"), setting(q, "met", "[[granules.queue]]"), setting(q, "slots", "[[granules.queue]]"))
             for q in setting(g, "queue", "[granules]")]
    granules = GranuleBenchmark(file(setting(g, "directory", "[granules]")), queue, setting(g, "recipe", "[granules]"),
                                setting(g, "repetitions", "[granules]"),
                                setting(g, "processes", "[granules]"), setting(g, "threads", "[granules]"),
                                setting(g, "core_sets", "[granules]"), get(g, "run", Dict{String,Any}()))
    length(granules.core_sets) >= granules.processes ||
        throw(SetupError("[granules] needs one core set per process ($(granules.processes)) in $path"))
    for name in [orbit.recipes; granules.recipe]
        haskey(recipes, name) || throw(SetupError("recipe `$name` is not in [recipes] of $path"))
    end
    return BenchmarkConfig(abspath(path), spectroscopy, recipes, orbit, granules, file(setting(toml, "runs", path)),
                           file(setting(toml, "references", path)), setting(toml, "timing_tolerance", path),
                           setting(toml, "allocation_tolerance", path))
end

"""Fail with one message that lists every missing file."""
function require_files(paths, what)
    missing_files = filter(!ispath, collect(paths))
    isempty(missing_files) ||
        throw(SetupError("missing $what:\n  " * join(missing_files, "\n  ") *
                         "\nSet the paths in the benchmark configuration (docs/src/regression.md) or pass --config FILE."))
end

#### Command line

"""Options of an entry script: `--config FILE`, `--reference FILE` and `--record`."""
function parse_options(args)
    config, reference, record = DEFAULT_CONFIG, DEFAULT_REFERENCE, false
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--record"
            record = true
        elseif a in ("--config", "--reference") && i < length(args)
            a == "--config" ? (config = args[i+1]) : (reference = args[i+1])
            i += 1
        else
            throw(SetupError("unknown argument `$a`; use --config FILE, --reference FILE and --record"))
        end
        i += 1
    end
    return (; config=abspath(config), reference=abspath(reference), record)
end

#### Staging a run

"""Spectroscopy and solar file names a recipe TOML names (`file` and `files` entries)."""
recipe_files(table::AbstractDict) =
    reduce(vcat, [k == "file" ? [v] : k == "files" ? collect(v) : recipe_files(v) for (k, v) in table]; init=String[])
recipe_files(value) = String[]

"""`base` with every entry of `changes` set, tables merged recursively."""
function merged(base::AbstractDict, changes::AbstractDict)
    out = Dict{String,Any}(base)
    for (k, v) in changes
        out[k] = merged_setting(get(out, k, nothing), v)
    end
    return out
end
merged_setting(base::AbstractDict, change::AbstractDict) = merged(base, change)
merged_setting(base, change) = change

"""
A run of `name` from the configuration, staged in a new directory under the
configured runs directory (removed when the process exits): the recipe beside links to the spectroscopy files
it names, and the run template with the observation files, the output, the
frames (a range, or `nothing` for every frame) and `settings` set.
"""
function stage_run(config::BenchmarkConfig, name, l1b, met, output, frames, settings)
    recipe = config.recipes[name]
    dir = mktempdir(mkpath(config.runs); prefix="$name-")
    cp(recipe.recipe, joinpath(dir, "recipe.toml"))
    for file in recipe_files(TOML.parsefile(recipe.recipe))
        haskey(config.spectroscopy, file) || throw(SetupError("recipe $(recipe.recipe) names `$file`, which [spectroscopy] of $(config.path) does not map to a path"))
        symlink(config.spectroscopy[file], joinpath(dir, file))
    end
    run = merged(TOML.parsefile(recipe.run_template), settings)
    run["recipe"], run["output"] = "recipe.toml", output
    oco = run["oco"]
    oco["l1b"], oco["met"] = l1b, met
    isnothing(frames) ? delete!(oco, "frames") : (oco["frames"] = collect(frames))
    path = joinpath(dir, "run.toml")
    open(io -> TOML.print(io, run; sorted=true), path, "w")
    return read_run(path)
end

#### Timing

"""
Seconds summed over tasks per pipeline stage, and the `measure` function that
`run_retrieval(run; measure)` calls around each stage to fill them.
"""
function stage_timer()
    stages, guard = Dict{String,Float64}(), ReentrantLock()
    function measure(f, stage)
        t0 = time_ns()
        value = f()
        dt = (time_ns() - t0) / NS_PER_S
        lock(() -> (stages[String(stage)] = get(stages, String(stage), 0.0) + dt), guard)
        return value
    end
    return stages, measure
end

"""Product rows of a run: one per slot."""
product_slots(path) = length(RIO.read_variable(PRODUCT_FORMAT, path, "sounding_id"))

"""
Run `run` after a garbage collection and time it: wall time, slots, host
allocation and garbage-collection time of the whole process, and the stage sums.
"""
function timed_run(run)
    stages, measure = stage_timer()
    rm(run.output; force=true)
    GC.gc()
    CUDA.synchronize()
    stats = @timed (run_retrieval(run; measure); CUDA.synchronize())
    slots = product_slots(run.output)
    return (; wall_s=stats.time, slots, slots_per_s=slots / stats.time, host_alloc_GB=stats.bytes / BYTES_PER_GB,
            gc_fraction=stats.gctime / stats.time, stages)
end

"""The host: CPU model and Julia version."""
host() = "$(strip(first(Sys.cpu_info()).model)), Julia $VERSION"
"""The GPU and the CUDA runtime and driver versions (creates a CUDA context)."""
gpu() = "$(CUDA.name(CUDA.device())), CUDA runtime $(CUDA.runtime_version()), driver $(CUDA.driver_version())"
"""The machine a run is timed on, with this process's Julia threads."""
machine() = "$(host()), $(Threads.nthreads()) Julia threads; $(gpu())"
"""
The commit of the checkout, marked `-dirty` with uncommitted changes, or a
note that the tree is not a git checkout (an exported tree, say).
"""
revision() = success(pipeline(`git -C $REPOSITORY rev-parse --git-dir`; stdout=devnull, stderr=devnull)) ?
             readchomp(`git -C $REPOSITORY describe --always --dirty --abbrev=10`) : "not a git checkout: $REPOSITORY"

"""
Measured against recorded throughput: the ratio of slots/s, and whether it is
within `tolerance` of one, which allows for runs on a shared machine.
"""
function throughput_verdict(measured, recorded, tolerance)
    ratio = measured / recorded
    verdict = ratio < 1 - tolerance ? "SLOWER than the reference beyond the tolerance" :
              ratio > 1 + tolerance ? "faster than the reference beyond the tolerance (record a new reference if it lasts)" :
              "within the tolerance"
    return (; ratio, slower=ratio < 1 - tolerance, verdict)
end

"""Print the stage sums of `measured` beside those of `recorded`, largest first."""
function print_stages(measured, recorded)
    @printf("    %-28s %10s %10s\n", "stage (s, summed over tasks)", "now", "reference")
    for stage in sort!(collect(union(keys(measured), keys(recorded))); by=s -> -get(measured, s, 0.0))
        @printf("    %-28s %10.1f %10.1f\n", stage, get(measured, stage, NaN), get(recorded, stage, NaN))
    end
end

#### Products

"""Every row and static variable of a product, by name."""
product_variables(path) = (s = first(RIO.read_schema(PRODUCT_FORMAT, path)); Set(v.name for v in [s.variables; s.statics]))

"""Element type, dimensions and attributes of every variable of a product, by name."""
variable_layouts(path) = (s = first(RIO.read_schema(PRODUCT_FORMAT, path));
                          Dict(v.name => (v.eltype, v.dims, v.attributes) for v in [s.variables; s.statics]))

"""Names whose values differ between the dictionaries `a` and `b`, or that only one holds."""
differing_keys(a, b) = sort!([k for k in union(keys(a), keys(b)) if !isequal(get(a, k, nothing), get(b, k, nothing))])

"""
Compare two products variable by variable with `isequal` (bitwise, NaN equal
to NaN), and their variable layouts and global attributes, except the
attributes of `RUN_PROVENANCE`. Returns the names that differ, in groups.
"""
function compare_products(reference, candidate)
    a, b = product_variables(reference), product_variables(candidate)
    differ = sort!([n for n in intersect(a, b)
                    if !isequal(RIO.read_variable(PRODUCT_FORMAT, reference, n), RIO.read_variable(PRODUCT_FORMAT, candidate, n))])
    ra, rb = RIO.read_attributes(PRODUCT_FORMAT, reference), RIO.read_attributes(PRODUCT_FORMAT, candidate)
    attributes = differing_keys(ra, rb)
    la, lb = variable_layouts(reference), variable_layouts(candidate)
    layouts = filter(n -> haskey(la, n) && haskey(lb, n), differing_keys(la, lb))
    computed = setdiff(attributes, RUN_PROVENANCE)
    return (; identical=isempty(differ) && a == b && isempty(computed) && isempty(layouts), differ, layouts,
            only_reference=sort!(collect(setdiff(a, b))), only_candidate=sort!(collect(setdiff(b, a))),
            attributes=computed, provenance=intersect(attributes, RUN_PROVENANCE), compared=length(intersect(a, b)))
end

"""Counts of the value pairs that changed between `x` and `y`, most frequent first."""
function transitions(x, y)
    counts = Dict{Tuple{Any,Any},Int}()
    for (u, v) in zip(x, y)
        isequal(u, v) || (counts[(u, v)] = get(counts, (u, v), 0) + 1)
    end
    return sort!(collect(counts); by=last, rev=true)
end

"""
Differences `(y − x) / σ` over the given columns: the largest and the
`REPORTED_QUANTILE` absolute value, and the signed mean and median, which
show a systematic shift.
"""
function sigma_differences(x, y, σ, columns)
    d = [(Float64(y[k]) - Float64(x[k])) / σ[k] for k in columns if isfinite(σ[k]) && σ[k] > 0]
    return isempty(d) ? nothing : (; n=length(d), max=maximum(abs, d), quantile=quantile(abs.(d), REPORTED_QUANTILE),
                                     mean=mean(d), median=median(d))
end

"""Print one line of `sigma_differences` `d` for `label`."""
print_sigma(io, label, d) = @printf(io, "    %-28s n=%6d  max %.3e σ  p99.9 %.3e σ  mean %+.2e σ  median %+.2e σ\n",
                                    label, d.n, d.max, d.quantile, d.mean, d.median)

"""
Report how `candidate` differs from `reference` in posterior σ of the
reference: per fit group, the changes of scene status, solver status,
acceptance and SIF usability, and for every state (matched by name; states
of only one product are listed) and SIF window the differences over the
rows whose solver status did not change (`sigma_differences`). Returns the
largest state difference in σ.
"""
function sigma_report(io, reference, candidate)
    variable(p, n) = RIO.read_variable(PRODUCT_FORMAT, p, n)
    isequal(variable(reference, "sounding_id"), variable(candidate, "sounding_id")) ||
        (println(io, "  the products hold different soundings; no σ comparison"); return Inf)
    println(io, "  scene status changes: ", transitions(variable(reference, "status"), variable(candidate, "status")))
    worst = 0.0
    names = product_variables(reference)
    for g in IMAPDOAS.text_list(RIO.read_attributes(PRODUCT_FORMAT, reference)["fit_groups"])
        println(io, "  fit group ", g)
        sa, sb = variable(reference, "$(g)__status"), variable(candidate, "$(g)__status")
        println(io, "    solver status changes: ", transitions(sa, sb))
        for flag in ("accepted", "sif_usable")
            "$(g)__$flag" in names && println(io, "    $flag changes: ", transitions(vec(variable(reference, "$(g)__$flag")), vec(variable(candidate, "$(g)__$flag"))))
        end
        xa, xb, σ = variable(reference, "$(g)__state"), variable(candidate, "$(g)__state"), variable(reference, "$(g)__posterior_sigma")
        rows = [k for k in axes(xa, 2) if sa[k] == sb[k] && all(isfinite, view(xa, :, k)) && all(isfinite, view(xb, :, k))]
        # States are matched by name: a change of the recipe can add or remove states.
        states, candidate_states = variable(reference, "$(g)__states"), variable(candidate, "$(g)__states")
        for (j, name) in pairs(states)
            i = findfirst(==(name), candidate_states)
            isnothing(i) && (println(io, "    ", name, ": only in the reference"); continue)
            d = sigma_differences(view(xa, j, :), view(xb, i, :), view(σ, j, :), rows)
            isnothing(d) && continue
            worst = max(worst, d.max)
            print_sigma(io, name, d)
        end
        foreach(name -> println(io, "    ", name, ": only in the new product"), setdiff(candidate_states, states))
        "$(g)__sif_amplitude" in names || continue
        fa, fb, fσ = variable(reference, "$(g)__sif_amplitude"), variable(candidate, "$(g)__sif_amplitude"), variable(reference, "$(g)__sif_sigma")
        for w in axes(fa, 1)
            d = sigma_differences(view(fa, w, :), view(fb, w, :), view(fσ, w, :),
                                  [k for k in rows if isfinite(fa[w, k]) && isfinite(fb[w, k])])
            isnothing(d) || print_sigma(io, "SIF of window $w", d)
        end
    end
    return worst
end

"""SHA-256 of a file, in hex."""
file_sha256(path) = bytes2hex(open(sha256, path))

#### Reference file

"""Write the reference `table` to `path` with a header that says what it is."""
function write_reference(path, table)
    open(path, "w") do io
        println(io, "# Recorded reference of the GPU regression benchmarks (docs/src/regression.md).")
        println(io, "# Written by `orbit.jl --record` and `throughput.jl --record`; products are identified by SHA-256.")
        TOML.print(io, table; sorted=true)
    end
end
read_reference(path) = isfile(path) ? TOML.parsefile(path) : Dict{String,Any}()
