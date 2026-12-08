# Cost of the columnar writer by stage, and of the whole pipeline.
#
#   julia -t 8 --project=test benchmarks/writer/stages.jl CAPTURE_RUN.toml FULL_RUN.toml OUTDIR LABEL [ROWS]
#
# The captured soundings (see capture.jl) are jittered once into a pool of
# distinct soundings and cycled to ROWS rows (default: every slot of the
# orbit). Stages, each timed alone on one task with the writer's own
# functions:
#
#   products   derived products (column ratios, cloud screen), on the caller
#   queue      sounding record, prior-audit codes, batch queueing, on the caller
#   assemble   row assembly (getters read lazily while values are placed in the
#              batch buffers), on a writer task
#   pwrite     RetrievalIO.write_rows! of the assembled batches, on a writer task
#
# Then the pipeline (`with_product`, `write_sounding!`, `finish_product!`) with
# 1, 4 and 8 writer tasks: the seconds spent on the calling task in
# `write_sounding!` (record, codes, derived products and, when the queue is
# full, waiting for the writer tasks) and in `finish_product!` (waiting for
# the last batches, spectra table, attributes), and the wall time from the
# first sounding to the finished product. The soundings are in memory, so the
# producer never waits: the writer runs at its own throughput limit. The
# products of the three task counts must be byte-identical apart from the
# digits of `date_created`.

import InstrumentOperator          # native OCO L1B and Met (package extension)
include(joinpath(@__DIR__, "capture.jl"))
import IMAPDOAS.RetrievalIO as RIO

"""Distinct jittered soundings cycled over the rows."""
const POOL_SOUNDINGS = 4096
const PIPELINE_TASKS = (1, 4, 8)
"""Rows whose allocations are measured after a warm-up batch."""
const ALLOCATION_ROWS = 1024

us(seconds, rows) = 1e6 * seconds / rows

function caller_stage(run, d, product, pool, rows)
    rows_per_batch = IM.ColumnarSink(product, d, "unused", "unused", rows).rows_per_batch
    batches = IM.PendingRows[]
    sources = Dict{String,UInt32}()
    t_products = t_queue = 0.0
    for i in 1:rows
        scene, results = pool[mod1(i, length(pool))]
        t_products += @elapsed products = IM.sounding_products(run.recipe, scene, results)
        t_queue += @elapsed begin
            (isempty(batches) || IM.isfull(last(batches))) && push!(batches, IM.PendingRows(i, min(i + rows_per_batch - 1, rows)))
            p = last(batches)
            start = length(p.codes)
            IM.register_codes!(p.codes, sources, results)
            push!(p.soundings, IM.PendingSounding(IM.sounding_record(scene), IM.window_records(scene), results, products, start))
        end
    end
    return batches, t_products, t_queue
end

"""Heap bytes per row of `assemble_row!` over the rows of `p` (after one warm-up pass)."""
function row_allocations(a, p)
    t = a.description.main
    c = IM.FillContext(a.description, IM.RowWorkspace(a.description), IM.Violations(), p.codes,
                       RIO.RowBatch(t.schema, p.first:IM.next_row(p)-1), t.schema)
    pass() = for (j, s) in enumerate(p.soundings)
        c.j, c.row = j, p.first + j - 1
        IM.assemble_row!(a, c, s)
    end
    pass()
    return @allocated(pass()) / length(p.soundings)
end

masked_date(bytes) = replace(String(copy(bytes)), r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ" => "DATE")

function stages(label, run, product, pool, rows, outdir)
    d = IM.describe_product(run, product)
    a = IM.Assembler(d, product.spectra, product.violations, IM.BatchOutcomes())
    batches, t_products, t_queue = caller_stage(run, d, product, pool, rows)
    first_batches = batches[1:min(2, end)]
    foreach(a, first_batches)                                  # compile
    alloc = row_allocations(a, batches[min(2, end)])
    t_assemble = @elapsed (rbs = map(a, batches))
    path = joinpath(outdir, "$label.stage.nc")
    rm(path; force=true)
    writer = RIO.create(product.format, path, d.main.schema, rows)
    t_write = @elapsed begin
        foreach(b -> RIO.write_rows!(writer, b), rbs)
        RIO.finalize!(writer)
    end
    row_bytes = sum(v -> RIO.row_bytes(d.main.schema, v), d.main.schema.variables)
    @printf("%s stages (us/row): products %.2f, queue %.2f, assemble %.2f, pwrite %.2f; %.0f bytes allocated per row; %d row variables, %d bytes per row\n",
            label, us(t_products, rows), us(t_queue, rows), us(t_assemble, rows), us(t_write, rows), alloc,
            length(d.main.schema.variables), row_bytes)
    rm(path; force=true)
    return nothing
end

function pipeline(label, run, product, pool, rows, outdir, tasks)
    path = joinpath(outdir, "$label.t$tasks.nc")
    rm(path; force=true)
    variant = with_product_output(run, product, path)
    soundings = finish = 0.0
    start = Ref(0.0)
    moved = @elapsed IM.with_product(product, variant) do sink
        IM.record_product_metadata!(sink, variant)   # input hashing: not the writer's cost
        sources = Dict{String,UInt32}()
        start[] = time()
        for i in 1:rows
            scene, results = pool[mod1(i, length(pool))]
            soundings += @elapsed IM.write_sounding!(sink, i, scene, results; prior_sources=sources, recipe=variant.recipe)
        end
        finish += @elapsed IM.finish_product!(sink, variant.recipe, Int64[], sources, nothing)
    end
    wall = time() - start[]
    orbit = IM.expected_soundings(run, run.scene) / rows
    @printf("%s pipeline, %d writer tasks, per orbit: caller %.2f s (write_sounding! %.2f s = %.1f us/row, finish_product! %.2f s), wall %.2f s; %.1f bytes/sounding\n",
            label, tasks, (soundings + finish) * orbit, soundings * orbit, us(soundings, rows), finish * orbit, wall * orbit,
            filesize(path) / rows)
    return path
end

function main(capture_toml, full_toml, outdir, label, rows=nothing)
    mkpath(outdir)
    captured = load_capture(capture_toml)
    full = read_run(full_toml)
    rows = something(rows, IM.expected_soundings(full, full.scene))
    rng = Xoshiro(REPLAY_SEED)
    pool = [jittered(rng, captured.soundings[mod1(k, length(captured.soundings))]) for k in 1:min(rows, POOL_SOUNDINGS)]
    product(tasks) = ColumnarOutput(RIO.CDF5(), NoSpectra(); writer_tasks=tasks)
    run = with_product_output(full, product(1), joinpath(outdir, "unused.nc"))
    stages(label, run, product(1), pool, rows, outdir)
    stages(label, run, product(1), pool, rows, outdir)          # warm
    paths = [pipeline(label, run, product(t), pool, rows, outdir, t) for t in (first(PIPELINE_TASKS), PIPELINE_TASKS...)]
    identical = allequal(masked_date(read(p)) for p in paths)
    println("$label products of $(PIPELINE_TASKS) writer tasks byte-identical apart from the digits of date_created: $identical")
    foreach(p -> rm(p; force=true), paths)
end

main(ARGS[1], ARGS[2], ARGS[3], ARGS[4], length(ARGS) > 4 ? parse(Int, ARGS[5]) : nothing)
