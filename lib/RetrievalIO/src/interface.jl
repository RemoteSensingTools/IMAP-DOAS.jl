"""
    ProductFormat

A file format for a row-oriented product. Each format is a type; a new
backend is a new subtype with methods for [`create`](@ref),
[`write_rows!`](@ref), [`write_attributes!`](@ref), [`finalize!`](@ref) and
[`read_variable`](@ref).
"""
abstract type ProductFormat end

"""An open product being written. Concrete writers are returned by [`create`](@ref)."""
abstract type ProductWriter end

"""
    Codec

A chunk compression choice. `Uncompressed()` is accepted by every format; the
light codecs are accepted by the formats that can store them.
"""
abstract type Codec end
struct Uncompressed <: Codec end

"""Byte-reordering filter applied before a codec."""
abstract type ShuffleFilter end
struct NoShuffle <: ShuffleFilter end
struct ByteShuffle <: ShuffleFilter end
struct BitShuffle <: ShuffleFilter end

"""zlib deflate at `level` (netCDF-4 only in this package)."""
struct Deflate{S<:ShuffleFilter} <: Codec
    level::Int
    shuffle::S
end
"""Zstandard at `level`: a netCDF-4 filter, or Blosc-zstd in Zarr."""
struct Zstd{S<:ShuffleFilter} <: Codec
    level::Int
    shuffle::S
end
"""LZ4 through Blosc (Zarr only)."""
struct LZ4{S<:ShuffleFilter} <: Codec
    level::Int
    shuffle::S
end

"""
    create(format, path, schema, nrows) -> ProductWriter

Create a product for `nrows` rows, write its static variables and attributes
and return a writer. Rows that are never written keep their fill value and a
zero `$ROW_WRITTEN_VARIABLE` flag.
"""
function create end

"""
    write_rows!(writer, batch)

Write every variable of `batch` at its product rows. Safe to call from several
tasks at once with disjoint rows; formats whose library is not thread safe
serialise internally. A row may be written once.
"""
function write_rows! end

"""
    write_attributes!(writer, attributes)

Add or replace global attributes before [`finalize!`](@ref).
"""
function write_attributes! end

"""
    finalize!(writer)

Complete the product: fill rows never written, flush and close. The writer
cannot be used afterwards.
"""
function finalize! end

"""
    read_variable(format, path, name) -> Array

Read a whole variable back (row dimension last). Used by tests and replay
checks; analysis code should use NCDatasets, Zarr.jl, xarray or netCDF4.
"""
function read_variable end

"""
    read_attributes(format, path) -> Dict{String,Any}

The global attributes of a product on disk, as `Attributes` values. Lists come
back as the format stores them: a one-element list may read as its element
(CDF-5, netCDF-4), and CDF-5 holds a list of text as one newline-separated
text.
"""
function read_attributes end

"""
    variable_names(format, path) -> Vector{String}

The names of the variables of a product on disk, row and static variables alike.
"""
function variable_names end

"""
    reopen(format, path) -> ProductWriter

Open a finished or interrupted product to write its remaining rows, for
formats whose layout allows it.
"""
function reopen end

"""
    writer_type(format)

The concrete writer type [`create`](@ref) returns for `format`, so that a
caller can hold a writer in a concretely typed field before it exists.
"""
function writer_type end

"""
    check_format(format) -> format

Throw if `format` cannot be written in this session (codec unsupported by the
format, or the package that implements it not loaded). Lets a caller reject a
configuration before any work is done; `create` checks again.
"""
check_format(f::ProductFormat) = f

"""
    abort!(writer)

Release a writer's file handles after a failure, without completing the
product. The partial product stays on disk for the caller to remove or keep.
"""
abort!(::ProductWriter) = nothing

"""
    schema(writer) -> ProductSchema

The schema a writer was created with; every writer type has a method.
"""
function schema end

"""
    ledger(writer) -> RowLedger

The record of delivered rows of a writer; every writer type has a method.
"""
function ledger end

"""
    rows_written(writer) -> Int

Number of rows delivered so far.
"""
rows_written(w::ProductWriter) = rows_written(ledger(w))

"""
    RowLedger(nrows)

Which rows of a product have been delivered, shared by every writer: a row
may be delivered once. The flags are the `$ROW_WRITTEN_VARIABLE` values.
"""
struct RowLedger
    written::Vector{UInt8}
    guard::ReentrantLock
end
RowLedger(nrows::Integer) = RowLedger(fill(ROW_NOT_WRITTEN, nrows), ReentrantLock())
RowLedger(flags::AbstractVector{UInt8}) = RowLedger(Vector{UInt8}(flags), ReentrantLock())
rows_written(l::RowLedger) = count(==(ROW_WRITTEN), l.written)
"""Rows never delivered, in increasing order."""
unwritten_rows(l::RowLedger) = findall(!=(ROW_WRITTEN), l.written)
Base.lock(f, l::RowLedger) = lock(f, l.guard)

function claim_rows!(l::RowLedger, rows::Vector{Int})
    lock(l) do
        for r in rows
            checkbounds(Bool, l.written, r) || throw(BoundsError(l.written, r))
            l.written[r] == ROW_WRITTEN && throw(ArgumentError("row $r written twice"))
        end
        for r in rows
            l.written[r] = ROW_WRITTEN
        end
    end
    return nothing
end

# A batch must have been built for this schema: one column per variable,
# `row_bytes` per row. Writers call this before any pointer copy.
function check_batch(s::ProductSchema, b::RowBatch)
    length(b.columns) == length(s.variables) ||
        throw(DimensionMismatch("batch has $(length(b.columns)) columns, schema $(length(s.variables)) variables"))
    for (k, v) in enumerate(s.variables)
        length(b.columns[k]) == row_bytes(s, v) * length(b.rows) ||
            throw(DimensionMismatch("batch column $(v.name) has $(length(b.columns[k])) bytes for $(length(b.rows)) rows"))
    end
    return b
end

unsupported(format, codec) = throw(ArgumentError("$(nameof(typeof(format))) cannot store $(typeof(codec))"))

"""
    FixedRows(n)
    NoRows()

The row count of a product: `n > 0` rows, or none. A product without rows
is a valid, empty product; netCDF has no fixed zero-length dimension, so the
row dimension of an empty netCDF product is its unlimited dimension.
"""
struct FixedRows
    n::Int
end
struct NoRows end
row_count(n::Integer) = n > 0 ? FixedRows(n) : n == 0 ? NoRows() : throw(ArgumentError("a product cannot have $n rows"))
nrows(r::FixedRows) = r.n
nrows(::NoRows) = 0

"""
    blocks(count, rows_per_block)

`(first, n)` pairs that split `count` consecutive rows into blocks of at most
`rows_per_block` rows (`first` zero-based within the run).
"""
blocks(count::Integer, rows_per_block::Integer) = ((first, min(rows_per_block, count - first)) for first in 0:rows_per_block:count-1)
"""Rows of `row_bytes` each that fit a buffer of `budget` bytes (at least one)."""
rows_per_buffer(budget::Integer, row_bytes::Integer) = max(1, fld(budget, max(row_bytes, 1)))

"""
    BackgroundWriter(writer; tasks, item=RowBatch, assemble=identity, capacity)

Queue work for `tasks` concurrent [`write_rows!`](@ref) calls so that the
producer does not wait for IO. Each queued `item` is turned into a
[`RowBatch`](@ref) by `assemble` inside the writing task. At most `capacity`
items wait in the queue (default `tasks * BACKGROUND_QUEUE_BATCHES_PER_TASK`):
`put!` blocks while it is full; `close` waits for every queued item and
rethrows the first failure.
"""
struct BackgroundWriter{W<:ProductWriter,T,F}
    writer::W
    queue::Channel{T}
    workers::Vector{Task}
    assemble::F
    abandoned::Threads.Atomic{Bool}
end
function BackgroundWriter(writer::ProductWriter; tasks::Integer=1, item::Type{T}=RowBatch, assemble::F=identity,
                          capacity::Integer=tasks * BACKGROUND_QUEUE_BATCHES_PER_TASK) where {T,F}
    tasks > 0 || throw(ArgumentError("a background writer needs at least one task"))
    capacity > 0 || throw(ArgumentError("a background writer queue needs a positive capacity"))
    queue = Channel{T}(capacity)
    abandoned = Threads.Atomic{Bool}(false)
    workers = [Threads.@spawn(for x in queue
                                  abandoned[] || write_rows!(writer, assemble(x))
                              end) for _ in 1:tasks]
    foreach(t -> bind(queue, t), workers)
    return BackgroundWriter{typeof(writer),T,F}(writer, queue, workers, assemble, abandoned)
end
Base.put!(bg::BackgroundWriter{W,T}, x::T) where {W,T} = (put!(bg.queue, x); bg)
function Base.close(bg::BackgroundWriter)
    close(bg.queue)
    foreach(wait, bg.workers)
    return bg.writer
end
"""Stop a background writer after a failure elsewhere, without rethrowing its
errors, and release the writer's file handles ([`abort!`](@ref))."""
function abandon(bg::BackgroundWriter)
    # The writer tasks themselves take what is still queued, and drop it.
    bg.abandoned[] = true
    close(bg.queue)
    # The failure that caused the abandon is reported by the caller.
    foreach(t -> wait(t; throw=false), bg.workers)
    abort!(bg.writer)
    return nothing
end
