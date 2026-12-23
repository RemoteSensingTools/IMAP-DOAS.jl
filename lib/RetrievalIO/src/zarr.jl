# Zarr v2 directory store, one array per variable, chunked along the row axis
# only. Rows arrive in batches that may complete out of order; each task
# copies its rows into an in-memory chunk buffer and the task that delivers a
# chunk's last row encodes and writes the whole chunk file once (written to a
# temporary name and renamed, so a chunk file on disk is always complete).
# Whole-file writes behave the same on local disks and NFS and let every
# chunk be compressed independently.
#
# Rows per chunk are powers of two, so every variable's chunks nest inside the
# chunks of `row_written`. A `row_written` chunk is written only after every
# data chunk inside it is on disk: a row flagged as written has its data.

"""
    ZarrStore(codec=Uncompressed(); chunk_target_bytes, chunk_max_rows)

Zarr v2 product (consolidated metadata, `.` dimension separator, C order,
little-endian). Rows per chunk are chosen per variable: the largest power of
two of rows that holds at most `chunk_target_bytes` of data (at least one
row), at most `chunk_max_rows` (a power of two).
"""
struct ZarrStore{C<:Codec} <: ProductFormat
    codec::C
    chunk_target_bytes::Int
    chunk_max_rows::Int
    function ZarrStore(codec::C, chunk_target_bytes::Integer, chunk_max_rows::Integer) where {C<:Codec}
        chunk_target_bytes > 0 || throw(ArgumentError("chunk_target_bytes must be positive"))
        chunk_max_rows > 0 && ispow2(chunk_max_rows) || throw(ArgumentError("chunk_max_rows must be a positive power of two"))
        return new{C}(codec, chunk_target_bytes, chunk_max_rows)
    end
end
ZarrStore(codec::Codec=Uncompressed(); chunk_target_bytes=ZARR_CHUNK_TARGET_BYTES, chunk_max_rows=ZARR_CHUNK_MAX_ROWS) =
    ZarrStore(codec, chunk_target_bytes, chunk_max_rows)

zarr_dtype(::Type{Int8}) = "|i1"
zarr_dtype(::Type{UInt8}) = "|u1"
zarr_dtype(::Type{Int16}) = "<i2"
zarr_dtype(::Type{UInt16}) = "<u2"
zarr_dtype(::Type{Int32}) = "<i4"
zarr_dtype(::Type{UInt32}) = "<u4"
zarr_dtype(::Type{Int64}) = "<i8"
zarr_dtype(::Type{UInt64}) = "<u8"
zarr_dtype(::Type{Float32}) = "<f4"
zarr_dtype(::Type{Float64}) = "<f8"
zarr_dtype(::Type{FixedText{N}}) where {N} = "|S$N"
const ZARR_JULIA_TYPES = Dict(zarr_dtype(T) => T for T in (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64))
zarr_eltype(dtype::AbstractString) = startswith(dtype, "|S") ? FixedText{parse(Int, dtype[3:end])} : ZARR_JULIA_TYPES[dtype]

zarr_fill(x::Vector{UInt8}, ::Type{T}) where {T<:NumericElement} = only(reinterpret(T, x))
# Text fill is all zero bytes: the empty string, which is also valid (empty) base64
# as the Zarr v2 specification asks for byte-string fill values.
zarr_fill(x::Vector{UInt8}, ::Type{<:FixedText}) = all(iszero, x) ? "" : base64(x)
"""The `fill_value` of `.zarray`: the fill when it is marked, `null` when it only pads."""
zarr_fill(::MarkedFill, x, ::Type{T}) where {T} = zarr_fill(x, T)
zarr_fill(::UnmarkedFill, x, ::Type) = nothing

"""Codec description stored as the `compressor` of `.zarray`; `nothing` for none."""
compressor_json(::Uncompressed) = nothing
"""Encode one chunk (native bytes of elements of `elsize` bytes)."""
encode_chunk(::Uncompressed, bytes::Vector{UInt8}, elsize) = bytes
decode_chunk(::Uncompressed, bytes::Vector{UInt8}, nbytes) = bytes
codec_from_json(::Nothing) = Uncompressed()
codec_from_json(d::AbstractDict) = codec_from_json(Val(Symbol(d["id"])), d)
codec_from_json(::Val{id}, d) where {id} = throw(ArgumentError("Zarr codec $(repr(id)) needs its codec package loaded (Blosc)"))

struct ZarrWriter{C<:Codec} <: ProductWriter
    schema::ProductSchema
    path::String
    format::ZarrStore{C}
    nrows::Int
    chunk_rows::Vector{Int}
    buffers::Vector{Dict{Int,Vector{UInt8}}}
    received::Vector{Dict{Int,Int}}
    ledger::RowLedger
    guard::ReentrantLock
    late_attributes::Attributes
    flag::Int                                   # index of `row_written`
    data_chunks_done::Dict{Int,Int}             # per flag chunk: data chunks on disk
    flags_waiting::Dict{Int,Vector{UInt8}}      # complete flag chunks waiting for their data
end
schema(w::ZarrWriter) = w.schema
ledger(w::ZarrWriter) = w.ledger

function chunk_rows(f::ZarrStore, s::ProductSchema, v::Variable, nrows)
    rows = prevpow(2, clamp(fld(f.chunk_target_bytes, max(row_bytes(s, v), 1)), 1, f.chunk_max_rows))
    return min(rows, max(nrows, 1))
end

zarr_shape(s, v::Union{Variable,StaticVariable}) = reverse(collect(row_shape(s, v)))
zarr_dimensions(s, v::Variable) = vcat(s.row_dimension, reverse(v.dims))
zarr_dimensions(s, v::StaticVariable) = reverse(v.dims)
zarr_attributes(a::Attributes, dims) = merge(Dict{String,Any}(a), Dict{String,Any}(ZARR_DIMENSIONS_ATTRIBUTE => dims))

function zarray(codec, shape, chunks, ::Type{T}, fill) where {T}
    return Dict{String,Any}("zarr_format" => ZARR_FORMAT_VERSION, "shape" => shape, "chunks" => chunks,
        "dtype" => zarr_dtype(T), "compressor" => compressor_json(codec), "fill_value" => fill,
        "order" => ZARR_ORDER, "filters" => nothing, "dimension_separator" => ZARR_DIMENSION_SEPARATOR)
end

function zarr_metadata(w::ZarrWriter)
    s = w.schema
    meta = Dict{String,Any}(".zgroup" => Dict("zarr_format" => ZARR_FORMAT_VERSION),
                            ".zattrs" => Dict{String,Any}(merge(s.attributes, w.late_attributes)))
    for (k, v) in enumerate(s.variables)
        meta["$(v.name)/.zarray"] = zarray(w.format.codec, vcat(w.nrows, zarr_shape(s, v)),
                                           vcat(w.chunk_rows[k], zarr_shape(s, v)), v.eltype, zarr_fill(v.marking, v.fill, v.eltype))
        meta["$(v.name)/.zattrs"] = zarr_attributes(v.attributes, zarr_dimensions(s, v))
    end
    for v in s.statics
        shape = zarr_shape(s, v)
        meta["$(v.name)/.zarray"] = zarray(Uncompressed(), shape, shape, v.eltype, zarr_fill(element_bytes(default_fill(v.eltype)), v.eltype))
        meta["$(v.name)/.zattrs"] = zarr_attributes(v.attributes, zarr_dimensions(s, v))
    end
    return meta
end

function write_metadata(w::ZarrWriter)
    meta = zarr_metadata(w)
    for (key, value) in meta
        atomic_write(joinpath(w.path, key), Vector{UInt8}(json_string(value)))
    end
    atomic_write(joinpath(w.path, ".zmetadata"),
                 Vector{UInt8}(json_string(Dict("zarr_consolidated_format" => ZARR_CONSOLIDATED_FORMAT_VERSION, "metadata" => meta))))
    return w
end

"""Write a whole file, replacing one at `path`: a reader finds the old file or the complete new one."""
function atomic_write(path::AbstractString, bytes::Vector{UInt8})
    mkpath(dirname(path))
    # A hidden name, which no reader takes for a chunk; the bytes of another task have another object ID.
    tmp = joinpath(dirname(path), string(".", basename(path), ZARR_PARTIAL_SUFFIX, objectid(bytes)))
    return write_then_rename(io -> pwrite_bytes(io, bytes, 0), tmp, path)
end

"""
    create(format, path, schema, nrows) -> writer

For [`ZarrStore`](@ref): write the metadata and static variables, and every
chunk of the [`UnmarkedFill`](@ref) variables (fill bytes; `row_written` all
zero), so that no chunk of a variable without a declared fill is ever absent.
"""
function create(f::ZarrStore, path::AbstractString, s::ProductSchema, nrows::Integer)
    row_count(nrows)
    ispath(path) && throw(ArgumentError("output already exists: $path"))
    check_format(f)
    mkpath(path)
    n = length(s.variables)
    w = ZarrWriter(s, String(path), f, Int(nrows), [chunk_rows(f, s, v, nrows) for v in s.variables],
                   [Dict{Int,Vector{UInt8}}() for _ in 1:n], [Dict{Int,Int}() for _ in 1:n],
                   RowLedger(nrows), ReentrantLock(), Attributes(), row_flag_index(s), Dict{Int,Int}(), Dict{Int,Vector{UInt8}}())
    check_nesting(w)
    write_metadata(w)
    for v in s.statics
        atomic_write(joinpath(path, v.name, static_chunk_key(v)), v.data)
    end
    for (k, v) in enumerate(s.variables)
        prefill_chunks!(w, k, v.marking)
    end
    return w
end

# Every data chunk lies inside one `row_written` chunk.
function check_nesting(w::ZarrWriter)
    flag_rows = w.chunk_rows[w.flag]
    for (k, rows) in enumerate(w.chunk_rows)
        flag_rows % rows == 0 || flag_rows >= w.nrows ||
            throw(ArgumentError("chunks of $(w.schema.variables[k].name) ($rows rows) do not nest in $flag_rows-row flag chunks"))
    end
    return w
end

prefill_chunks!(w::ZarrWriter, k, ::MarkedFill) = w
function prefill_chunks!(w::ZarrWriter, k, ::UnmarkedFill)
    v = w.schema.variables[k]
    block = fill_pattern!(Vector{UInt8}(undef, w.chunk_rows[k] * row_bytes(w.schema, v)), v.fill)
    for c in 0:nchunks(w, k)-1
        write_chunk(w, k, c, block)
    end
    return w
end
nchunks(w::ZarrWriter, k) = cld(w.nrows, w.chunk_rows[k])

chunk_key(inner_axes::Integer, chunk::Integer) = join(vcat(chunk, zeros(Int, inner_axes)), ZARR_DIMENSION_SEPARATOR)
# A static variable is one chunk: key "0" for a scalar, "0.0" for a matrix.
static_chunk_key(v::StaticVariable) = chunk_key(max(length(v.dims) - 1, 0), 0)
chunk_rows_expected(w::ZarrWriter, k, c) = min(w.chunk_rows[k], w.nrows - c * w.chunk_rows[k])

"""
    write_rows!(writer, batch)

For [`ZarrStore`](@ref): copy the rows into their chunk buffers; a task that
completes a chunk encodes and writes it. A `row_written` chunk is written
after all data chunks of its rows are on disk.
"""
function write_rows!(w::ZarrWriter, b::RowBatch)
    check_batch(w.schema, b)
    claim_rows!(w.ledger, b.rows)
    for k in eachindex(w.schema.variables)
        k == w.flag && continue
        for (c, buffer) in deliver_rows!(w, b, k)
            write_chunk(w, k, c, buffer)
            data_chunk_written!(w, k, c)
        end
    end
    for (c, buffer) in deliver_rows!(w, b, w.flag)
        flag_rows_complete!(w, c, buffer)
    end
    return w
end

"""Copy a batch's rows of variable `k` into chunk buffers; return the chunks it completed."""
function deliver_rows!(w::ZarrWriter, b::RowBatch, k)
    rb, cr = row_bytes(w.schema, w.schema.variables[k]), w.chunk_rows[k]
    counts = Dict{Int,Int}()
    buffers = Dict{Int,Vector{UInt8}}()
    for (j, row) in enumerate(b.rows)
        c = div(row - 1, cr)
        buffer = get!(() -> chunk_buffer!(w, k, c), buffers, c)
        unsafe_copyto!(buffer, (row - 1 - c * cr) * rb + 1, b.columns[k], (j - 1) * rb + 1, rb)
        counts[c] = get(counts, c, 0) + 1
    end
    completed = Pair{Int,Vector{UInt8}}[]
    lock(w.guard) do
        for (c, n) in counts
            total = (w.received[k][c] = get(w.received[k], c, 0) + n)
            total == chunk_rows_expected(w, k, c) && push!(completed, c => pop!(w.buffers[k], c))
        end
    end
    return completed
end

# Flag chunk holding data chunk `c` of variable `k`, and the data chunks it must wait for.
flag_chunk(w::ZarrWriter, k, c) = div(c * w.chunk_rows[k], w.chunk_rows[w.flag])
function data_chunks_in(w::ZarrWriter, cf)
    rows = min(w.chunk_rows[w.flag], w.nrows - cf * w.chunk_rows[w.flag])
    return sum((cld(rows, w.chunk_rows[k]) for k in eachindex(w.chunk_rows) if k != w.flag); init=0)
end
# Under the guard: the flag chunk `cf` if its rows are complete and its data written.
function take_ready_flag!(w::ZarrWriter, cf)
    haskey(w.flags_waiting, cf) && get(w.data_chunks_done, cf, 0) == data_chunks_in(w, cf) || return nothing
    return pop!(w.flags_waiting, cf)
end
write_flag_chunk(w::ZarrWriter, cf, ::Nothing) = nothing
write_flag_chunk(w::ZarrWriter, cf, buffer::Vector{UInt8}) = write_chunk(w, w.flag, cf, buffer)

function data_chunk_written!(w::ZarrWriter, k, c)
    cf = flag_chunk(w, k, c)
    ready = lock(w.guard) do
        w.data_chunks_done[cf] = get(w.data_chunks_done, cf, 0) + 1
        take_ready_flag!(w, cf)
    end
    return write_flag_chunk(w, cf, ready)
end
function flag_rows_complete!(w::ZarrWriter, cf, buffer::Vector{UInt8})
    ready = lock(w.guard) do
        w.flags_waiting[cf] = buffer
        take_ready_flag!(w, cf)
    end
    return write_flag_chunk(w, cf, ready)
end

function chunk_buffer!(w::ZarrWriter, k, c)
    return lock(w.guard) do
        get!(w.buffers[k], c) do
            v = w.schema.variables[k]
            fill_pattern!(Vector{UInt8}(undef, w.chunk_rows[k] * row_bytes(w.schema, v)), v.fill)
        end
    end
end

function write_chunk(w::ZarrWriter, k, c, buffer::Vector{UInt8})
    v = w.schema.variables[k]
    encoded = encode_chunk(w.format.codec, buffer, sizeof(v.eltype))
    atomic_write(joinpath(w.path, v.name, chunk_key(length(v.dims), c)), encoded)
    return nothing
end

function write_attributes!(w::ZarrWriter, a)
    lock(() -> merge!(w.late_attributes, attributes(a)), w.guard)
    return w
end

"""
    finalize!(writer)

For [`ZarrStore`](@ref): write the partially delivered data chunks (fill in
their missing rows), then the remaining `row_written` chunks, then the
metadata if attributes were added. Data chunks without any delivered row stay
absent and read as fill. Nothing is `fsync`ed.
"""
function finalize!(w::ZarrWriter)
    # After a failed write no task is left behind that still writes into the store.
    @sync for k in eachindex(w.buffers), (c, b) in w.buffers[k]
        k == w.flag || Threads.@spawn write_chunk(w, k, c, b)
    end
    for (c, b) in merge(w.buffers[w.flag], w.flags_waiting)
        write_chunk(w, w.flag, c, b)
    end
    foreach(empty!, w.buffers)
    empty!(w.flags_waiting)
    isempty(w.late_attributes) || write_metadata(w)
    return w.path
end

#### Reading back and the compression post-pass

read_json(path) = JSON.parsefile(path)

function read_variable(::ZarrStore, path::AbstractString, name::AbstractString)
    meta = read_json(joinpath(path, name, ".zarray"))
    T = zarr_eltype(meta["dtype"])
    shape, chunks = Vector{Int}(meta["shape"]), Vector{Int}(meta["chunks"])
    data = read_chunks(T, joinpath(path, name), shape, chunks, codec_from_json(meta["compressor"]),
                       zarr_fill_value(T, meta["fill_value"]))
    return text_values(data)
end
text_values(data::AbstractArray{<:FixedText}) = String.(data)
text_values(data::AbstractArray) = data
# A scalar (zero-dimensional) array is one chunk with key "0".
function read_chunks(::Type{T}, dir, shape::Vector{Int}, chunks, codec, fillv) where {T}
    isempty(shape) && return reshape(read_chunks(T, dir, [1], [1], codec, fillv), ())
    data = fill(fillv, reverse(shape)...)
    raw = reinterpret(UInt8, vec(data))
    inner = prod(shape[2:end]; init=1) * sizeof(T)
    for c in 0:cld(shape[1], chunks[1])-1
        file = joinpath(dir, chunk_key(length(shape) - 1, c))
        isfile(file) || continue
        bytes = decode_chunk(codec, read(file), chunks[1] * inner)
        first_row = c * chunks[1]
        copyto!(raw, first_row * inner + 1, bytes, 1, min(chunks[1], shape[1] - first_row) * inner)
    end
    return data
end
zarr_fill_value(::Type{T}, x::Number) where {T<:NumericElement} = T(x)
zarr_fill_value(::Type{T}, x::AbstractString) where {T<:AbstractFloat} = parse(T, x == "Infinity" ? "Inf" : x == "-Infinity" ? "-Inf" : x)
zarr_fill_value(::Type{T}, x) where {T<:FixedText} = zero(T)
# `null`: an undeclared fill (UnmarkedFill); absent chunks read as zero.
zarr_fill_value(::Type{T}, ::Nothing) where {T<:NumericElement} = zero(T)
zarr_fill_value(::Type{T}, ::Nothing) where {T<:FixedText} = zero(T)

"""
    read_schema(::ZarrStore, path) -> (schema, nrows)

For Zarr: the fill bytes of an [`UnmarkedFill`](@ref) variable are not
stored (its `fill_value` is `null`); they read back as the default fill.
"""
read_attributes(::ZarrStore, path::AbstractString) =
    Dict{String,Any}(attributes(k => v for (k, v) in read_json(joinpath(path, ".zmetadata"))["metadata"][".zattrs"]))
variable_names(::ZarrStore, path::AbstractString) =
    sort!([dirname(k) for k in keys(read_json(joinpath(path, ".zmetadata"))["metadata"]) if endswith(k, "/.zarray")])
function read_schema(::ZarrStore, path::AbstractString)
    meta = read_json(joinpath(path, ".zmetadata"))["metadata"]
    flag = meta[ROW_WRITTEN_VARIABLE*"/.zattrs"][ZARR_DIMENSIONS_ATTRIBUTE]
    rowdim = first(flag)
    nrows = Int(first(meta[ROW_WRITTEN_VARIABLE*"/.zarray"]["shape"]))
    own(a) = attributes(k => v for (k, v) in a if k != ZARR_DIMENSIONS_ATTRIBUTE)
    arrays = sort!([(dirname(k), z, meta[dirname(k)*"/.zattrs"]) for (k, z) in meta if endswith(k, "/.zarray")]; by=first)
    isrow(a) = !isempty(a[3][ZARR_DIMENSIONS_ATTRIBUTE]) && first(a[3][ZARR_DIMENSIONS_ATTRIBUTE]) == rowdim
    dims = Dict{String,Int}()
    for (name, z, a) in arrays, (d, n) in zip(a[ZARR_DIMENSIONS_ATTRIBUTE], z["shape"])
        d == rowdim || (dims[d] = n)
    end
    vars = map(filter(isrow, arrays)) do (name, z, a)
        T = zarr_eltype(z["dtype"])
        Variable(name, T, reverse(String.(a[ZARR_DIMENSIONS_ATTRIBUTE][2:end])); attributes=own(a),
                 fill=declared_fill(T, z["fill_value"]),
                 marking=marking_from(z["fill_value"]))
    end
    statics = map(filter(!isrow, arrays)) do (name, z, a)
        T = zarr_eltype(z["dtype"])
        StaticVariable(name, reshape(collect(reinterpret(T, read(joinpath(path, name, chunk_key(max(length(z["shape"]) - 1, 0), 0))))),
                                     Tuple(reverse(Int.(z["shape"])))),
                       reverse(String.(a[ZARR_DIMENSIONS_ATTRIBUTE])); attributes=own(a))
    end
    attrs = attributes(k => v for (k, v) in meta[".zattrs"])
    return ProductSchema(rowdim, [Dimension(d, n) for (d, n) in sort!(collect(dims); by=first)], vars; statics, attributes=attrs), nrows
end
# The fill of a variable read back: its `fill_value`, or the default when undeclared.
declared_fill(::Type{T}, x) where {T} = zarr_fill_value(T, x)
declared_fill(::Type{T}, ::Nothing) where {T} = default_fill(T)

"""
    recompress(path, codec; tasks=Threads.nthreads())

Compress every chunk of an uncompressed Zarr store with `codec`, in parallel over chunk files. The
post-pass alternative to compressing while writing. The compressed store is written beside `path` and
takes its place when it is complete, so the disk needs room for it. After a failure the store at
`path` is unchanged. A process killed at the moment of the exchange can leave nothing at `path`:
rename `<path>$(ZARR_PARTIAL_SUFFIX)<pid>` (compressed) or `<path>$(ZARR_REPLACED_SUFFIX)<pid>`
(the original) back to `path`; both are complete then.
"""
function recompress(path::AbstractString, codec::Codec; tasks::Integer=Threads.nthreads())
    check_format(ZarrStore(codec))
    store = realpath(path)
    compressed, replaced = string.(store, (ZARR_PARTIAL_SUFFIX, ZARR_REPLACED_SUFFIX), getpid())
    try
        write_recompressed(compressed, store, codec, tasks)
        Base.rename(store, replaced)
        try
            Base.rename(compressed, store)
        catch
            Base.rename(replaced, store)
            rethrow()
        end
    catch
        rm(compressed; force=true, recursive=true)
        rethrow()
    end
    rm(replaced; recursive=true)
    return path
end

"""Write the store at `path` with its chunks encoded by `codec` to `target`; other files are copied."""
function write_recompressed(target, path, codec::Codec, tasks)
    consolidated = read_json(joinpath(path, ".zmetadata"))
    meta = consolidated["metadata"]
    element_bytes = Dict{String,Int}()
    for (key, z) in meta
        endswith(key, "/.zarray") || continue
        z["compressor"] === nothing || throw(ArgumentError("$path is already compressed; recompress expects an uncompressed store"))
        z["compressor"] = compressor_json(codec)
        element_bytes[dirname(key)] = sizeof(zarr_eltype(z["dtype"]))
    end
    files = [relpath(joinpath(root, name), path) for (root, _, names) in walkdir(path) for name in names]
    queue = Channel{String}(channel -> foreach(file -> put!(channel, file), files))
    Threads.foreach(queue; ntasks=tasks) do file
        array, bytes = dirname(file), read(joinpath(path, file))
        chunk = haskey(element_bytes, array) && !startswith(basename(file), ".")
        atomic_write(joinpath(target, file), chunk ? encode_chunk(codec, bytes, element_bytes[array]) : bytes)
    end
    for (key, value) in meta
        endswith(key, "/.zarray") && atomic_write(joinpath(target, key), Vector{UInt8}(json_string(value)))
    end
    atomic_write(joinpath(target, ".zmetadata"), Vector{UInt8}(json_string(consolidated)))
    return target
end
writer_type(::ZarrStore{C}) where {C} = ZarrWriter{C}
function check_format(f::ZarrStore)
    applicable(encode_chunk, f.codec, UInt8[], 1) && hasmethod(compressor_json, Tuple{typeof(f.codec)}) ||
        throw(ArgumentError("ZarrStore cannot store $(typeof(f.codec)); load Blosc (`import Blosc`) for compressed Zarr"))
    return f
end
abort!(w::ZarrWriter) = lock(w.guard) do
    foreach(empty!, w.buffers)
    empty!(w.flags_waiting)
    nothing
end
