# netCDF classic CDF-5 ("64-bit data") with fixed-size variables only.
#
# A netCDF library writes the header (dimensions, variables, attributes and the
# begin offset of each variable); see the NCDatasets extension. Every variable
# is then one contiguous big-endian block, slowest axis = row, so a row block
# sits at `begin + (row - 1) * row_bytes`. Tasks write disjoint rows with
# `pwrite` on one shared descriptor; no lock is needed for data.

"""
    CDF5(; header_reserve_bytes=$CDF5_HEADER_RESERVE_BYTES)

netCDF classic CDF-5 product with fixed-size variables, written in parallel
by positioned writes. Uncompressed by construction (the classic format has no
compression). Readable by netCDF-C >= 4.4 (ncdump, NCDatasets, netCDF4-python,
xarray) and PnetCDF.

The header keeps at least `header_reserve_bytes` free bytes, and at least as
many as the global attributes known at creation take, so that attributes
added before [`finalize!`](@ref) normally fit in place. If they do not, the
file is rewritten once with a larger header at finalisation.
"""
struct CDF5 <: ProductFormat
    header_reserve_bytes::Int
end
CDF5(; header_reserve_bytes::Integer=CDF5_HEADER_RESERVE_BYTES) =
    header_reserve_bytes >= 0 ? CDF5(Int(header_reserve_bytes)) : throw(ArgumentError("a header reserve cannot be negative"))

# Format facts (netCDF classic format specification, CDF-5 variant).
const CDF5_MAGIC = UInt8['C', 'D', 'F', 0x05]
const NC_DIMENSION_TAG = Int32(10)
const NC_VARIABLE_TAG = Int32(11)
const NC_ATTRIBUTE_TAG = Int32(12)
const NC_BYTE, NC_CHAR, NC_SHORT, NC_INT, NC_FLOAT, NC_DOUBLE = Int32.(1:6)
const NC_UBYTE, NC_USHORT, NC_UINT, NC_INT64, NC_UINT64 = Int32.(7:11)
const CDF_PADDING = 4
# Tag of an empty dimension, attribute or variable list (ABSENT = ZERO ZERO).
const NC_ABSENT_TAG = Int32(0)

nc_type(::Type{Int8}) = NC_BYTE
nc_type(::Type{UInt8}) = NC_UBYTE
nc_type(::Type{Int16}) = NC_SHORT
nc_type(::Type{UInt16}) = NC_USHORT
nc_type(::Type{Int32}) = NC_INT
nc_type(::Type{UInt32}) = NC_UINT
nc_type(::Type{Int64}) = NC_INT64
nc_type(::Type{UInt64}) = NC_UINT64
nc_type(::Type{Float32}) = NC_FLOAT
nc_type(::Type{Float64}) = NC_DOUBLE
nc_type(::Type{<:FixedText}) = NC_CHAR

const NC_JULIA_TYPES = Dict(NC_BYTE => Int8, NC_UBYTE => UInt8, NC_SHORT => Int16, NC_USHORT => UInt16,
                            NC_INT => Int32, NC_UINT => UInt32, NC_INT64 => Int64, NC_UINT64 => UInt64,
                            NC_FLOAT => Float32, NC_DOUBLE => Float64, NC_CHAR => UInt8)

# Byte swapping between native little-endian rows and the big-endian file.
swap_unit(::Type{T}) where {T<:Union{Int8,UInt8,FixedText}} = UInt8
swap_unit(::Type{T}) where {T<:Union{Int16,UInt16}} = UInt16
swap_unit(::Type{T}) where {T<:Union{Int32,UInt32,Float32}} = UInt32
swap_unit(::Type{T}) where {T<:Union{Int64,UInt64,Float64}} = UInt64

"""Copy `nbytes` from `src` to `dst` converting elements of type `T` between byte orders."""
swap_copy!(dst::Ptr{UInt8}, src::Ptr{UInt8}, nbytes::Integer, ::Type{T}) where {T} = swap_units!(dst, src, nbytes, swap_unit(T))
swap_units!(dst::Ptr{UInt8}, src::Ptr{UInt8}, nbytes::Integer, ::Type{UInt8}) = (unsafe_copyto!(dst, src, nbytes); dst)
function swap_units!(dst::Ptr{UInt8}, src::Ptr{UInt8}, nbytes::Integer, ::Type{U}) where {U<:Unsigned}
    d, s = Ptr{U}(dst), Ptr{U}(src)
    @inbounds for i in 1:div(nbytes, sizeof(U))
        unsafe_store!(d, bswap(unsafe_load(s, i)), i)
    end
    return dst
end

# Positioned IO on a raw descriptor. Concurrent calls with disjoint ranges are
# safe. Interrupted calls are retried; a call that makes no progress is an error.
"""A positioned system call: `pwrite(2)` or `pread(2)`."""
struct PositionedWrite end
struct PositionedRead end
positioned(::PositionedWrite, fd, ptr, n, offset) = ccall(:pwrite, Cssize_t, (Cint, Ptr{UInt8}, Csize_t, Int64), fd, ptr, n, offset)
positioned(::PositionedRead, fd, ptr, n, offset) = ccall(:pread, Cssize_t, (Cint, Ptr{UInt8}, Csize_t, Int64), fd, ptr, n, offset)
call_name(::PositionedWrite) = "pwrite"
call_name(::PositionedRead) = "pread"

function positioned_all(call, io::IOStream, ptr::Ptr{UInt8}, n::Integer, offset::Integer)
    done = 0
    while done < n
        k = positioned(call, fd(io), ptr + done, min(n - done, PWRITE_MAX_BYTES), offset + done)
        if k < 0
            code = Libc.errno()
            code == Libc.EINTR && continue
            throw(SystemError("$(call_name(call)) $(io.name)", code))
        end
        k == 0 && throw(EOFError())
        done += k
    end
    return n
end
pwrite_all(io::IOStream, ptr::Ptr{UInt8}, n::Integer, offset::Integer) = positioned_all(PositionedWrite(), io, ptr, n, offset)
pread_all(io::IOStream, ptr::Ptr{UInt8}, n::Integer, offset::Integer) = positioned_all(PositionedRead(), io, ptr, n, offset)
"""
Write all of `bytes` at `offset`, or throw. Every file of the package is written this way: on a
full disk `write(::IOStream, bytes)` returns a short count for large arrays and reports no error.
"""
pwrite_bytes(io::IOStream, bytes::Vector{UInt8}, offset::Integer) =
    GC.@preserve bytes pwrite_all(io, pointer(bytes), length(bytes), offset)

"""
    write_then_rename(f, tmp, path)

Write a file with `f(io)` under the name `tmp` and rename it to `path`, replacing a file there. When
anything fails, `tmp` is removed and the file at `path` stays as it was.
"""
function write_then_rename(f, tmp::AbstractString, path::AbstractString)
    try
        open(f, tmp, "w")
        Base.rename(tmp, path)      # unlike `mv(…; force=true)`, never deletes the old file first
    catch
        rm(tmp; force=true)
        rethrow()
    end
    return path
end

#### Row layouts
#
# With rows, the row dimension is an ordinary fixed dimension and every
# variable is one contiguous block in definition order. Without rows netCDF
# needs the unlimited dimension (a fixed dimension cannot have length 0): the
# row variables become record variables with no records, placed after the
# static (fixed) variables, as netCDF-C lays them out.

"""Stored bytes of a variable's data section."""
classic_bytes(v::Variable, s, rows::FixedRows) = row_bytes(s, v) * nrows(rows)
classic_bytes(v::Variable, s, ::NoRows) = 0
classic_bytes(v::StaticVariable, s, rows) = length(v.data)
"""The `vsize` header field: padded data bytes, or the padded size of one record."""
classic_vsize(v::Variable, s, rows::FixedRows) = padded(classic_bytes(v, s, rows))
classic_vsize(v::Variable, s, ::NoRows) = padded(row_bytes(s, v))
classic_vsize(v::StaticVariable, s, rows) = padded(length(v.data))

aligned(n) = cld(n, CDF5_VARIABLE_ALIGNMENT) * CDF5_VARIABLE_ALIGNMENT

"""Data offsets as netCDF-C assigns them (`NC_begins`), row variables then statics."""
function classic_begins(s::ProductSchema, rows::FixedRows, header_bytes, reserve)
    return consecutive(aligned(header_bytes + reserve), [classic_vsize(v, s, rows) for v in vcat(s.variables, s.statics)])
end
function classic_begins(s::ProductSchema, rows::NoRows, header_bytes, reserve)
    static_sizes = [classic_vsize(v, s, rows) for v in s.statics]
    begin_rec = aligned(aligned(header_bytes + reserve) + sum(static_sizes; init=0))
    return vcat(consecutive(begin_rec, [classic_vsize(v, s, rows) for v in s.variables]),
                consecutive(aligned(header_bytes + reserve), static_sizes))
end
"""Offsets of blocks of `sizes` bytes laid out one after another from `start`."""
consecutive(start, sizes) = Int64.(start .+ cumsum(sizes) .- sizes)
"""End of the data: the file length of a complete product (without rows: where records would begin)."""
classic_end(s::ProductSchema, rows::FixedRows, begins) =
    maximum(b + padded(classic_bytes(v, s, rows)) for (v, b) in zip(vcat(s.variables, s.statics), begins); init=Int64(0))
classic_end(s::ProductSchema, rows::NoRows, begins) =
    max(first(begins),                      # the first record variable (row_written always exists)
        maximum(b + padded(classic_bytes(v, s, rows)) for (v, b) in zip(s.statics, begins[length(s.variables)+1:end]); init=Int64(0)))

#### Header parsing (used to locate data and to verify the library's layout)

"""A dimension as stored in a classic header; length 0 is the unlimited dimension."""
struct ClassicDimension
    name::String
    length::Int64
end
struct ClassicVariable
    name::String
    dimids::Vector{Int}
    attributes::Attributes
    nc_type::Int32
    vsize::Int64
    start::Int64
end
struct ClassicHeader
    numrecs::Int64
    dims::Vector{ClassicDimension}
    attributes::Attributes
    variables::Vector{ClassicVariable}
    header_bytes::Int64
    path::String
end

# Reads the file on demand while the header is parsed.
mutable struct HeaderCursor
    io::IOStream
    bytes::Vector{UInt8}
    position::Int
end
function need!(c::HeaderCursor, n::Integer)
    short = c.position + n - 1 - length(c.bytes)
    short > 0 || return c
    more = read(c.io, max(short, CDF5_HEADER_READ_BYTES))
    length(more) >= short || throw(ArgumentError("truncated CDF-5 header"))
    append!(c.bytes, more)
    return c
end
function take_bytes!(c::HeaderCursor, n::Integer, stored::Integer=n)
    need!(c, stored)
    raw = c.bytes[c.position:c.position+n-1]
    c.position += stored
    return raw
end
read_be!(c::HeaderCursor, ::Type{T}) where {T} = ntoh(only(reinterpret(T, take_bytes!(c, sizeof(T)))))
padded(n) = cld(n, CDF_PADDING) * CDF_PADDING
take_name!(c::HeaderCursor) = (n = read_be!(c, Int64); String(take_bytes!(c, n, padded(n))))
function take_values!(c::HeaderCursor, type::Int32, n::Integer)
    T = NC_JULIA_TYPES[type]
    return attribute_values(Val(type), T, take_bytes!(c, n * sizeof(T), padded(n * sizeof(T))), n)
end
attribute_values(::Val{NC_CHAR}, ::Type, raw, n) = String(raw)
attribute_values(::Val, ::Type{T}, raw, n) where {T} = scalar_or_list(ntoh.(collect(reinterpret(T, raw))), n)
scalar_or_list(values, n) = n == 1 ? only(values) : values
function take_attributes!(c::HeaderCursor)
    tag, n = read_be!(c, Int32), read_be!(c, Int64)
    tag in (NC_ABSENT_TAG, NC_ATTRIBUTE_TAG) || throw(ArgumentError("corrupt CDF-5 attribute list"))
    a = Attributes()
    for _ in 1:n
        name = take_name!(c)
        type, count = read_be!(c, Int32), read_be!(c, Int64)
        a[name] = attribute_value(take_values!(c, type, count))
    end
    return a
end

"""Parse the header of a CDF-5 file (any header size)."""
read_classic_header(path::AbstractString) = open(io -> parse_classic_header(io, path), path)
function parse_classic_header(io::IOStream, path)
    c = HeaderCursor(io, UInt8[], 1)
    take_bytes!(c, length(CDF5_MAGIC)) == CDF5_MAGIC || throw(ArgumentError("$path is not a netCDF CDF-5 file"))
    numrecs = read_be!(c, Int64)
    tag, n = read_be!(c, Int32), read_be!(c, Int64)
    tag in (NC_ABSENT_TAG, NC_DIMENSION_TAG) || throw(ArgumentError("corrupt CDF-5 dimension list"))
    dims = [ClassicDimension(take_name!(c), read_be!(c, Int64)) for _ in 1:n]
    gatts = take_attributes!(c)
    tag, n = read_be!(c, Int32), read_be!(c, Int64)
    tag in (NC_ABSENT_TAG, NC_VARIABLE_TAG) || throw(ArgumentError("corrupt CDF-5 variable list"))
    vars = map(1:n) do _
        name = take_name!(c)
        ndim = read_be!(c, Int64)
        dimids = [Int(read_be!(c, Int64)) + 1 for _ in 1:ndim]
        atts = take_attributes!(c)
        type = read_be!(c, Int32)
        vsize = read_be!(c, Int64)
        start = read_be!(c, Int64)
        ClassicVariable(name, dimids, atts, type, vsize, start)
    end
    return ClassicHeader(numrecs, dims, gatts, vars, c.position - 1, String(path))
end
function classic_variable(header::ClassicHeader, name)
    i = findfirst(v -> v.name == name, header.variables)
    isnothing(i) && throw(ArgumentError("no variable $name in $(header.path)"))
    return header.variables[i]
end

#### Writer

"""A CDF-5 product open for parallel row writes."""
struct CDF5Writer <: ProductWriter
    schema::ProductSchema
    path::String
    io::IOStream
    nrows::Int
    offsets::Vector{Int64}
    row_bytes::Vector{Int}
    ledger::RowLedger
    late_attributes::Attributes
    reserve::Int
    guard::ReentrantLock
end
schema(w::CDF5Writer) = w.schema
ledger(w::CDF5Writer) = w.ledger

"""
    create_classic_header(path, schema, nrows; reserve)

Create the same CDF-5 file with netCDF-C (NCDatasets extension). Not used for
writing; tests compare it byte for byte with [`classic_header`](@ref).
"""
function create_classic_header end

#### Header encoding (netCDF classic format specification, CDF-5 variant)

write_be(io, x) = write(io, hton(x))
pad_to_four(io, n) = write(io, zeros(UInt8, padded(n) - n))
function put_name(io, name::AbstractString)
    bytes = codeunits(name)
    write_be(io, Int64(length(bytes)))
    write(io, bytes)
    pad_to_four(io, length(bytes))
end
put_values(io, x::String) = (write_be(io, NC_CHAR); write_be(io, Int64(ncodeunits(x))); write(io, codeunits(x)); pad_to_four(io, ncodeunits(x)))
# Classic files have no string arrays: a list becomes lines of one text attribute.
put_values(io, x::Vector{String}) = put_values(io, join(x, '\n'))
put_values(io, x::Real) = put_values(io, [x])
function put_values(io, x::Vector{T}) where {T<:Real}
    write_be(io, nc_type(T))
    write_be(io, Int64(length(x)))
    foreach(v -> write_be(io, v), x)
    pad_to_four(io, length(x) * sizeof(T))
end
function put_attributes(io, pairs)
    write_be(io, isempty(pairs) ? NC_ABSENT_TAG : NC_ATTRIBUTE_TAG)
    write_be(io, Int64(length(pairs)))
    for (name, value) in pairs
        put_name(io, name)
        put_values(io, value)
    end
end
"""Bytes the global attributes take in a classic header."""
attribute_header_bytes(a::Attributes) = length(take!((io = IOBuffer(); put_attributes(io, sort!(collect(a); by=first)); io)))

# Same order as the netCDF-C definition calls in the extension: variable
# attributes sorted by name, then `_FillValue` when the fill is marked.
variable_attributes(v::Variable) = vcat(sort!(collect(v.attributes); by=first), fill_attributes(v))
variable_attributes(v::StaticVariable) = sort!(collect(v.attributes); by=first)

classic_dimensions(s::ProductSchema, rows) =
    vcat(ClassicDimension(s.row_dimension, nrows(rows)), [ClassicDimension(d.name, d.length) for d in s.dimensions],
         [ClassicDimension(text_dimension(FixedText{w}), w) for w in text_widths(s)])
classic_dimension_names(v::Variable, s) = vcat(s.row_dimension, reverse(v.dims), classic_text_axis(v.eltype))
classic_dimension_names(v::StaticVariable, s) = vcat(reverse(v.dims), classic_text_axis(v.eltype))
classic_text_axis(::Type{T}) where {T<:FixedText} = [text_dimension(T)]
classic_text_axis(::Type) = String[]

"""
    classic_header(schema, rows, attributes, begins) -> Vector{UInt8}

Encode the CDF-5 header for `rows` ([`FixedRows`](@ref) or [`NoRows`](@ref)).
`begins` are the data offsets of the row variables followed by the static
variables.
"""
function classic_header(s::ProductSchema, rows, attributes::Attributes, begins::Vector{Int64})
    io = IOBuffer()
    write(io, CDF5_MAGIC)
    write_be(io, Int64(0))                                  # numrecs: no records
    dims = classic_dimensions(s, rows)
    write_be(io, NC_DIMENSION_TAG)
    write_be(io, Int64(length(dims)))
    for d in dims
        put_name(io, d.name)
        write_be(io, Int64(d.length))
    end
    put_attributes(io, sort!(collect(attributes); by=first))
    ids = Dict(d.name => i - 1 for (i, d) in enumerate(dims))
    vars = vcat(s.variables, s.statics)
    write_be(io, isempty(vars) ? NC_ABSENT_TAG : NC_VARIABLE_TAG)
    write_be(io, Int64(length(vars)))
    for (v, start) in zip(vars, begins)
        put_name(io, v.name)
        names = classic_dimension_names(v, s)
        write_be(io, Int64(length(names)))
        foreach(n -> write_be(io, Int64(ids[n])), names)
        put_attributes(io, variable_attributes(v))
        write_be(io, nc_type(v.eltype))
        write_be(io, Int64(classic_vsize(v, s, rows)))
        write_be(io, start)
    end
    return take!(io)
end

"""
    header_reserve(format, schema) -> Int

Free header bytes a new CDF-5 product keeps for attributes added later: the
format's `header_reserve_bytes`, or the size of the global attributes known
at creation if that is larger (late attributes of the same size then fit).
"""
header_reserve(f::CDF5, s::ProductSchema) = max(f.header_reserve_bytes, attribute_header_bytes(s.attributes))

"""Header bytes and data offsets of a product (the header length does not depend on the offsets)."""
function classic_encoding(s::ProductSchema, rows, attributes::Attributes, reserve)
    nvars = length(s.variables) + length(s.statics)
    begins = classic_begins(s, rows, length(classic_header(s, rows, attributes, zeros(Int64, nvars))), reserve)
    return classic_header(s, rows, attributes, begins), begins
end

"""
    create(format, path, schema, nrows) -> writer

For [`CDF5`](@ref): write the complete header and create the file sparse at
its full size; data sections stay unwritten (zero) until rows arrive.
"""
function create(f::CDF5, path::AbstractString, s::ProductSchema, nrows::Integer)
    rows = row_count(nrows)
    ispath(path) && throw(ArgumentError("output already exists: $path"))
    reserve = header_reserve(f, s)
    header, begins = classic_encoding(s, rows, s.attributes, reserve)
    open(path, "w") do io
        pwrite_bytes(io, header, 0)
        # No fill: the data sections stay sparse until rows arrive.
        truncate(io, max(classic_end(s, rows, begins), length(header)))
    end
    return open_classic(s, path, nrows, RowLedger(nrows), reserve)
end

function open_classic(s::ProductSchema, path, nrows, ledger::RowLedger, reserve)
    header = read_classic_header(path)
    rows = row_count(nrows)
    offsets, sizes = classic_layout(header, s, rows)
    io = open(path, "r+")
    # The library leaves unwritten (no-fill) data out of the file; extend it so
    # that the layout is complete and an interrupted run stays readable.
    start = Dict(v.name => v.start for v in header.variables)
    total = max(header.header_bytes, classic_end(s, rows, [start[v.name] for v in vcat(s.variables, s.statics)]))
    filesize(path) < total && truncate(io, total)
    w = CDF5Writer(s, String(path), io, Int(nrows), offsets, [row_bytes(s, v) for v in s.variables],
                   ledger, Attributes(), reserve, ReentrantLock())
    write_statics!(w, header)
    return w
end

# Locate each row variable and verify the library's offsets and sizes against
# the schema, so that positioned writes cannot land outside a variable.
function classic_layout(header::ClassicHeader, s::ProductSchema, rows)
    byname = Dict(v.name => v for v in header.variables)
    starts = sort!([v.start for v in header.variables])
    offsets, sizes = Int64[], Int64[]
    for v in s.variables
        cv = get(byname, v.name) do
            throw(ArgumentError("variable $(v.name) missing from the netCDF header"))
        end
        cv.nc_type == nc_type(v.eltype) || throw(ArgumentError("netCDF type of $(v.name) differs from the schema"))
        bytes = classic_bytes(v, s, rows)
        cv.vsize in (classic_vsize(v, s, rows), bytes) ||
            throw(ArgumentError("netCDF size of $(v.name) is $(cv.vsize) bytes, schema needs $bytes"))
        next = findfirst(>(cv.start), starts)
        isnothing(next) || cv.start + bytes <= starts[next] ||
            throw(ArgumentError("netCDF variable $(v.name) overlaps the next variable"))
        cv.start >= header.header_bytes || throw(ArgumentError("netCDF variable $(v.name) starts inside the header"))
        push!(offsets, cv.start)
        push!(sizes, bytes)
    end
    return offsets, sizes
end

function write_statics!(w::CDF5Writer, header::ClassicHeader)
    byname = Dict(v.name => v for v in header.variables)
    for v in w.schema.statics
        buffer = similar(v.data)
        GC.@preserve buffer v swap_copy!(pointer(buffer), pointer(v.data), length(v.data), v.eltype)
        pwrite_bytes(w.io, buffer, byname[v.name].start)
    end
    return w
end

"""
    write_rows!(writer, batch)

For [`CDF5`](@ref): byte-swap each run of consecutive rows into a scratch
buffer of at most `$WRITE_SCRATCH_BYTES` bytes (or one row, if larger) and
`pwrite` it. Variables are written in schema order, so `$ROW_WRITTEN_VARIABLE`
(the last variable) reaches the file after the row's data.
"""
function write_rows!(w::CDF5Writer, b::RowBatch)
    check_batch(w.schema, b)
    claim_rows!(w.ledger, b.rows)
    runs = row_runs(b.rows)
    longest = maximum(r -> r[3], runs; init=0)
    widest = maximum(w.row_bytes; init=0)
    scratch = Vector{UInt8}(undef, max(widest, min(WRITE_SCRATCH_BYTES, widest * longest)))
    GC.@preserve scratch for (k, v) in enumerate(w.schema.variables)
        rb = w.row_bytes[k]
        column = b.columns[k]
        GC.@preserve column for (position, row, count) in runs, (first, n) in blocks(count, rows_per_buffer(length(scratch), rb))
            swap_copy!(pointer(scratch), pointer(column, (position - 1 + first) * rb + 1), rb * n, v.eltype)
            pwrite_all(w.io, pointer(scratch), rb * n, w.offsets[k] + (row - 1 + first) * rb)
        end
    end
    return w
end

function write_attributes!(w::CDF5Writer, a)
    lock(() -> merge!(w.late_attributes, attributes(a)), w.guard)
    return w
end

"""Write fill values into every row that was never delivered."""
function fill_unwritten!(w::CDF5Writer)
    missing_rows = unwritten_rows(w.ledger)
    isempty(missing_rows) && return w
    runs = row_runs(missing_rows)
    longest = maximum(r -> r[3], runs)
    for (k, v) in enumerate(w.schema.variables)
        rb = w.row_bytes[k]
        # One bounded block of fill rows, written as often as each run needs.
        rows_per_block = min(rows_per_buffer(FILL_BLOCK_BYTES, rb), longest)
        native = fill_pattern!(Vector{UInt8}(undef, rb * rows_per_block), v.fill)
        block = similar(native)
        GC.@preserve native block swap_copy!(pointer(block), pointer(native), length(native), v.eltype)
        GC.@preserve block for (_, row, count) in runs, (first, n) in blocks(count, rows_per_block)
            pwrite_all(w.io, pointer(block), rb * n, w.offsets[k] + (row - 1 + first) * rb)
        end
    end
    return w
end

"""
    finalize!(writer)

For [`CDF5`](@ref): fill the rows never written, add the late attributes to
the header (in place when they fit the reserve, otherwise by rewriting the
file once with a larger header) and close. Nothing is `fsync`ed.
"""
function finalize!(w::CDF5Writer)
    fill_unwritten!(w)
    flush(w.io)
    isempty(w.late_attributes) || write_late_attributes!(w)
    close(w.io)
    return w.path
end
abort!(w::CDF5Writer) = (isopen(w.io) && close(w.io); nothing)

function write_late_attributes!(w::CDF5Writer)
    header = read_classic_header(w.path)
    start = Dict(v.name => v.start for v in header.variables)
    begins = [start[v.name] for v in vcat(w.schema.variables, w.schema.statics)]
    attrs = merge(header.attributes, w.late_attributes)
    rows = row_count(w.nrows)
    bytes = classic_header(w.schema, rows, attrs, begins)
    # The free space ends where the first data section begins.
    if length(bytes) <= minimum(begins; init=typemax(Int64))
        pwrite_bytes(w.io, bytes, 0)
    else
        rewrite_classic!(w, header, attrs)
    end
    return w
end

"""
    rewrite_classic!(writer, header, attributes)

Copy the product into a new file whose header holds `attributes` and keeps
the writer's reserve again, then rename it over the product. Used when late
attributes outgrow the header reserve.
"""
function rewrite_classic!(w::CDF5Writer, old::ClassicHeader, attrs::Attributes)
    s, rows = w.schema, row_count(w.nrows)
    header, begins = classic_encoding(s, rows, attrs, w.reserve + attribute_header_bytes(attrs))
    start = Dict(v.name => v.start for v in old.variables)
    tmp = string(w.path, CDF5_REWRITE_SUFFIX, getpid())
    buffer = Vector{UInt8}(undef, CDF5_REWRITE_BLOCK_BYTES)
    write_then_rename(tmp, w.path) do out
        pwrite_bytes(out, header, 0)
        GC.@preserve buffer for (v, b) in zip(vcat(s.variables, s.statics), begins), (first, n) in blocks(classic_bytes(v, s, rows), length(buffer))
            pread_all(w.io, pointer(buffer), n, start[v.name] + first)
            pwrite_all(out, pointer(buffer), n, b + first)
        end
        truncate(out, max(classic_end(s, rows, begins), length(header)))
    end
    return w
end

#### Reading back and reopening

function classic_schema(header::ClassicHeader)
    flag = findfirst(v -> v.name == ROW_WRITTEN_VARIABLE, header.variables)
    isnothing(flag) && throw(ArgumentError("not a RetrievalIO product: no $ROW_WRITTEN_VARIABLE variable"))
    rowdim = only(header.variables[flag].dimids)
    # The text dimensions are the last axis of the char variables; the encoder adds them again.
    text = Set(last(v.dimids) for v in header.variables if v.nc_type == NC_CHAR)
    dims = [Dimension(d.name, d.length) for (i, d) in enumerate(header.dims) if i != rowdim && !(i in text)]
    element(v) = classic_element(Val(v.nc_type), header, v)
    julia_dims(v) = [header.dims[i].name for i in reverse(classic_value_axes(Val(v.nc_type), v.dimids)) if i != rowdim]
    declared(v) = get(v.attributes, FILL_VALUE_ATTRIBUTE, nothing)
    own(v) = filter(p -> first(p) != FILL_VALUE_ATTRIBUTE, v.attributes)
    rows = [Variable(v.name, element(v), julia_dims(v); attributes=own(v),
                     fill=only(reinterpret(element(v), fill_bytes(element(v), declared(v)))), marking=marking_from(declared(v)))
            for v in header.variables if !isempty(v.dimids) && first(v.dimids) == rowdim]
    statics = [StaticVariable(v.name, element(v), julia_dims(v), own(v), classic_static_bytes(header, v))
               for v in header.variables if isempty(v.dimids) || first(v.dimids) != rowdim]
    return ProductSchema(header.dims[rowdim].name, dims, rows; statics, attributes=header.attributes),
           Int(header.dims[rowdim].length)
end
classic_element(::Val{NC_CHAR}, header, v) = FixedText{Int(header.dims[last(v.dimids)].length)}
classic_element(::Val{T}, header, v) where {T} = NC_JULIA_TYPES[T]
# Axes holding values (the text axis of a char variable holds the bytes of one value).
classic_value_axes(::Val{NC_CHAR}, dimids) = dimids[1:end-1]
classic_value_axes(::Val, dimids) = dimids
"""Native-order bytes of a static variable of a classic header."""
function classic_static_bytes(header::ClassicHeader, v::ClassicVariable)
    T = NC_JULIA_TYPES[v.nc_type]
    nbytes = prod((header.dims[i].length for i in v.dimids); init=1) * sizeof(T)
    raw, native = Vector{UInt8}(undef, nbytes), Vector{UInt8}(undef, nbytes)
    open(io -> GC.@preserve(raw, pread_all(io, pointer(raw), nbytes, v.start)), header.path)
    GC.@preserve raw native swap_copy!(pointer(native), pointer(raw), nbytes, T)
    return native
end
# An undeclared (unmarked) fill is not stored in the file; it reads back as the default.
fill_bytes(::Type{T}, ::Nothing) where {T<:NumericElement} = element_bytes(default_fill(T))
fill_bytes(::Type{T}, x) where {T<:NumericElement} = element_bytes(T(x))
fill_bytes(::Type{T}, x) where {T<:FixedText} = element_bytes(zero(T))

"""
    read_schema(format, path) -> (schema, nrows)

The schema and row count of a product on disk (global attributes included).
"""
read_schema(::CDF5, path::AbstractString) = classic_schema(read_classic_header(path))
read_attributes(f::CDF5, path::AbstractString) = Dict{String,Any}(first(read_schema(f, path)).attributes)
variable_names(::CDF5, path::AbstractString) = [v.name for v in read_classic_header(path).variables]

"""
    reopen(format, path) -> writer

For [`CDF5`](@ref): continue writing a finished or interrupted product; rows
whose `$ROW_WRITTEN_VARIABLE` is set are kept, the others can be written.
"""
function reopen(f::CDF5, path::AbstractString)
    s, nrows = read_schema(f, path)
    written = read_variable(f, path, ROW_WRITTEN_VARIABLE)
    return open_classic(s, path, nrows, RowLedger(Vector{UInt8}(written)), header_reserve(f, s))
end

function read_variable(::CDF5, path::AbstractString, name::AbstractString)
    header = read_classic_header(path)
    v = classic_variable(header, name)
    shape = Tuple(Int(header.dims[i].length) for i in reverse(v.dimids))
    T = NC_JULIA_TYPES[v.nc_type]
    data = Array{T}(undef, shape)
    raw = Vector{UInt8}(undef, sizeof(data))
    open(path) do io
        GC.@preserve raw pread_all(io, pointer(raw), length(raw), v.start)
    end
    GC.@preserve raw data swap_copy!(Ptr{UInt8}(pointer(data)), pointer(raw), length(raw), T)
    return values_of(Val(v.nc_type), data)
end
values_of(::Val{NC_CHAR}, bytes) = text_array(bytes)
values_of(::Val, data) = data
"""Collapse a byte array whose first axis holds text into an array of strings."""
text_array(bytes::AbstractArray{UInt8}) =
    map(c -> String(collect(Iterators.takewhile(!iszero, c))), eachslice(bytes; dims=Tuple(2:ndims(bytes))))
writer_type(::CDF5) = CDF5Writer
