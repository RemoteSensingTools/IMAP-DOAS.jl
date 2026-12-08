module RetrievalIONCDatasetsExt

# netCDF-C through NCDatasets: the netCDF-4 backend, and a library-made CDF-5
# header against which tests check the package's own header encoder.

import NCDatasets as NC
using RetrievalIO
import RetrievalIO: create_classic_header, create_netcdf4, check_netcdf4, write_rows!,
    write_attributes!, finalize!, abort!, read_variable, read_attributes, variable_names, writer_type, schema, ledger
using RetrievalIO: ProductSchema, Variable, StaticVariable, FixedText, Attributes, RowBatch, NetCDF4,
    Codec, Uncompressed, Deflate, Zstd, NoShuffle, ByteShuffle, Contiguous, RowChunks,
    row_shape, row_bytes, row_runs, claim_rows!, check_batch, fill_pattern!, FILL_BLOCK_BYTES, text_widths, text_dimension, text_width,
    nc_type, unsupported, CDF5_VARIABLE_ALIGNMENT, attributes, fill_attributes, RowLedger, unwritten_rows,
    FixedRows, NoRows, nrows, row_count, blocks, rows_per_buffer, header_reserve

# netCDF-C facts not exported by NCDatasets.
const H5Z_FILTER_ZSTD = 32015
const NC_STRING_TYPE = NC.NC_STRING

locked(f) = lock(f, NC.NETCDF_LOCK)

#### Definitions shared by both netCDF flavours

put_attribute(ncid, varid, name, x::String, ::Type) = NC.nc_put_att(ncid, varid, name, x)
put_attribute(ncid, varid, name, x::Real, ::Type) = NC.nc_put_att(ncid, varid, name, nc_type(typeof(x)), [x])
put_attribute(ncid, varid, name, x::Vector{T}, ::Type) where {T<:Real} = NC.nc_put_att(ncid, varid, name, nc_type(T), x)
# Classic files have no string arrays: lines of one text attribute instead.
put_attribute(ncid, varid, name, x::Vector{String}, ::Type{RetrievalIO.CDF5}) = NC.nc_put_att(ncid, varid, name, join(x, '\n'))
put_attribute(ncid, varid, name, x::Vector{String}, ::Type{<:NetCDF4}) =
    GC.@preserve x NC.nc_put_att(ncid, varid, name, NC_STRING_TYPE, pointer.(x))

# The `_FillValue` of a marked fill; nothing for an unmarked one.
put_fill(ncid, varid, v::Variable, F) = foreach(((k, x),) -> NC.nc_put_att(ncid, varid, k, nc_type(typeof(x)), [x]), fill_attributes(v))

# Without rows the row dimension is the unlimited one (length 0 means unlimited).
function define_dimensions(ncid, s::ProductSchema, rows)
    ids = Dict{String,Cint}()
    ids[s.row_dimension] = NC.nc_def_dim(ncid, s.row_dimension, nrows(rows))
    for d in s.dimensions
        ids[d.name] = NC.nc_def_dim(ncid, d.name, d.length)
    end
    for w in text_widths(s)
        name = text_dimension(FixedText{w})
        ids[name] = NC.nc_def_dim(ncid, name, w)
    end
    return ids
end

# netCDF lists dimensions slowest first: reverse of the Julia order.
c_dimensions(v::Variable, s) = vcat(s.row_dimension, reverse(v.dims), text_axis(v.eltype))
c_dimensions(v::StaticVariable, s) = vcat(reverse(v.dims), text_axis(v.eltype))
text_axis(::Type{T}) where {T<:FixedText} = [text_dimension(T)]
text_axis(::Type) = String[]

function define_variables(ncid, s::ProductSchema, dims, F)
    varids = Dict{String,Cint}()
    for v in Iterators.flatten((s.variables, s.statics))
        id = NC.nc_def_var(ncid, v.name, nc_type(v.eltype), Cint[dims[d] for d in c_dimensions(v, s)])
        varids[v.name] = id
        for (k, x) in sort!(collect(v.attributes); by=first)
            put_attribute(ncid, id, k, x, F)
        end
    end
    for v in s.variables
        put_fill(ncid, varids[v.name], v, F)
    end
    for (k, x) in sort!(collect(s.attributes); by=first)
        put_attribute(ncid, NC.NC_GLOBAL, k, x, F)
    end
    return varids
end

#### CDF-5 header

function create_classic_header(path::AbstractString, s::ProductSchema, nrows::Integer;
                               reserve::Integer=header_reserve(RetrievalIO.CDF5(), s))
    locked() do
        ncid = NC.nc_create(path, NC.NC_CLOBBER | NC.NC_64BIT_DATA)
        try
            old = Ref{Cint}(0)
            NC.check(ccall((:nc_set_fill, NC.libnetcdf), Cint, (Cint, Cint, Ptr{Cint}), ncid, NC.NC_NOFILL, old))
            dims = define_dimensions(ncid, s, row_count(nrows))
            define_variables(ncid, s, dims, RetrievalIO.CDF5)
            NC.check(ccall((:nc__enddef, NC.libnetcdf), Cint, (Cint, Csize_t, Csize_t, Csize_t, Csize_t),
                           ncid, reserve, CDF5_VARIABLE_ALIGNMENT, 0, CDF5_VARIABLE_ALIGNMENT))
        finally
            NC.nc_close(ncid)
        end
    end
    return path
end

#### netCDF-4 backend

struct NetCDF4Writer{F<:NetCDF4} <: RetrievalIO.ProductWriter
    schema::ProductSchema
    path::String
    format::F
    ncid::Cint
    varids::Vector{Cint}
    nrows::Int
    ledger::RowLedger
    guard::ReentrantLock
    open::Base.RefValue{Bool}
end
schema(w::NetCDF4Writer) = w.schema
ledger(w::NetCDF4Writer) = w.ledger

define_storage!(ncid, varid, ::Contiguous, ::Uncompressed, v, s, ::FixedRows) =
    NC.nc_def_var_chunking(ncid, varid, :contiguous, Csize_t[])
# A variable on the unlimited dimension must be chunked.
define_storage!(ncid, varid, ::Contiguous, ::Uncompressed, v, s, rows::NoRows) =
    define_storage!(ncid, varid, RowChunks(1), Uncompressed(), v, s, rows)
function define_storage!(ncid, varid, storage::RowChunks, codec::Codec, v, s, rows)
    chunks = Csize_t[clamp(nrows(rows), 1, storage.rows); reverse(collect(row_shape(s, v))); text_extent(v.eltype)]
    NC.nc_def_var_chunking(ncid, varid, :chunked, chunks)
    define_codec!(ncid, varid, codec)
end
text_extent(::Type{T}) where {T<:FixedText} = [text_width(T)]
text_extent(::Type) = Int[]

shuffles(::NoShuffle) = false
shuffles(::ByteShuffle) = true
shuffles(x) = unsupported(NetCDF4, x)
define_codec!(ncid, varid, ::Uncompressed) = nothing
define_codec!(ncid, varid, c::Deflate) = NC.nc_def_var_deflate(ncid, varid, shuffles(c.shuffle), 1, c.level)
function define_codec!(ncid, varid, c::Zstd)
    NC.nc_inq_filter_avail(ncid, H5Z_FILTER_ZSTD) ||
        throw(ArgumentError("netCDF-C has no zstd filter (set HDF5_PLUGIN_PATH to the netCDF plugin directory)"))
    shuffles(c.shuffle) && NC.nc_def_var_deflate(ncid, varid, true, 0, 0)
    NC.nc_def_var_zstandard(ncid, varid, c.level)
end
define_codec!(ncid, varid, c::Codec) = unsupported(NetCDF4, c)

# Choices rejected before any file exists (zstd availability needs an open file
# and is checked in `create`).
check_netcdf4(f::NetCDF4) = (check_storage(f.storage, f.codec); check_codec(f.codec); f)
check_storage(::Contiguous, ::Uncompressed) = nothing
check_storage(::Contiguous, ::Codec) = throw(ArgumentError("netCDF-4 compression needs RowChunks storage"))
check_storage(::RowChunks, ::Codec) = nothing
check_codec(::Uncompressed) = nothing
check_codec(c::Union{Deflate,Zstd}) = (shuffles(c.shuffle); nothing)
check_codec(c::Codec) = unsupported(NetCDF4, c)

function create_netcdf4(f::NetCDF4, path::AbstractString, s::ProductSchema, rows)
    ispath(path) && throw(ArgumentError("output already exists: $path"))
    ncid, varids = locked() do
        ncid = NC.nc_create(path, NC.NC_CLOBBER | NC.NC_NETCDF4)
        dims = define_dimensions(ncid, s, rows)
        ids = define_variables(ncid, s, dims, typeof(f))
        for v in s.variables
            define_storage!(ncid, ids[v.name], f.storage, f.codec, v, s, rows)
            # Rows are filled at finalisation (only those never written).
            NC.check(ccall((:nc_def_var_fill, NC.libnetcdf), Cint, (Cint, Cint, Cint, Ptr{Cvoid}),
                           ncid, ids[v.name], 1, C_NULL))
        end
        NC.nc_enddef(ncid)
        for v in s.statics
            shape = Csize_t[size_c(v, s)...]
            GC.@preserve v NC.nc_put_vara(ncid, ids[v.name], zeros(Csize_t, length(shape)), shape, pointer(v.data))
        end
        ncid, Cint[ids[v.name] for v in s.variables]
    end
    return NetCDF4Writer(s, String(path), f, ncid, varids, nrows(rows), RowLedger(nrows(rows)), ReentrantLock(), Ref(true))
end
writer_type(f::F) where {F<:NetCDF4} = NetCDF4Writer{F}
size_c(v::StaticVariable, s) = vcat(reverse(collect(row_shape(s, v))), text_extent(v.eltype))
size_c(v::Variable, s, count) = vcat(count, reverse(collect(row_shape(s, v))), text_extent(v.eltype))

function put_rows(w::NetCDF4Writer, k, row, count, ptr)
    v = w.schema.variables[k]
    counts = Csize_t[size_c(v, w.schema, count)...]
    start = zeros(Csize_t, length(counts))
    start[1] = row - 1
    NC.nc_put_vara(w.ncid, w.varids[k], start, counts, ptr)
end

# The library is not thread safe: one writer at a time, one slab per run.
function write_rows!(w::NetCDF4Writer, b::RowBatch)
    check_batch(w.schema, b)
    claim_rows!(w.ledger, b.rows)
    runs = row_runs(b.rows)
    lock(w.guard) do
        locked() do
            for k in eachindex(w.schema.variables)
                rb = row_bytes(w.schema, w.schema.variables[k])
                column = b.columns[k]
                GC.@preserve column for (position, row, count) in runs
                    put_rows(w, k, row, count, pointer(column, (position - 1) * rb + 1))
                end
            end
        end
    end
    return w
end

function write_attributes!(w::NetCDF4Writer, a)
    lock(w.guard) do
        locked() do
            for (k, x) in sort!(collect(attributes(a)); by=first)
                put_attribute(w.ncid, NC.NC_GLOBAL, k, x, typeof(w.format))
            end
        end
    end
    return w
end

function finalize!(w::NetCDF4Writer)
    runs = row_runs(unwritten_rows(w.ledger))
    longest = maximum(r -> r[3], runs; init=0)
    lock(w.guard) do
        locked() do
            for (k, v) in enumerate(w.schema.variables)
                isempty(runs) && break
                rb = row_bytes(w.schema, v)
                rows_per_block = min(rows_per_buffer(FILL_BLOCK_BYTES, rb), longest)
                block = fill_pattern!(Vector{UInt8}(undef, rb * rows_per_block), v.fill)
                GC.@preserve block for (_, row, count) in runs, (first, n) in blocks(count, rows_per_block)
                    put_rows(w, k, row + first, n, pointer(block))
                end
            end
            NC.nc_close(w.ncid)
            w.open[] = false
        end
    end
    return w.path
end
abort!(w::NetCDF4Writer) = lock(w.guard) do
    locked() do
        w.open[] && NC.nc_close(w.ncid)
        w.open[] = false
    end
    nothing
end

#### Reading back (raw values, fill not masked)

raw_values(x::AbstractArray{Char}) = map(c -> rstrip(String(c), '\0'), eachslice(x; dims=Tuple(2:ndims(x))))
raw_values(x::AbstractArray) = x
function read_netcdf(path, name)
    NC.NCDataset(path) do ds
        v = ds[name].var
        data = v[:]
        data = reshape(data, size(v))
        raw_values(data)
    end
end
read_variable(::NetCDF4, path::AbstractString, name::AbstractString) = read_netcdf(path, name)
read_attributes(::NetCDF4, path::AbstractString) =
    NC.NCDataset(ds -> Dict{String,Any}(RetrievalIO.attributes(k => ds.attrib[k] for k in keys(ds.attrib))), path)
variable_names(::NetCDF4, path::AbstractString) = NC.NCDataset(ds -> String.(collect(keys(ds))), path)

end
