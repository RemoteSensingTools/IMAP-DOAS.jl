"""
    RowBatch(schema, rows)

Values of every row variable for the product rows `rows` (one-based, any
order, no repeats). Column `k` holds the native-order bytes of variable `k`,
row block after row block, prefilled with the variable's fill value. Fill it
with [`set_row!`](@ref) and hand it to [`write_rows!`](@ref).
"""
struct RowBatch
    rows::Vector{Int}
    columns::Vector{Vector{UInt8}}
end
function RowBatch(s::ProductSchema, rows::AbstractVector{<:Integer})
    allunique(rows) || throw(ArgumentError("a batch repeats a row"))
    n = length(rows)
    columns = map(s.variables) do v
        column = Vector{UInt8}(undef, row_bytes(s, v) * n)
        fill_pattern!(column, v.fill)
        column
    end
    flag = columns[row_flag_index(s)]
    fill!(flag, ROW_WRITTEN)
    return RowBatch(collect(Int, rows), columns)
end
Base.length(b::RowBatch) = length(b.rows)

function fill_pattern!(dst::AbstractVector{UInt8}, pattern::Vector{UInt8})
    w = length(pattern)
    allequal(pattern) && return fill!(dst, first(pattern))
    @inbounds for i in eachindex(dst)
        dst[i] = pattern[mod1(i - first(eachindex(dst)) + 1, w)]
    end
    return dst
end

"""
    set_row!(batch, schema, name_or_index, j, value)

Store `value` as the `j`-th row of `batch` for one variable. Arrays shorter
than the variable's dimensions along any axis are padded with fill; longer
ones are an error. Strings are stored in the variable's text width.
"""
set_row!(b::RowBatch, s::ProductSchema, name::AbstractString, j, value) = set_row!(b, s, variable_index(s, name), j, value)
function set_row!(b::RowBatch, s::ProductSchema, k::Integer, j::Integer, value)
    v = s.variables[k]
    store_row!(b.columns[k], row_shape(s, v), j, v.eltype, value, v.name)
    return b
end

function store_row!(column, shape, j, ::Type{T}, value::Number, name) where {T}
    return store_row!(column, shape, j, T, fill(value), name)
end
store_row!(column, shape, j, ::Type{T}, value::AbstractString, name) where {T<:FixedText} =
    store_row!(column, shape, j, T, fill(T(value)), name)
store_row!(column, shape, j, ::Type{T}, value::AbstractArray{<:AbstractString}, name) where {T<:FixedText} =
    store_row!(column, shape, j, T, map(T, value), name)
function store_row!(column, shape, j, ::Type{T}, value::AbstractArray{V}, name) where {T,V}
    V === T || throw(ArgumentError("variable $name holds $T, got $V"))
    data = dense(value)
    GC.@preserve data copy_padded!(column, (j - 1) * prod(shape; init=1) * sizeof(T), shape,
                                   Ptr{UInt8}(pointer(data)), size(data), sizeof(T), name)
    return column
end

# Pointer copies need a dense, column-major array.
dense(x::Array) = x
dense(x::AbstractArray) = collect(x)

"""
    copy_padded!(column, offset, capacity, src, shape, elsize, name)

Copy an array of `shape` (Julia order, `elsize` bytes per element) from `src`
into the row block at byte `offset` of `column`, whose shape is `capacity`.
Elements beyond `shape` keep their fill. The fastest axis moves as one block.
"""
function copy_padded!(column::Vector{UInt8}, offset::Integer, capacity::Tuple, src::Ptr{UInt8},
                      shape::Tuple, elsize::Integer, name)
    length(shape) <= length(capacity) || all(==(1), shape[length(capacity)+1:end]) ||
        throw(DimensionMismatch("$name: value has $(length(shape)) axes, variable $(length(capacity))"))
    full = ntuple(i -> i <= length(shape) ? shape[i] : 1, length(capacity))
    all(full .<= capacity) || throw(DimensionMismatch("$name: value of size $shape exceeds the product dimensions $capacity"))
    isempty(capacity) && (unsafe_copyto!(pointer(column, offset + 1), src, elsize); return column)
    any(iszero, full) && return column
    run = full[1] * elsize
    outer = CartesianIndices(full[2:end])
    dst_strides = cumprod((capacity[1], capacity[2:end]...))
    src_strides = cumprod((full[1], full[2:end]...))
    @inbounds for (n, I) in enumerate(outer)
        d = 0
        for (axis, i) in enumerate(Tuple(I))
            d += (i - 1) * dst_strides[axis]
        end
        unsafe_copyto!(pointer(column, offset + d * elsize + 1), src + (n - 1) * run, run)
    end
    return column
end

"""Native-order bytes of variable `k`, row `j` of the batch."""
row_block(b::RowBatch, s::ProductSchema, k, j) =
    view(b.columns[k], (j - 1) * row_bytes(s, s.variables[k]) + 1:j * row_bytes(s, s.variables[k]))

"""
    row_values(batch, schema, k, j, T)

Row `j` of variable `k` as a writable vector of its element type `T` (Julia
order, fill where nothing was stored): producers that place values element by
element write into it directly instead of building a padded array per row.
"""
function row_values(b::RowBatch, s::ProductSchema, k::Integer, j::Integer, ::Type{T}) where {T}
    s.variables[k].eltype === T || throw(ArgumentError("variable $(s.variables[k].name) holds $(s.variables[k].eltype), not $T"))
    column = b.columns[k]
    n = length(column) ÷ length(b.rows)          # bytes per row, without resolving dimension names
    return reinterpret(T, view(column, (j - 1) * n + 1:j * n))
end

"""Maximal runs of consecutive product rows in a batch, as `(batch_position, first_row, count)`."""
function row_runs(rows::Vector{Int})
    runs = Tuple{Int,Int,Int}[]
    isempty(rows) && return runs
    start = 1
    for i in 2:length(rows)+1
        if i > length(rows) || rows[i] != rows[i-1] + 1
            push!(runs, (start, rows[start], i - start))
            start = i
        end
    end
    return runs
end
