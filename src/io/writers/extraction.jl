# Fill product rows from fitted soundings, following the declared
# description. Values are placed by the fit's own names (states, column
# products) and by the group's window order; nothing is matched by length.

#### Schema violations

"""
Values that did not fit the declared product, counted per column, with a few
example messages and the affected rows. Any violation fails the run's QA:
the product is finished and kept, then the run throws
[`ProductSchemaViolation`](@ref).
"""
struct Violations
    counts::Dict{String,Int}
    examples::Dict{String,Vector{Tuple{Int,String}}}   # (row, message), the rows smallest first
end
Violations() = Violations(Dict{String,Int}(), Dict{String,Vector{Tuple{Int,String}}}())
function violation!(x::Violations, name, row, message)
    x.counts[name] = get(x.counts, name, 0) + 1
    keep_examples!(get!(x.examples, name, Tuple{Int,String}[]), ((row, message),))
    return x
end
# The examples of the smallest rows: the report does not depend on which task assembled which batch.
keep_examples!(kept, new) = (append!(kept, new); sort!(kept); length(kept) > VIOLATION_EXAMPLES && resize!(kept, VIOLATION_EXAMPLES); kept)
"""Add the violations of `from` (a batch, a spectra row) to `into`, except those of the variables in `skip`."""
function merge_violations!(into::Violations, from::Violations; skip=())
    for (name, n) in from.counts
        name in skip && continue
        into.counts[name] = get(into.counts, name, 0) + n
        keep_examples!(get!(into.examples, name, Tuple{Int,String}[]), from.examples[name])
    end
    return into
end
violation_count(x::Violations) = sum(values(x.counts); init=0)
violation_report(x::Violations) = sprint(io -> TOML.print(io, Dict(k => Dict("count" => n, "examples" => ["row $r: $m" for (r, m) in x.examples[k]])
                                                                 for (k, n) in x.counts); sorted=true))

"""The run produced values its declared product cannot hold; the product (kept) reports them."""
struct ProductSchemaViolation <: Exception
    path::String
    counts::Dict{String,Int}
end
Base.showerror(io::IO, e::ProductSchemaViolation) =
    print(io, "columnar product $(e.path) has $(sum(values(e.counts))) schema violations (see its schema_violations attribute): ",
          join(("$k ($n)" for (k, n) in sort!(collect(e.counts))), ", "))

#### Element encoding

"""The value `x` in element type `T`, or `nothing` if `T` cannot hold it."""
encode(::Plain, ::Type{T}, x::Real) where {T<:AbstractFloat} = (y = T(x); isfinite(x) && !isfinite(y) ? nothing : y)
encode(::Plain, ::Type{T}, x::Integer) where {T<:Integer} = typemin(T) <= x <= typemax(T) ? T(x) : nothing
encode(::Plain, ::Type{T}, x::AbstractFloat) where {T<:Integer} = nothing
encode(e::Enumeration, ::Type{UInt8}, x::Symbol) = get(e.symbols, x, nothing)
encode(e::Enumeration, ::Type{UInt8}, x::AbstractString) = get(e.codes, x, nothing)
encode(e::Enumeration, ::Type{UInt8}, x::PotassiumScreenStatus) = get(e.codes, status_label(x), nothing)
encode(e::CloudClasses, ::Type{UInt8}, r::CloudScreenResult) =
    r.status === CLOUD_CLASSIFIED_STATUS ? get(e.classified, r.category, nothing) : get(e.outcomes, r.status, nothing)
encode(enc, ::Type{T}, x) where {T} = nothing

"""
Store element `i`; `nothing` keeps the fill. False if the value does not fit.
Unchecked index: every `place!` checks the value's shape against the row first.
"""
store_element!(row::AbstractVector, i, enc, ::Nothing) = true
@inline function store_element!(row::AbstractVector{T}, i, enc, x) where {T}
    y = encode(enc, T, x)
    isnothing(y) && return false
    @inbounds row[i] = y
    return true
end
function store_all!(row, positions, enc, x)
    for k in eachindex(positions)
        store_element!(row, positions[k], enc, x[k]) || return false
    end
    return true
end

"""Values along one axis: the fit's own vectors, tuples over the windows, or lazily mapped values."""
const RowValues = Union{AbstractVector,Tuple,LazyMap}
aligned(positions, x) = length(positions) == length(x) && !any(iszero, positions)

#### Placement of one value in a row

"""Place `x` (the getter's value) in `row`; false if it does not fit the declaration."""
place!(row, ::Placement, enc, ::Nothing, v, g) = true
place!(row, ::Scalar, enc, ::Nothing, v, g) = true
place!(row, ::Scalar, enc, x, v, g) = store_element!(row, 1, enc, x)
# A value of another shape than the placement declares does not fit.
place!(row, ::Placement, enc, x, v, g) = false
place!(row, ::OnStates, enc, x::RowValues, v, g) = aligned(v.state, x) && store_all!(row, v.state, enc, x)
function place!(row, ::StateMask, enc, x::RowValues, v, g)
    aligned(v.state, x) || return false
    fill!(row, zero(eltype(row)))
    return store_all!(row, v.state, enc, x)
end
place!(row, ::OnNonlinear, enc, x::RowValues, v, g) = aligned(v.nonlinear, x) && store_all!(row, v.nonlinear, enc, x)
place!(row, ::OnColumns, enc, x::RowValues, v, g) = aligned(v.column_index, x) && store_all!(row, v.column_index, enc, x)
function place!(row, ::OnWindows, enc, x::RowValues, v, g)
    length(x) == length(row) || return false
    for k in eachindex(row)
        store_element!(row, k, enc, x[k]) || return false
    end
    return true
end

function place!(row, ::PackedStates, enc, x::AbstractMatrix, v, g)
    n = length(v.state)
    size(x) == (n, n) && !any(iszero, v.state) || return false
    for a in 1:n, b in 1:a
        p, q = v.state[a], v.state[b]
        store_element!(row, RetrievalIO.packed_index(max(p, q), min(p, q)), enc, x[a, b]) || return false
    end
    return true
end

# Stored as Julia (state_true, state) so that C/NumPy order reads [row, i, j] = M[i, j].
function place!(row, ::StateMatrix, enc, x::AbstractMatrix, v, g)
    n, s = length(v.state), length(g.states)
    size(x) == (n, n) && !any(iszero, v.state) || return false
    for a in 1:n, b in 1:n
        store_element!(row, (v.state[a] - 1) * s + v.state[b], enc, x[a, b]) || return false
    end
    return true
end

function place!(row, ::ColumnKernels, enc, x::RowValues, v, g)
    s = length(g.states)
    aligned(v.column_index, x) && !any(iszero, v.state) || return false
    for c in eachindex(x)
        store_kernel!(row, (v.column_index[c] - 1) * s, v.state, enc, x[c]) || return false
    end
    return true
end
function store_kernel!(row, start, positions, enc, kernel)
    length(kernel) == length(positions) || return false
    for b in eachindex(kernel)
        store_element!(row, start + positions[b], enc, kernel[b]) || return false
    end
    return true
end

# Window k's detectors go to its own block (`window_pixel_start`), up to its capacity.
fits_pixels(v, g) = length(v.pixel_count) == length(g.pixel_capacity) && all(k -> v.pixel_count[k] <= g.pixel_capacity[k], eachindex(v.pixel_count))
function place!(row, ::OnPixels, enc, x::AbstractVector, v, g)
    fits_pixels(v, g) && sum(v.pixel_count) == length(x) || return false
    source, target = 0, 0
    for (count, capacity) in zip(v.pixel_count, g.pixel_capacity)
        for i in 1:count
            store_element!(row, target + i, enc, x[source+i]) || return false
        end
        source += count
        target += capacity
    end
    return true
end
function place!(row, ::OnPixels, enc, x::PerWindow, v, g)
    fits_pixels(v, g) && length(x.parts) == length(v.pixel_count) || return false
    target = 0
    for k in eachindex(v.pixel_count)
        store_window_pixels!(row, target, enc, x.parts[k], v.pixel_count[k]) || return false
        target += g.pixel_capacity[k]
    end
    return true
end
# A function barrier: the parts of different windows may differ in type.
function store_window_pixels!(row, target, enc, part, count)
    length(part) == count || return false
    for i in 1:count
        store_element!(row, target + i, enc, part[i]) || return false
    end
    return true
end

"""Fill variable `slot.k` of row `j` from its column; a value that does not fit leaves fill and is a violation."""
function store_column!(b::RetrievalIO.RowBatch, s, j, slot::Slot{<:Column{T}}, v, g, x::Violations, row) where {T}
    c = slot.column
    r = RetrievalIO.row_values(b, s, slot.k, j, T)
    place!(r, c.placement, c.encoding, c.get(v), v, g) && return true
    fill!(r, column_fill(c))
    violation!(x, c.name, row, "the value does not fit the declared $(nameof(typeof(c.placement))) $T column")
    return false
end

"""Fill row `j` of a batch from every slot of a table part: one static call per column."""
@generated function store_slots!(b::RetrievalIO.RowBatch, s, j, slots::Tuple, v, g, x::Violations, row)
    calls = [:(store_column!(b, s, j, slots[$i], v, g, x, row)) for i in 1:fieldcount(slots)]
    return quote
        $(calls...)
        return nothing
    end
end

#### Views of a sounding

"""Positions of each of `names` among `declared` (0: undeclared), written into `positions`."""
function declared_positions!(positions, names, declared)
    resize!(positions, length(names))
    for (k, name) in enumerate(names)
        positions[k] = something(findfirst(==(name), declared), 0)
    end
    return positions
end

"""Per-group index vectors of a `FitView`, reused by every row a task assembles."""
struct GroupWorkspace
    state::Vector{Int}
    nonlinear::Vector{Int}
    column_ids::Vector{String}
    column_index::Vector{Int}
    pixel_count::Vector{Int}
end
GroupWorkspace() = GroupWorkspace(Int[], Int[], String[], Int[], Int[])

function fit_view!(w::GroupWorkspace, g::GroupDescription, fit, windows, codes, code_offset)
    nonlinear = view(fit.names, length(fit.names)-length(fit.nonlinear_initial)+1:length(fit.names))
    empty!(w.column_ids)
    for id in keys(fit.columns)
        push!(w.column_ids, id)
    end
    resize!(w.pixel_count, length(windows))
    for (k, window) in enumerate(windows)
        w.pixel_count[k] = window.channels
    end
    return FitView(fit, windows, COLUMNAR_FIT_INDEX, declared_positions!(w.state, fit.names, g.states),
                   declared_positions!(w.nonlinear, nonlinear, g.nonlinear), w.column_ids,
                   declared_positions!(w.column_index, w.column_ids, g.columns), w.pixel_count, codes, code_offset)
end
