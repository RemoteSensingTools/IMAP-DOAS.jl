"""
    FixedText{N}

One fixed-width text element of `N ≥ 1` bytes, zero padded. netCDF stores it
as `char` with an extra `textN` dimension, Zarr as the `|SN` dtype. Text
longer than `N` bytes or containing a NUL byte is an error: readers stop at
the first NUL, so such a value could not be read back.
"""
struct FixedText{N}
    bytes::NTuple{N,UInt8}
end
function FixedText{N}(s::AbstractString) where {N}
    code = codeunits(s)
    length(code) <= N || throw(ArgumentError("text $(repr(s)) is longer than $N bytes"))
    check_text(s)
    return FixedText{N}(ntuple(i -> i <= length(code) ? code[i] : 0x00, N))
end
Base.String(t::FixedText) = String(collect(Iterators.takewhile(!iszero, t.bytes)))
Base.zero(::Type{FixedText{N}}) where {N} = FixedText{N}(ntuple(_ -> 0x00, N))
text_width(::Type{FixedText{N}}) where {N} = N

"""Text stored in a product (values and attributes) may not contain NUL bytes."""
check_text(s::AbstractString) = ('\0' in s && throw(ArgumentError("text $(repr(s)) contains a NUL byte")); s)

"""Element types a product variable may have."""
const NumericElement = Union{Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64,Float32,Float64}

# A text element needs at least one byte: its width becomes a netCDF dimension,
# and a zero-length dimension would be the unlimited one.
check_element(::Type{T}) where {T<:NumericElement} = T
check_element(::Type{FixedText{N}}) where {N} =
    (N >= MIN_TEXT_WIDTH || throw(ArgumentError("FixedText{$N}: text needs at least $MIN_TEXT_WIDTH byte")); FixedText{N})

"""Attribute values every backend can store (CF `flag_values` and `flag_masks` take the variable's own type)."""
const AttributeValue = Union{String,Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64,Float32,Float64,
                             Vector{String},Vector{Int8},Vector{UInt8},Vector{Int16},Vector{UInt16},Vector{Int32},Vector{UInt32},
                             Vector{Int64},Vector{UInt64},Vector{Float32},Vector{Float64}}
const Attributes = Dict{String,AttributeValue}

attribute_value(x::AttributeValue) = x
attribute_value(x::String) = check_text(x)
attribute_value(x::Vector{String}) = (foreach(check_text, x); x)
attribute_value(x::AbstractString) = attribute_value(String(x))
attribute_value(x::Bool) = UInt8(x)
attribute_value(x::Symbol) = attribute_value(String(x))
attribute_value(x::Integer) = Int64(x)
attribute_value(x::AbstractVector{<:AbstractString}) = attribute_value(String.(x))
attribute_value(x::AbstractVector{<:Integer}) = Int64.(x)
attribute_value(x::AbstractVector{<:Real}) = Float64.(x)
# Lists parsed from JSON (Zarr metadata) have no element type.
attribute_value(x::AbstractVector) = isempty(x) ? Int64[] : typed_list(identity.(x))
typed_list(x::AbstractVector{<:Union{AbstractString,Real}}) = attribute_value(x)
typed_list(x::AbstractVector) = throw(ArgumentError("attribute list mixes text and numbers: $x"))
attributes(pairs) = Attributes(String(k) => attribute_value(v) for (k, v) in pairs)

default_fill(::Type{T}) where {T<:AbstractFloat} = T(NaN)
default_fill(::Type{Int8}) = FILL_INT8
default_fill(::Type{UInt8}) = FILL_UINT8
default_fill(::Type{Int16}) = FILL_INT16
default_fill(::Type{UInt16}) = FILL_UINT16
default_fill(::Type{Int32}) = FILL_INT32
default_fill(::Type{UInt32}) = FILL_UINT32
default_fill(::Type{Int64}) = FILL_INT64
default_fill(::Type{UInt64}) = FILL_UINT64
default_fill(::Type{T}) where {T<:FixedText} = zero(T)

element_bytes(x::T) where {T} = collect(reinterpret(UInt8, [x]))

#### Fill marking

"""
    MarkedFill()

The fill value marks missing data: netCDF writes it as the `_FillValue`
attribute and Zarr as `fill_value`, so CF readers mask it. The default.
"""
struct MarkedFill end
"""
    UnmarkedFill()

The fill bytes pad rows and unwritten rows, but no `_FillValue` is declared
(Zarr `fill_value` is `null`): for quantities whose every value is valid,
such as identifiers or the `$ROW_WRITTEN_VARIABLE` flag, which readers must not
mask. Zarr chunks of such variables are written whole at creation, so that
no chunk is ever absent.
"""
struct UnmarkedFill end
"""How a variable's fill is declared: [`MarkedFill`](@ref) or [`UnmarkedFill`](@ref)."""
const FillMarking = Union{MarkedFill,UnmarkedFill}

# Text always pads with zero bytes (the empty string); netCDF has no text
# `_FillValue` here, so only the Zarr metadata could differ. Text is marked.
element_marking(::Type{<:FixedText}, ::FillMarking) = MarkedFill()
element_marking(::Type, m::FillMarking) = m

"""The `_FillValue` attribute a netCDF backend writes for a variable (none or one)."""
fill_attributes(v) = fill_attributes(v.marking, v.eltype, v.fill)
fill_attributes(::MarkedFill, ::Type{T}, bytes) where {T<:FixedText} = Pair{String,AttributeValue}[]
fill_attributes(::MarkedFill, ::Type{T}, bytes) where {T} = Pair{String,AttributeValue}[FILL_VALUE_ATTRIBUTE => only(reinterpret(T, bytes))]
fill_attributes(::UnmarkedFill, ::Type, bytes) = Pair{String,AttributeValue}[]

"""Marking of a variable read back from a file: marked when the file declares a fill value."""
marking_from(::Nothing) = UnmarkedFill()
marking_from(value) = MarkedFill()

#### Dimensions and variables

"""A named, fixed-length dimension other than the row dimension."""
struct Dimension
    name::String
    length::Int
    function Dimension(name::AbstractString, length::Integer)
        length > 0 || throw(ArgumentError("dimension $name needs a positive length"))
        return new(String(name), Int(length))
    end
end

"""
    Variable(name, T, dims=String[]; attributes, fill, marking=MarkedFill())

A quantity with one value block per row. `dims` lists the non-row dimensions
in Julia (fastest-first) order; the row dimension is appended as the slowest
axis by every backend (so C/NumPy order is `(row, reverse(dims)...)`). Rows
shorter than the dimensions are padded with `fill`. `marking` says whether
`fill` is declared as missing data ([`MarkedFill`](@ref)) or only pads
([`UnmarkedFill`](@ref)).
"""
struct Variable
    name::String
    eltype::DataType
    dims::Vector{String}
    attributes::Attributes
    fill::Vector{UInt8}
    marking::FillMarking
end
function Variable(name::AbstractString, ::Type{T}, dims=String[]; attributes=Attributes(),
                  fill::T=default_fill(T), marking::FillMarking=MarkedFill()) where {T<:Union{NumericElement,FixedText}}
    check_element(T)
    return Variable(String(name), T, String.(collect(dims)), RetrievalIO.attributes(attributes), element_bytes(fill),
                    element_marking(T, marking))
end

"""A variable without the row dimension, written once when the product is created."""
struct StaticVariable
    name::String
    eltype::DataType
    dims::Vector{String}
    attributes::Attributes
    data::Vector{UInt8}
end
function StaticVariable(name::AbstractString, data::AbstractArray{T}, dims; attributes=Attributes()) where {T<:Union{NumericElement,FixedText}}
    check_element(T)
    length(dims) == ndims(data) || throw(ArgumentError("static $name: $(ndims(data)) axes but $(length(dims)) dimension names"))
    return StaticVariable(String(name), T, String.(collect(dims)), RetrievalIO.attributes(attributes),
                          collect(reinterpret(UInt8, vec(collect(data)))))
end

"""
    ProductSchema(row_dimension, dimensions, variables; statics, attributes)

The declarative description of a product: named dimensions, row variables,
static variables and global attributes. A per-row `$ROW_WRITTEN_VARIABLE` flag
(`UInt8`, [`UnmarkedFill`](@ref)) is appended to the variables by every
backend. All names are checked by [`check_name`](@ref).
"""
struct ProductSchema
    row_dimension::String
    dimensions::Vector{Dimension}
    variables::Vector{Variable}
    statics::Vector{StaticVariable}
    attributes::Attributes
    index::Dict{String,Int}
end
function ProductSchema(row_dimension::AbstractString, dimensions, variables;
                       statics=StaticVariable[], attributes=Attributes())
    vars = Variable[v for v in variables if v.name != ROW_WRITTEN_VARIABLE]
    push!(vars, row_flag_variable())
    dims = Dimension[d for d in dimensions]
    s = ProductSchema(String(row_dimension), dims, vars, StaticVariable[x for x in statics],
                      RetrievalIO.attributes(attributes), Dict(v.name => i for (i, v) in enumerate(vars)))
    validate(s)
    return s
end
row_flag_variable() = Variable(ROW_WRITTEN_VARIABLE, UInt8; fill=ROW_NOT_WRITTEN, marking=UnmarkedFill(),
    attributes=Dict("long_name" => "row delivered by the producer",
                    "flag_values" => UInt8[ROW_NOT_WRITTEN, ROW_WRITTEN],
                    "flag_meanings" => "not_written written"))

#### Names

"""
    check_name(name, what) -> name

Names of dimensions, variables and attributes follow the netCDF classic name
grammar, which also keeps them safe as Zarr directory names: not empty; the
first character a letter, digit, underscore or non-ASCII UTF-8 character
(so no leading `.`); no control characters, DEL or `/`; no trailing
whitespace; valid UTF-8 in Unicode normal form C (a name in another form is
rejected, not normalised, so that the name a producer gives is the name in
the file).
"""
function check_name(name::AbstractString, what)
    bad(reason) = throw(ArgumentError("$what name $(repr(name)): $reason"))
    isempty(name) && bad("empty")
    isvalid(name) || bad("not valid UTF-8")
    Base.Unicode.normalize(name, :NFC) == name || bad("not in Unicode normal form C")
    first_name_character(first(name)) || bad("must start with a letter, digit, underscore or non-ASCII character")
    all(name_character, name) || bad("contains a control character, DEL or '/'")
    isspace(last(name)) && bad("ends with whitespace")
    return name
end
first_name_character(c::Char) = isascii(c) ? (isletter(c) || isdigit(c) || c == '_') : true
name_character(c::Char) = !(c in NAME_FORBIDDEN_CHARACTERS) && !(isascii(c) && iscntrl(c))

function validate(s::ProductSchema)
    check_name(s.row_dimension, "row dimension")
    foreach(d -> check_name(d.name, "dimension"), s.dimensions)
    names = vcat([v.name for v in s.variables], [v.name for v in s.statics])
    foreach(n -> check_name(n, "variable"), names)
    allunique(names) || throw(ArgumentError("variable names repeat: $(unique(names[findall(n -> count(==(n), names) > 1, names)]))"))
    dimnames = [d.name for d in s.dimensions]
    allunique(dimnames) || throw(ArgumentError("dimension names repeat"))
    s.row_dimension in dimnames && throw(ArgumentError("the row dimension $(s.row_dimension) is implicit"))
    for d in vcat(dimnames, s.row_dimension)
        occursin(TEXT_DIMENSION_PATTERN, d) && throw(ArgumentError("dimension name $d is reserved for text widths"))
    end
    for k in keys(s.attributes)
        check_name(k, "global attribute")
    end
    for v in Iterators.flatten((s.variables, s.statics))
        for k in keys(v.attributes)
            check_name(k, "attribute of $(v.name)")
            k in RESERVED_ATTRIBUTES && throw(ArgumentError("variable $(v.name): attribute $k is written by the backends"))
        end
        allunique(v.dims) || throw(ArgumentError("variable $(v.name) repeats a dimension: $(v.dims)"))
        for d in v.dims
            d in dimnames || throw(ArgumentError("variable $(v.name) uses undeclared dimension $d"))
        end
    end
    for v in s.statics
        length(v.data) == prod(dimension_length.(Ref(s), v.dims); init=1) * sizeof(v.eltype) ||
            throw(DimensionMismatch("static $(v.name) data do not match its dimensions"))
    end
    return s
end

dimension_length(s::ProductSchema, name::AbstractString) = s.dimensions[findfirst(d -> d.name == name, s.dimensions)].length
"""Shape of one row of `v` (Julia order)."""
row_shape(s::ProductSchema, v::Union{Variable,StaticVariable}) = Tuple(dimension_length(s, d) for d in v.dims)
row_length(s::ProductSchema, v::Variable) = prod(row_shape(s, v); init=1)
row_bytes(s::ProductSchema, v::Variable) = row_length(s, v) * sizeof(v.eltype)
variable_index(s::ProductSchema, name::AbstractString) =
    get(() -> throw(KeyError("no row variable $name in the schema")), s.index, name)
row_flag_index(s::ProductSchema) = s.index[ROW_WRITTEN_VARIABLE]

"""Text widths used by the schema; each becomes a `textN` dimension in netCDF."""
text_widths(s::ProductSchema) = sort!(unique([text_width(v.eltype) for v in Iterators.flatten((s.variables, s.statics)) if v.eltype <: FixedText]))
text_dimension(::Type{FixedText{N}}) where {N} = string(TEXT_DIMENSION_PREFIX, N)

#### Fingerprint

"""
    schema_fingerprint(schema) -> String

Lowercase hex SHA-256 of a canonical serialization of everything a product's
layout depends on: [`RETRIEVALIO_SCHEMA_SERIALIZATION_VERSION`](@ref), the
row dimension name, the dimensions, every row variable (name, element type,
dimensions, attributes, fill bytes, fill marking) and every static variable
(the same, with its data instead of a fill). Global attributes and the row
count are excluded, so two products of one schema share the fingerprint
whatever their provenance and size.

Serialization: each item is length-prefixed (`Int64` little-endian byte
count, then bytes); strings as UTF-8; element types by name
(`Float64`, `FixedText{8}`); attributes sorted by name, each as name, value
type name and value bytes (text as UTF-8, string lists joined by NUL,
numbers little-endian); fill marking by type name.
"""
function schema_fingerprint(s::ProductSchema)
    io = IOBuffer()
    put_item(io, string(RETRIEVALIO_SCHEMA_SERIALIZATION_VERSION))
    put_item(io, s.row_dimension)
    put_item(io, string(length(s.dimensions)))
    for d in s.dimensions
        put_item(io, d.name)
        put_item(io, string(d.length))
    end
    put_item(io, string(length(s.variables)))
    for v in s.variables
        put_variable(io, v)
        put_item(io, v.fill)
        put_item(io, string(nameof(typeof(v.marking))))
    end
    put_item(io, string(length(s.statics)))
    for v in s.statics
        put_variable(io, v)
        put_item(io, v.data)
    end
    return bytes2hex(sha256(take!(io)))
end
put_item(io, x::AbstractString) = put_item(io, Vector{UInt8}(codeunits(x)))
put_item(io, x::Vector{UInt8}) = (write(io, htol(Int64(length(x)))); write(io, x); io)
function put_variable(io, v::Union{Variable,StaticVariable})
    put_item(io, v.name)
    put_item(io, string(v.eltype))
    put_item(io, string(length(v.dims)))
    foreach(d -> put_item(io, d), v.dims)
    put_item(io, string(length(v.attributes)))
    for (k, x) in sort!(collect(v.attributes); by=first)
        put_item(io, k)
        put_item(io, string(typeof(x)))
        put_item(io, attribute_bytes(x))
    end
end
attribute_bytes(x::String) = Vector{UInt8}(codeunits(x))
attribute_bytes(x::Vector{String}) = Vector{UInt8}(codeunits(join(x, '\0')))
attribute_bytes(x::Real) = attribute_bytes([x])
attribute_bytes(x::Vector{T}) where {T<:Real} = collect(reinterpret(UInt8, htol.(x)))
