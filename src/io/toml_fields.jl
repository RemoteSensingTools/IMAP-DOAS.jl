# Checked access to TOML tables (`fields`, `required`, `choice`, `real_number`, `interval`),
# errors that name their file (`reading_file`, `reading_toml`) and the closest valid names, and
# `label_table`, which builds a label lookup from a type's name function.

"""
    reading_file(f, path)

`f()`, which reads or prepares the contents of the file `path`: an error in
them names the file. The reader of a file wraps its own contents only, not
another file they name, so that a message names one file.
"""
function reading_file(f, path)
    try
        return f()
    catch err
        rethrow(in_file(err,path))
    end
end
in_file(err, path) = err
in_file(err::ArgumentError, path) = ArgumentError("$path: $(err.msg)")
in_file(err::DimensionMismatch, path) = DimensionMismatch("$path: $(err.msg)")

"""
    reading_toml(f, path)

`reading_file` for an `f` that turns the tables of a TOML file into types. An
error that no check of the values raised, such as a missing method of a new
component, is no input error: it keeps its type, message and stack trace in an
`ErrorInFile`.
"""
function reading_toml(f, path)
    try
        return f()
    catch err
        rethrow(in_toml(err,path))
    end
end
in_toml(err::Union{ArgumentError,DimensionMismatch}, path) = in_file(err,path)
# These name their own file, or are no error of the contents.
in_toml(err::Union{SystemError,Base.IOError,TOML.ParserError,InterruptException}, path) = err
in_toml(err, path) = ErrorInFile(path,err)

"""The exception `error`, raised while the file `path` was read."""
struct ErrorInFile <: Exception
    path::String
    error::Exception
end
function Base.showerror(io::IO, e::ErrorInFile)
    print(io,"while reading ",e.path,": ")
    showerror(io,e.error)
end

"""Edits (insert, drop or replace one character) that turn `a` into `b`."""
function edit_distance(a, b)
    row = collect(0:length(b))
    for (i,x) in enumerate(a)
        previous, row = row, [i; zeros(Int,length(b))]
        for (j,y) in enumerate(b)
            row[j+1] = min(previous[j+1]+1, row[j]+1, previous[j]+(x != y))
        end
    end
    return last(row)
end

"""The end of an error message about the unknown `name`: the names of `valid` closest to it."""
function closest_names(name, valid)
    distance(candidate) = (edit_distance(lowercase(string(name)),lowercase(candidate)),candidate)
    closest = first(sort!(unique(String.(valid));by=distance),SUGGESTED_NAMES)
    return isempty(closest) ? "" : "; the closest valid names are $(join(closest,", "))"
end

function fields(table, allowed, path)
    table isa AbstractDict || throw(ArgumentError("$path must be a table"))
    for key in keys(table)
        key in allowed || throw(ArgumentError("unknown field $path.$key$(closest_names(key,allowed))"))
    end
    return table
end

function required(table, key, path)
    get(table, key) do
        throw(ArgumentError("missing $path.$key"))
    end
end

"""
    label_table(name, values)

Recipe lookup table `label => value` built from the function that names each
value in recipes and products, so every label is written in one place: the
`name` method of its type. `choice` lists the labels sorted in its error message.
"""
label_table(name, values) = Dict(name(value) => value for value in values)

function choice(options, key, path)
    get(options, key) do
        throw(ArgumentError("invalid $path = $(repr(key)); expected one of $(join(sort!(collect(keys(options))), ", "))"))
    end
end

"""The number `value` of the field `path` in Float64; a string or Boolean is an error that names the field."""
function real_number(value, path)
    value isa Real && !(value isa Bool) || throw(ArgumentError("$path must be a real number, got $(repr(value))"))
    return Float64(value)
end

"""The numbers of the list `values` of the field `path` in Float64."""
function real_numbers(values, path)
    values isa AbstractVector || throw(ArgumentError("$path must be a list of numbers, got $(repr(values))"))
    return Float64[real_number(value,path) for value in values]
end

"""The whole number `value` of the field `path`."""
function whole_number(value, path)
    value isa Integer && !(value isa Bool) && typemin(Int) <= value <= typemax(Int) ||
        throw(ArgumentError("$path must be a whole number, got $(repr(value))"))
    return Int(value)
end

"""The text of an optional field without surrounding blanks, or `nothing` where `table` lacks the key."""
function optional_text(table, key, path)
    haskey(table,key) || return nothing
    value = table[key]
    value isa AbstractString && !isempty(strip(value)) ||
        throw(ArgumentError("$path.$key must be a nonempty string"))
    return String(strip(value))
end
function required_text(table, key, path)
    required(table,key,path)
    return optional_text(table,key,path)::String
end

"""The table under `key`, empty where `table` lacks it."""
function subtable(table, key, path)
    entries = get(table,key,Dict{String,Any}())
    entries isa AbstractDict || throw(ArgumentError("$path.$key must be a table"))
    return entries
end

"""The tables `[key.<name>]` of a TOML file by name; none where `table` lacks the key."""
function named_tables(table, key)
    entries = subtable(table,key,"recipe")
    all(entry -> entry isa AbstractDict,values(entries)) || throw(ArgumentError("$key must hold tables, each [$key.<name>]"))
    return entries
end

function interval(values, path)
    values isa Union{Tuple,AbstractVector} && length(values) == 2 &&
        all(x -> x isa Real, values) ||
        throw(ArgumentError("$path must contain increasing lower and upper bounds"))
    lower, upper = Float64(values[1]), Float64(values[2])
    lower < upper || throw(ArgumentError("$path must contain increasing lower and upper bounds"))
    return lower, upper
end

function distinct_names(values, path)
    values isa Union{Tuple,AbstractVector} && all(x -> x isa Union{Symbol,AbstractString}, values) ||
        throw(ArgumentError("$path must contain distinct names"))
    names = String[String(value) for value in values]
    allunique(names) || throw(ArgumentError("$path must contain distinct names"))
    return names
end

"""The OCO footprint (1 through 8) that the key of a per-footprint table names."""
function footprint_key(key, path)
    footprint = tryparse(Int,key)
    !isnothing(footprint) && 1 <= footprint <= OCO_FOOTPRINTS && key == string(footprint) ||
        throw(ArgumentError("$path requires OCO footprint IDs 1 through $OCO_FOOTPRINTS"))
    return footprint
end
