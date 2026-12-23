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

`reading_file` for an `f` that turns the tables of a TOML file into types: a
value of a type no reader accepts, such as a list where a number belongs, is
an error in the file too.
"""
reading_toml(f, path) = reading_file(path) do
    try
        return f()
    catch err
        rethrow(wrong_type(err))
    end
end
wrong_type(err) = err
wrong_type(err::Union{MethodError,TypeError,InexactError}) =
    ArgumentError("a value has the wrong type; $(first(eachline(IOBuffer(sprint(showerror,err)))))")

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
