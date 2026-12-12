# Checked access to TOML tables (`fields`, `required`, `choice`, `interval`) and
# `label_table`, which builds a label lookup from a type's name function.

function fields(table, allowed, path)
    table isa AbstractDict || throw(ArgumentError("$path must be a table"))
    for key in keys(table)
        key in allowed || throw(ArgumentError("unknown field $path.$key"))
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
