# A small deterministic JSON writer for Zarr metadata: object keys are sorted
# so that metadata files are byte-identical for identical products.

write_json(io::IO, x::AbstractDict) = begin
    print(io, '{')
    for (i, k) in enumerate(sort!(collect(keys(x)); by=string))
        i > 1 && print(io, ", ")
        write_json(io, string(k))
        print(io, ": ")
        write_json(io, x[k])
    end
    print(io, '}')
end
function write_json(io::IO, x::Union{AbstractVector,Tuple})
    print(io, '[')
    for (i, v) in enumerate(x)
        i > 1 && print(io, ", ")
        write_json(io, v)
    end
    print(io, ']')
end
write_json(io::IO, x::AbstractString) = print(io, '"', escape_json(x), '"')
write_json(io::IO, x::Bool) = print(io, x ? "true" : "false")
write_json(io::IO, x::Integer) = print(io, x)
write_json(io::IO, ::Nothing) = print(io, "null")
# Zarr v2 encodes non-finite fill values as the strings "NaN", "Infinity", "-Infinity".
function write_json(io::IO, x::AbstractFloat)
    isnan(x) && return print(io, "\"NaN\"")
    isinf(x) && return print(io, x > 0 ? "\"Infinity\"" : "\"-Infinity\"")
    print(io, string(Float64(x)))
end
function escape_json(s::AbstractString)
    out = IOBuffer()
    for c in s
        if c == '"' || c == '\\'
            print(out, '\\', c)
        elseif c == '\n'
            print(out, "\\n")
        elseif c == '\r'
            print(out, "\\r")
        elseif c == '\t'
            print(out, "\\t")
        elseif c < ' '
            print(out, "\\u", string(UInt16(c); base=16, pad=4))
        else
            print(out, c)
        end
    end
    return String(take!(out))
end
json_string(x) = sprint(write_json, x)
