# Compare two HDF5 or NetCDF-4 files: every group, every dataset (values, element
# type and shape) and every attribute. A dataset or attribute that HDF5.jl cannot
# read in either file counts as a difference, never as equal. Prints the count
# and each difference; exits 1 if any.
#
#     julia --project=test test/tools/h5compare.jl <a.h5> <b.h5>
using HDF5

"""Value of an object that could not be read; never equal to anything."""
struct Unreadable
    error::String
end
same(x, y) = typeof(x) == typeof(y) && isequal(x, y)
same(::Unreadable, y) = false
same(x, ::Unreadable) = false
same(::Unreadable, ::Unreadable) = false
readable(f) = try f() catch err; Unreadable(sprint(showerror, err)) end
brief(x) = (s = repr(x); s[1:min(end, 120)])

function attribute_values(object)
    a = HDF5.attributes(object)
    return Dict{String,Any}(k => readable(() -> read(a[k])) for k in keys(a))
end

function compare!(diffs, count, x, y, path)
    ax, ay = attribute_values(x), attribute_values(y)
    for k in union(keys(ax), keys(ay))
        count[] += 1
        haskey(ax, k) && haskey(ay, k) && same(ax[k], ay[k]) ||
            push!(diffs, "attribute $path@$k: $(brief(get(ax, k, missing))) vs $(brief(get(ay, k, missing)))")
    end
    x isa HDF5.Dataset && return
    for k in union(keys(x), keys(y))
        p = path * "/" * k
        haskey(x, k) && haskey(y, k) || (push!(diffs, "only in one file: $p"); continue)
        cx, cy = x[k], y[k]
        if cx isa HDF5.Dataset
            count[] += 1
            vx, vy = readable(() -> read(cx)), readable(() -> read(cy))
            same(vx, vy) || push!(diffs, any(v -> v isa Unreadable, (vx, vy)) ?
                "dataset $p unreadable: $(brief(vx)) vs $(brief(vy))" : "dataset $p differs")
        end
        compare!(diffs, count, cx, cy, p)
    end
end

diffs, count = String[], Ref(0)
h5open(ARGS[1]) do a
    h5open(ARGS[2]) do b
        compare!(diffs, count, a, b, "")
    end
end
println(count[], " datasets and attributes compared; ", length(diffs), " differ")
foreach(println, diffs)
exit(isempty(diffs) ? 0 : 1)
