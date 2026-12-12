# Compare two dumps of bitwise_dump.jl entry by entry with `isequal`, so NaN equals
# NaN and -0.0 differs from 0.0. Prints the count and the keys that differ; exits 1
# if any differ or the two dumps hold different entries.
#
#     julia test/tools/bitwise_compare.jl <before.jls> <after.jls>
using Serialization
a, b = deserialize(ARGS[1]), deserialize(ARGS[2])
missing_keys = symdiff(collect(keys(a)), collect(keys(b)))
isempty(missing_keys) || (println("entries in only one dump: ", join(sort!(missing_keys), ", ")); exit(1))
bad = sort!([k for k in keys(a) if !isequal(a[k], b[k])])
println(length(a), " entries compared; ", length(bad), " differ")
foreach(println, bad)
exit(isempty(bad) ? 0 : 1)
