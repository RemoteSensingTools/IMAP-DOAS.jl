# Record test/references/frozen_numbers.toml, the reference of tier 1 of the
# regression benchmark (test/frozen_numbers.jl, docs/src/regression.md), from
# this tree. Run it from the repository root, after a change that is meant to
# move the numbers, and commit the file with a message that says why:
#
#     julia --project=. test/tools/record_frozen_numbers.jl
#
# It runs test/frozen_numbers.jl through Pkg.test, as the suite does, with
# every case of the extended group, once with workers at -O1 (as CI runs the
# default group) and once at -O2 (as CI runs the extended group). Each run
# writes what it computed; the test itself may fail, since the old reference
# no longer matches. The new file holds the digests of these two platforms of
# this machine, and the fingerprints and Float64 fits of the -O1 run. Digests
# recorded on other machines are dropped: record there again (the fingerprint
# and σ checks hold anywhere). The tree must be committed apart from the
# reference itself, so that `recorded_from` names the code it was recorded from.
using Pkg, TOML

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const REFERENCE = joinpath(ROOT, "test", "references", "frozen_numbers.toml")
"""Optimization levels of the test workers: the default group's and the extended group's."""
const LEVELS = (1, 2)

"""A failed test run is expected after a change (`Pkg.test` throws a `PkgError`); anything else is an error."""
failed_against_old(err::Pkg.Types.PkgError, level) =
    @info "The frozen-numbers test failed against the old reference at -O$level, as expected after a change."
failed_against_old(err, level) = throw(err)

changes = filter(!endswith("test/references/frozen_numbers.toml"), readlines(`git -C $ROOT status --porcelain --untracked-files=all`))
isempty(changes) || error("commit or stash these changes before recording the reference:\n" * join(changes, "\n"))
revision = readchomp(`git -C $ROOT describe --always --abbrev=10`)
records = mktempdir() do dir
    map(LEVELS) do level
        path = joinpath(dir, "O$level.toml")
        withenv("IMAPDOAS_FROZEN_RECORD" => path) do
            try
                Pkg.test("IMAPDOAS"; test_args=["frozen_numbers.jl", "extended", "--optimize=$level"])
            catch err
                failed_against_old(err, level)
            end
        end
        isfile(path) || error("the test at -O$level wrote no record to $path")
        TOML.parsefile(path)
    end
end
reference = Dict("format" => only(unique(r["format"] for r in records)), "recorded_from" => revision,
                 "bitwise" => merge((r["bitwise"] for r in records)...),
                 "fingerprints" => first(records)["fingerprints"], "float64_fits" => first(records)["float64_fits"])
open(REFERENCE, "w") do io
    println(io, "# Reference of test/frozen_numbers.jl (tier 1 of the regression benchmark, docs/src/regression.md).")
    println(io, "# Written by `julia --project=. test/tools/record_frozen_numbers.jl`; do not edit by hand.")
    println(io, "# `bitwise` holds the SHA-256 of every entry's bits per platform, `fingerprints` a weighted sum")
    println(io, "# and scale of every design and Jacobian array, `float64_fits` the Float64 fits.")
    TOML.print(io, reference; sorted=true)
end
println("wrote ", REFERENCE, " from ", revision, " for: ", join(sort!(collect(keys(reference["bitwise"]))), "; "))
