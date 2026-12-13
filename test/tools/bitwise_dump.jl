# Dump CPU forward designs, analytic Jacobians and fits of the test fixtures, for a
# bitwise comparison of two source trees (AGENTS.md, "Refactors keep the numbers").
#
#     julia --project=<tree>/test <tree>/test/tools/bitwise_dump.jl <tree> <out.jls>
#
# Run each tree's own copy of this script and compare the two files with
# bitwise_compare.jl. `<tree>` is the repository root whose test fixtures are
# included; the package itself is the one the `--project` environment loads,
# so point both at the same tree. Trees before the frozen-numbers test
# (commit "Freeze the CPU numbers...") have no test/frozen_numbers.jl: dump
# those with the version of this script in that tree.
#
# The entries are those of the frozen-numbers test (test/frozen_numbers.jl),
# every case of the extended group with both interpolation schemes. That test
# compares their digests with a committed reference; this dump keeps the
# arrays, to show which ones changed and by how much.
using IMAPDOAS, LinearAlgebra, Test, Serialization
root, out = ARGS
include(joinpath(root, "test", "fixtures.jl")); using .TestFixtures
include(drop_testsets, joinpath(root, "test", "frozen_numbers.jl"))
BLAS.set_num_threads(1)
results = named_entries(frozen_entries(frozen_cases(ExtendedTests()), frozen_schemes(ExtendedTests()), frozen_fit_cases(ExtendedTests())))
serialize(out, results)
println(length(results), " entries")
