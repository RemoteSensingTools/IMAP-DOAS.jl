# Test groups. The default suite runs Float64 and one Float32 representative of
# each large retrieval family; the opt-in extended group adds the remaining
# precision repeats:
#
#     Pkg.test("IMAPDOAS"; test_args=["extended"])
#
# The CUDA suites cover Float32 on the device either way.

abstract type TestGroup end
"""The default suite."""
struct DefaultTests <: TestGroup end
"""The default suite plus the Float32 repeats of the large retrieval families."""
struct ExtendedTests <: TestGroup end

const TEST_GROUPS = Dict("default"=>DefaultTests(), "extended"=>ExtendedTests())
# Other arguments (the CUDA suite's `--profile`) are left to their scripts.
const TEST_GROUP_ARGUMENTS = filter(in(keys(TEST_GROUPS)),ARGS)
length(TEST_GROUP_ARGUMENTS) <= 1 ||
    throw(ArgumentError("choose one test group, not $(TEST_GROUP_ARGUMENTS)"))
const TEST_GROUP = TEST_GROUPS[isempty(TEST_GROUP_ARGUMENTS) ? "default" : only(TEST_GROUP_ARGUMENTS)]

"""Run `f` only in the extended group."""
extended_tests(f,::DefaultTests) = nothing
extended_tests(f,::ExtendedTests) = f()
extended_tests(f) = extended_tests(f,TEST_GROUP)

"""Precisions of the typed column, layer and EOF comparisons."""
comparison_precisions(::DefaultTests) = (Float64,)
comparison_precisions(::ExtendedTests) = (Float32,Float64)
comparison_precisions() = comparison_precisions(TEST_GROUP)
