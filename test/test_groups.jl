# Test groups. The default suite runs every principle in Float64 and, in the
# production precision Float32, one CPU retrieval of each large family: the
# rich window (analytic fit and Jacobian, with calibration and solar stretch),
# the K screen and the quick K screen, stacked soundings, both SIF fit spaces,
# a profile prior, the effective reflector, native OCO runs with sequence priors
# and their columnar products. The opt-in extended group adds the remaining
# Float32 repeats and recipe variants:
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
