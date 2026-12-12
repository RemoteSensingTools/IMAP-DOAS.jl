# Nonlinear Jacobian methods of a recipe: `AnalyticJacobian` and
# `FiniteDifferenceJacobian`.

"""
    NonlinearJacobian

How the solver linearizes the model in the nonlinear states, selected by
`solver.jacobian` or the `nonlinear_jacobian` keyword of `RetrievalModel`.
"""
abstract type NonlinearJacobian end

"""
    AnalyticJacobian()

Differentiate the forward model analytically when every state kind and the
radiative transfer model have an analytic derivative; otherwise the whole
recipe uses finite differences (see `nonlinear_jacobian`). The default.
"""
struct AnalyticJacobian <: NonlinearJacobian end

"""
    FiniteDifferenceJacobian()

Difference the design with the states' `step` values.
"""
struct FiniteDifferenceJacobian <: NonlinearJacobian end

"""Name of a Jacobian method in recipes and products."""
jacobian_name(::AnalyticJacobian) = "analytic"
jacobian_name(::FiniteDifferenceJacobian) = "finite_difference"

"""Nonlinear Jacobian methods accepted by `solver.jacobian`; `"analytic"` is the default."""
const NONLINEAR_JACOBIANS = Dict(jacobian_name(m) => m for m in (AnalyticJacobian(),FiniteDifferenceJacobian()))
