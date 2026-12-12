# Whether a group can use the analytic Jacobian, and the Jacobian callback passed to the
# solver (`group_nonlinear_jacobian`).

"""Whether the non-scattering forward model differentiates states of `kind` analytically."""
analytic_derivative(kind::StateKind) = radiance_term(kind,PROBE_SLOT) !== nothing

"""Whether a radiative transfer model supplies an analytic window Jacobian."""
analytic_transport(::AbstractRadiativeTransfer) = false
analytic_transport(::NonScattering) = true

"""
    analytic_jacobian_gaps(recipe) -> Vector{String}

Components of `recipe` without an analytic derivative. Empty when the analytic
Jacobian applies to every fit of the recipe.
"""
function analytic_jacobian_gaps(recipe)
    gaps = String[]
    transport = recipe.radiative_transfer
    analytic_transport(transport) || push!(gaps,"radiative_transfer $(transport_name(transport))")
    for s in recipe.states
        analytic_derivative(s.kind) || push!(gaps,"state $(s.id) ($(nameof(typeof(s.kind))))")
    end
    return gaps
end

"""
    nonlinear_jacobian(recipe) -> NonlinearJacobian

The Jacobian method used for every fit of `recipe`: `AnalyticJacobian()` when
it was requested and every component has an analytic derivative, otherwise
`FiniteDifferenceJacobian()`. A recipe never mixes the two.
"""
nonlinear_jacobian(recipe) = resolve_jacobian(recipe.nonlinear_jacobian,recipe)
resolve_jacobian(method::FiniteDifferenceJacobian,recipe) = method
resolve_jacobian(method::AnalyticJacobian,recipe) =
    isempty(analytic_jacobian_gaps(recipe)) ? method : FiniteDifferenceJacobian()

"""Why a recipe that requested the analytic Jacobian uses finite differences, or `nothing`."""
finite_difference_reason(recipe) = finite_difference_reason(recipe.nonlinear_jacobian,recipe)
finite_difference_reason(::NonlinearJacobian,recipe) = nothing
function finite_difference_reason(::AnalyticJacobian,recipe)
    gaps = analytic_jacobian_gaps(recipe)
    return isempty(gaps) ? nothing : "no analytic derivative for " * join(gaps,", ")
end

"""Whether one prepared window group can use the analytic Jacobian."""
analytic_group(group) = all(w -> analytic_transport(w.transport) && all(s -> analytic_derivative(s.kind),w.states),group)

"""
Whether a group fits with the analytic Jacobian, given the recipe's resolved
`nonlinear_jacobian`. A recipe resolved to `AnalyticJacobian()` never falls
back for one group: such a mismatch between the recipe and its prepared
windows is an error.
"""
use_analytic(::FiniteDifferenceJacobian,group) = false
function use_analytic(::AnalyticJacobian,group)
    analytic_group(group) || throw(ArgumentError("prepared windows $(join((w.window.id for w in group),"+")) have no analytic " *
                                                 "Jacobian although their recipe resolved to one"))
    return true
end

"""Marker for a solve that differences the group design with the state steps."""
struct DifferencedJacobian end

"""
    group_nonlinear_jacobian(method, designs, group, ids, backend; affine_offset)

The nonlinear Jacobian of a group's solve for the recipe's resolved `method`:
`DifferencedJacobian()`, or the analytic `group_jacobian`.
"""
group_nonlinear_jacobian(::FiniteDifferenceJacobian,designs,group,ids,backend;affine_offset) = DifferencedJacobian()
function group_nonlinear_jacobian(method::AnalyticJacobian,designs,group,ids,backend;affine_offset)
    use_analytic(method,group)
    return group_jacobian(designs,group,ids,backend;affine_offset)
end
