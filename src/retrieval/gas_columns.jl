# Gas column products from fitted profile states: dry-air mole fraction and vertical
# column with uncertainty, gradient and averaging kernel (`gas_column_product`).

profile_weights(state,window) = profile_state_weight.(Ref(state),window.pressure_hpa)
profile_weights(state::State{ArchivedOCOSubcolumn},window) = window.archived_layers[state.id]

function apply_profile_coordinate!(layer_factors,kind::Union{GasScale,GasLogScale},weights,x)
    factor = scale(kind,x)
    for j in eachindex(layer_factors,weights)
        weights[j] && (layer_factors[j] = factor)
    end
    return kind isa GasScale ? one(x) : factor
end
function apply_profile_coordinate!(layer_factors,kind::Union{ProfileMode,ArchivedOCOSubcolumn},weights,x)
    layer_factors .+= weights .* x
    return one(x)
end

const GasColumnProduct{T,V} = @NamedTuple{dry_mole_fraction::Float64,
    vertical_column::Float64,sigma::T,reference_vertical_column::Float64,dry_air_column::Float64,
    vertical_column_gradient::Vector{V},vertical_column_sigma::V,averaging_kernel::Vector{T}}

# The gradient is in the full retrieval coordinates, including zero entries for continuum.
function gas_column_product(window, species, profile, states, nlinear, x, covariance, A)
    dry_air = sum(window.dry_air_column_molec_cm2)
    contribution = window.dry_air_column_molec_cm2 .* profile ./ dry_air
    archived = any(s -> s.species==species && s.kind isa ArchivedOCOSubcolumn,window.states)
    reference_mole_fraction = archived ? 0.0 : sum(contribution)
    layer_factors = fill(archived ? 0.0 : 1.0,length(profile))
    gradient = zeros(eltype(x), length(x))
    for (i, state) in pairs(states)
        state.id in window.window.states && state.species == species || continue
        j = nlinear + i
        weights = profile_weights(state,window)
        weight = dot(contribution,weights)
        archived && (reference_mole_fraction += weight)
        derivative = apply_profile_coordinate!(layer_factors,state.kind,weights,x[j])
        gradient[j] = weight * derivative
    end
    mole_fraction = dot(contribution,layer_factors)
    sigma = sqrt(max(0, dot(gradient, covariance, gradient)))
    return (; dry_mole_fraction=mole_fraction, vertical_column=mole_fraction * dry_air, sigma,
              reference_vertical_column=reference_mole_fraction * dry_air, dry_air_column=dry_air,
              vertical_column_gradient=gradient .* dry_air, vertical_column_sigma=sigma * dry_air,
              averaging_kernel=A' * gradient)
end

"""
    profile_diagnostics(fit, prepared_window, gas)

Reconstruct dry-air layer VMR from a fit and its prepared window. Return the
layer pressures, reference and posterior VMR, propagated VMR covariance, and
the derivative `jacobian` with columns indexed by `coordinate_names`. The
`coordinate_response` maps perturbations in `response_coordinate_names`
to retrieved layer VMR via the fit's averaging kernel in its fitted
coordinates. It describes sensitivity in the fitted subspace.

For `ArchivedOCOSubcolumns`, `subcolumns` reports the per-state reference and
retrieved vertical amounts in molecules cm⁻² and their amount covariance.
`archive_dry_air_subvcd_cm2` follows the archive field convention and contains
water amounts for H₂O and dry air amounts for other gases.
"""
function profile_diagnostics(fit, window, species::Union{AbstractString,Symbol,Gas,Isotopologue})
    gas = gas_id(species)
    reference = get(window.vmr,gas,nothing)
    isnothing(reference) &&
        throw(ArgumentError("window $(window.window.id) has no prepared VMR profile for $gas"))
    states = filter(s->s.kind isa GasProfileState && s.species==gas,window.states)
    coordinate_names = String[s.id for s in states]
    fit_indices = map(coordinate_names) do id
        index = findfirst(==(id),fit.names)
        isnothing(index) && throw(ArgumentError("fit has no profile coordinate $id for $(window.window.id)"))
        index
    end
    archived = any(s -> s.kind isa ArchivedOCOSubcolumn,states)
    layer_factors = fill(archived ? 0.0 : 1.0,length(reference))
    jacobian = zeros(eltype(reference),length(reference),length(states))
    for (j,state) in pairs(states)
        weights = profile_weights(state,window)
        derivative = apply_profile_coordinate!(layer_factors,state.kind,weights,fit.state[fit_indices[j]])
        jacobian[:,j] .= reference .* weights .* derivative
    end
    posterior = reference .* layer_factors
    covariance = jacobian * view(fit.covariance,fit_indices,fit_indices) * jacobian'
    coordinate_response = jacobian * view(fit.averaging_kernel,fit_indices,:)
    diagnostic = (; pressure_hpa=copy(window.pressure_hpa), reference_vmr=copy(reference), posterior_vmr=posterior,
                   covariance, coordinate_names, jacobian, response_coordinate_names=copy(fit.names), coordinate_response)
    archived || return diagnostic
    reference_column_cm2 = jacobian' * window.dry_air_column_molec_cm2
    to_amount = Diagonal(reference_column_cm2)
    archive_dry_air_subvcd_cm2 = gas == "H2O" ? reference_column_cm2 :
        [sum(window.dry_air_column_molec_cm2[profile_weights(state,window)]) for state in states]
    subcolumns = (; reference_column_cm2, archive_dry_air_subvcd_cm2,
                   retrieved_column_cm2=to_amount * fit.state[fit_indices],
                   covariance=to_amount * view(fit.covariance,fit_indices,fit_indices) * to_amount)
    return (; diagnostic..., subcolumns)
end
