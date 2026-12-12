# The `optical_layers!` kernel: fitted gas states applied to the prepared layer optical
# depths, giving the vertical optical depth on the absorption grid (telluric rest frame,
# Doppler-shifted relative to the fine grid) for each trial state.

scale(::GasScale,x) = x
scale(::GasLogScale,x) = exp(x)
"""The derivative of a gas multiplier `scale(kind, x)` with respect to the fitted `x`."""
scale_derivative(::GasScale,x) = one(x)
scale_derivative(::GasLogScale,x) = exp(x)

"""
    add_optical_depth(term, τ, i, b, layers) -> τ

Add the vertical optical depth of one window state at absorption-grid sample
`i` of sounding `b` to `τ`. `layers` holds the gas coefficients, the state
matrix and the reflecting-layer edges, depths and curvatures. Terms that do not change the
optical depth return `τ`. A new optical-depth state defines a term (see
`depth_term`) and this method.
"""
@inline add_optical_depth(term,τ,i,b,layers) = τ
@inline add_optical_depth(t::GasTerm,τ,i,b,a) = muladd(at_sounding(a.coefficients,i,t.column,b),a.state[t.position,b],τ)
@inline add_optical_depth(t::LogGasTerm,τ,i,b,a) = muladd(at_sounding(a.coefficients,i,t.column,b),exp(a.state[t.position,b]),τ)
"""
    add_optical_depth(::PressureTerm, τ, i, b, layers)

Optical depth above a fitted reflecting pressure `p` (hPa): with layer `k`
between the edges `p_k < p_{k+1}` (`reflector_edges_hpa`), the fraction of it
above the reflector is `f_k = clamp((p − p_k)/(p_{k+1} − p_k), 0, 1)` and

    τ(p) = Σ_k f_k [τ_k + (f_k − 1) c_k]

where `τ_k` is the layer's full vertical optical depth
(`reflector_layer_depth`) and `c_k` its curvature
(`reflector_layer_curvature`, the scene's `optical_depth_quadratic`): the
quadratic term of the depth accumulated within the layer as a function of the
fraction, zero when the absorption is uniform in pressure. Complete layers
(`f_k = 1`) contribute `τ_k`, layers below the reflector nothing.
"""
@inline function add_optical_depth(t::PressureTerm,τ,i,b,a)
    p = a.state[t.position,b]
    for k in axes(a.reflector_layer_depth,2)
        lower, upper = at_sounding(a.reflector_edges_hpa,k,b), at_sounding(a.reflector_edges_hpa,k+1,b)
        fraction = clamp((p-lower)/(upper-lower),zero(τ),one(τ))
        layer_depth = at_sounding(a.reflector_layer_depth,i,k,b)
        curvature = at_sounding(a.reflector_layer_curvature,i,k,b)
        τ += fraction * (layer_depth + (fraction-one(τ))*curvature)
    end
    return τ
end
# Unrolled over the heterogeneous tuple of the window's optical-depth terms.
@inline add_optical_depths(::Tuple{},τ,i,b,a) = τ
@inline add_optical_depths(terms::Tuple,τ,i,b,a) =
    add_optical_depths(Base.tail(terms),add_optical_depth(first(terms),τ,i,b,a),i,b,a)

# τ is a dimensionless vertical optical depth on the absorption grid: the fixed
# depth plus one contribution per optical-depth term of the window.
@kernel function optical_layers!(depth, fixed, coefficients, state, terms, reflector_edges_hpa, reflector_layer_depth,
                                 reflector_layer_curvature)
    i,b = @index(Global,NTuple)
    depth[i,b] = add_optical_depths(terms,at_sounding(fixed,i,b),i,b,
        (; coefficients, state, reflector_edges_hpa, reflector_layer_depth, reflector_layer_curvature))
end
