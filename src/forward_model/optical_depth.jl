# The `optical_layers!` kernel: fitted gas states applied to the prepared layer optical
# depths, giving the vertical optical depth on the fine grid for each trial state.

scale(::GasScale,x) = x
scale(::GasLogScale,x) = exp(x)

"""
    add_optical_depth(term, τ, i, b, layers) -> τ

Add the vertical optical depth of one window state at fine sample `i` of
sounding `b` to `τ`. `layers` holds the gas coefficients, the state matrix and
the reflecting-layer edges, depths and curvatures. Terms that do not change the
optical depth return `τ`. A new optical-depth state defines a term (see
`depth_term`) and this method.
"""
@inline add_optical_depth(term,τ,i,b,layers) = τ
@inline add_optical_depth(t::GasTerm,τ,i,b,a) = muladd(at_sounding(a.coefficients,i,t.column,b),a.state[t.position,b],τ)
@inline add_optical_depth(t::LogGasTerm,τ,i,b,a) = muladd(at_sounding(a.coefficients,i,t.column,b),exp(a.state[t.position,b]),τ)
# A partial reflecting layer integrates the supplied within-layer quadratic;
# complete layers contribute their full τ.
@inline function add_optical_depth(t::PressureTerm,τ,i,b,a)
    p = a.state[t.position,b]
    for k in axes(a.layer_depth,2)
        lower, upper = at_sounding(a.edges,k,b), at_sounding(a.edges,k+1,b)
        fraction = clamp((p-lower)/(upper-lower),zero(τ),one(τ))
        layer_depth = at_sounding(a.layer_depth,i,k,b)
        curvature = at_sounding(a.curvature,i,k,b)
        τ += fraction * (layer_depth + (fraction-one(τ))*curvature)
    end
    return τ
end
# Unrolled over the heterogeneous tuple of the window's optical-depth terms.
@inline add_optical_depths(::Tuple{},τ,i,b,a) = τ
@inline add_optical_depths(terms::Tuple,τ,i,b,a) =
    add_optical_depths(Base.tail(terms),add_optical_depth(first(terms),τ,i,b,a),i,b,a)

# τ is a dimensionless vertical optical depth: the fixed depth plus one
# contribution per optical-depth term of the window.
@kernel function optical_layers!(depth, fixed, coefficients, state, terms, edges, layer_depth, curvature)
    i,b = @index(Global,NTuple)
    depth[i,b] = add_optical_depths(terms,at_sounding(fixed,i,b),i,b,(; coefficients, state, edges, layer_depth, curvature))
end
