scale(::GasScale,x) = x
scale(::GasLogScale,x) = exp(x)
fine_order(::BeforeILS, degree) = degree
fine_order(::AfterILS, degree) = 0
@inline emitted(::SurfaceSIF,τ,m) = exp(-τ*m)
@inline emitted(::ApparentSIF,τ,m) = one(τ)
@inline emitted(::NoEmission,τ,m) = zero(τ)
# A design either shares one atmosphere across its sounding columns or stacks
# independently prepared soundings. Stacked inputs carry the sounding as their
# last axis. Their padded spectral grids record the length used by each sounding.
@inline at_sounding(x::AbstractVector,i,b) = x[i]
@inline at_sounding(x::AbstractMatrix,i,b) = x[i,b]
@inline at_sounding(x::AbstractMatrix,i,j,b) = x[i,j]
@inline at_sounding(x::AbstractArray{<:Any,3},i,j,b) = x[i,j,b]
@inline sounding_grid(grid::AbstractVector,::Nothing,b) = grid
@inline sounding_grid(grid::AbstractMatrix,lengths,b) = @inbounds view(grid,1:lengths[b],b)
@inline surface_depth(scheme, grid, ::Nothing, k, f, b, reflected_depth) = reflected_depth
@inline surface_depth(scheme, grid, depth, k, f, b, reflected_depth) = interpolant_value(scheme,grid,depth,k,f,b)
linear_emission(w) = w.fit_space isa RadianceSpace && !(w.emission isa NoEmission)
emission_count(w) = linear_emission(w) + !isnothing(w.potassium)
nlinear(w) = w.degree + 1 + emission_count(w)

kernel_line(::Nothing, ref, T) = nothing
kernel_line(k::PotassiumLine, ref, T) =
    PotassiumLine(T(k.center_nm-ref),T(k.gaussian_hwhm_nm),T(k.lorentz_hwhm_nm),k.plane)

"""
Complex probability function of the potassium Voigt line. The profile and its
analytic derivatives (`potassium_profile_derivatives`) both use it.
"""
const POTASSIUM_CPF = AA.LineShapes.HumlicekWeideman32()
# √ln2 converts a Gaussian half width to the Voigt argument scale, and
# √(ln2/π) normalizes the profile to unit area. Both are converted to the
# working precision at the call, so no Float64 arithmetic reaches a device.
const SQRT_LN2 = AA.Constants.SQRT_LN2
const VOIGT_NORMALIZATION = AA.Constants.SQRT_LN2_OVER_SQRT_PI

# The Voigt profile integrates to one in wavelength; its coefficient is radiance × nm.
@inline function potassium_profile(offset, gaussian, lorentz)
    ratio = oftype(gaussian,SQRT_LN2) * lorentz / gaussian
    return AA.LineShapes.voigt(POTASSIUM_CPF,offset,gaussian,ratio)
end
@inline potassium_basis(k::PotassiumLine,wavelength,τ,view,lorentz=k.lorentz_hwhm_nm) =
    potassium_profile(wavelength-k.center_nm,k.gaussian_hwhm_nm,lorentz) * emitted(k.plane,τ,view)

"""
    StateRow(row) / NoStateRow()

Row of an optional window state (shift, solar wavelength, potassium width,
relative SIF) in the group state matrix, or its absence. The type carries the
choice, so the kernels compile only the branch a window uses. `row` is an index
position and reaches the device as `Int32`.
"""
struct StateRow
    row::Int32
end
StateRow(row::Integer) = StateRow(Int32(row))
struct NoStateRow end
const OptionalStateRow = Union{StateRow,NoStateRow}

@inline state_value(r::StateRow,state,b) = state[r.row,b]

# Detector wavelength shift in nm; zero without a shift state.
@inline shift_nm(::NoStateRow,state,b,::Type{T}) where T = zero(T)
@inline shift_nm(r::StateRow,state,b,::Type{T}) where T = state_value(r,state,b)*T(NANOMETERS_PER_PICOMETER)

# Solar wavelength and its relative change δ; the unstretched wavelength without a solar state.
@inline solar_wavelength(::NoStateRow,kind,state,b,unstretched,center) = (unstretched,zero(unstretched))
@inline function solar_wavelength(r::StateRow,kind,state,b,unstretched,center)
    delta = solar_wavelength_delta(kind,state_value(r,state,b))
    # Preserve a small coordinate through subtraction of the reference wavelength.
    return muladd(delta,unstretched+center,unstretched), delta
end

# Lorentz half-width of the potassium line in nm: fixed, or the fitted state in pm.
@inline lorentz_width(k,::NoStateRow,state,b,::Type{T}) where T = k.lorentz_hwhm_nm
@inline lorentz_width(k,r::StateRow,state,b,::Type{T}) where T = state_value(r,state,b)*T(NANOMETERS_PER_PICOMETER)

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
        τ += fraction * (at_sounding(a.layer_depth,i,k,b) + (fraction-one(τ))*at_sounding(a.curvature,i,k,b))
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

"""
    radiance_basis!(...)

Fill the fine-grid radiance basis for a non-scattering window. Each kernel
index is one wavelength sample and one sounding. Evaluate vertical optical
depth at the terrestrial wavelength and irradiance at the solar wavelength.

The reflected beam is `S exp[-(m_sun + m_view) τ]`. A pre-ILS continuum
multiplies it on this grid. For a post-ILS continuum, store the beam alone so
the detector-space polynomial can be applied after integration. A unit
apparent-SIF amplitude has no atmospheric attenuation. A unit surface-SIF
amplitude is attenuated along the viewing leg.

The optional derivative pass reuses this sample's values and interpolation
brackets. The same kernel serves CPU and CUDA through KernelAbstractions.
"""
@kernel function radiance_basis!(basis, λ, solar_grid, solar, solar_lengths, gas_grid, gas_lengths, depth, surface_optical_depth,
                                emission_grid, emission_shape,
                                columns, state, shift_row, solar_row, solar_state_kind, basis_family, order, sun_path, view_path,
                                telluric_factor, solar_factor, telluric_offset, solar_offset,
                                calibration_basis, calibration_indices,
                                grid_center_nm, half_width, plane, potassium, width_row, interpolant, jacobian)
    i,b = @index(Global,NTuple)
    j = columns[b]
    # All wavelength grids are centered before conversion to the working precision.
    shift = shift_nm(shift_row,state,b,eltype(basis))
    calibration_pm = zero(eltype(basis))
    for term in eachindex(calibration_indices)
        calibration_pm = muladd(calibration_basis[i,term],state[calibration_indices[term],b],calibration_pm)
    end
    observed = λ[i] + shift
    observed = muladd(eltype(basis)(NANOMETERS_PER_PICOMETER),calibration_pm,observed)
    atm_wavelength = (observed + telluric_offset[j]) / telluric_factor[j]
    unstretched = (observed + solar_offset[j]) / solar_factor[j]
    sun_wavelength, delta = solar_wavelength(solar_row,solar_state_kind,state,b,unstretched,grid_center_nm)
    gas = sounding_grid(gas_grid,gas_lengths,b)
    ka, fa = bracket(gas,atm_wavelength)
    τ = interpolant_value(interpolant,gas,depth,ka,fa,b)
    τ_surface = surface_depth(interpolant,gas,surface_optical_depth,ka,fa,b,τ)
    sun_grid = sounding_grid(solar_grid,solar_lengths,b)
    ks, fs = bracket(sun_grid,sun_wavelength)
    irradiance = interpolant_value(interpolant,sun_grid,solar,ks,fs,b)
    attenuation = exp(-τ * (sun_path[j] + view_path[j]))
    reflected = irradiance * attenuation
    basis[i,1,b] = reflected
    # Generate each polynomial term once on [-1,1] across the fit interval.
    x = atm_wavelength / half_width
    previous, current = one(x), x
    for n in 1:order
        basis[i,n+1,b] = reflected * current
        previous, current = current, next_term(basis_family,n,x,previous,current)
    end
    emission_at = emission_bracket(plane,emission_grid,atm_wavelength)
    emission_basis!(plane,basis,i,b,order,interpolant,emission_grid,emission_shape,emission_at,τ_surface,view_path[j])
    line_basis!(potassium,basis,i,b,state,width_row,atm_wavelength,τ_surface,view_path[j])
    # The analytic Jacobian reuses this sample's brackets and interpolated inputs.
    radiance_derivatives!(jacobian,i,b,j,
        (; gas, ka, fa, depth, surface_optical_depth, sun_grid, ks, fs, solar, emission_grid, emission_shape, emission_at,
           state, solar_state_kind, basis_family, order, sun_path, view_path, telluric_factor, solar_factor,
           calibration_basis, grid_center_nm, half_width, plane, potassium, width_row, interpolant,
           atm_wavelength, sun_wavelength, unstretched, delta, τ_surface, irradiance, attenuation, reflected))
end
# The emission-grid bracket of one sample, found once for its forward and
# Jacobian columns; none without emission.
@inline emission_bracket(plane,emission_grid,atm_wavelength) = bracket(emission_grid,atm_wavelength)
@inline emission_bracket(::NoEmission,emission_grid,atm_wavelength) = nothing
# The linear emission column of one sample; none without emission.
@inline function emission_basis!(plane,basis,i,b,order,interpolant,emission_grid,emission_shape,(k,f),τ_surface,view_path)
    basis[i,order+2,b] = interpolant_value(interpolant,emission_grid,emission_shape,k,f,b) * emitted(plane,τ_surface,view_path)
    return nothing
end
@inline emission_basis!(::NoEmission,basis,i,b,order,interpolant,emission_grid,emission_shape,emission_at,τ_surface,view_path) = nothing

# The potassium line column of one sample, with a fitted or fixed Lorentz width; none without a line.
@inline function line_basis!(potassium::PotassiumLine,basis,i,b,state,width_row,atm_wavelength,τ_surface,view_path)
    width_nm = lorentz_width(potassium,width_row,state,b,eltype(basis))
    basis[i,size(basis,2),b] = potassium_basis(potassium,atm_wavelength,τ_surface,view_path,width_nm)
    return nothing
end
@inline line_basis!(::Nothing,basis,i,b,state,width_row,atm_wavelength,τ_surface,view_path) = nothing
