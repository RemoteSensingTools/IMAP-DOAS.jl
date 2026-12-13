# Fine-grid derivatives of the radiance basis with respect to each nonlinear state
# (`radiance_derivative`), sharing the forward kernel's brackets and values.

"""
    surface_depth_change(surface_optical_depth, g) -> g_surface

Change of the surface-to-sensor optical depth per unit of a state that changes
the reflected-path optical depth by `g`. Without a separately prepared surface
column (`nothing`) both paths cross the same atmosphere, so it is `g`. The
prepared surface column (effective O₂-path reflector with surface SIF or a
surface K I line, see `surface_depth`) is the full meteorological column: it
does not follow the fitted reflecting pressure, and fitted gas states, which
would be absent from it, are rejected in such a window: zero.
"""
@inline surface_depth_change(::Nothing,g) = g
@inline surface_depth_change(surface_optical_depth,g) = zero(g)

"""
    optical_depth_derivative(g, s, d) -> (reflected, emitted)

Radiance derivative of a state that changes the vertical optical depth by `g`
per unit at the sample:

    ∂reflected/∂x = -(m_sun + m_view) · g · reflected · P
    ∂emitted/∂x   = (a_sif · shape · ∂T_sif/∂τ + a_line · line · ∂T_line/∂τ) · g_surface

with `d.path = m_sun + m_view` the total slant air mass, `s.reflected` the
reflected beam per unit continuum, `d.P` the fine-grid continuum polynomial,
`a_sif = d.emission_weight` and `a_line = d.line_weight` the fitted emission
amplitudes, `∂T/∂τ` the optical-depth slopes of their transmissions
(`d.emission_slope`, `d.line_emission_slope`) and `g_surface` from
`surface_depth_change`. Public for terms of new optical-depth states.
"""
@inline function optical_depth_derivative(g,s,d)
    g_surface = surface_depth_change(s.surface_optical_depth,g)
    reflected = -d.path*g*s.reflected*d.P
    emitted = (d.emission_weight*d.shape*d.emission_slope + d.line_weight*d.line*d.line_emission_slope)*g_surface
    return reflected, emitted
end
# Optical depth per unit of a gas state at the sample: the window's scheme
# applied to the prepared node coefficients, as to the optical depth itself.
@inline gas_coefficient(J,s,d,column) = interpolant_value(s.interpolant,s.absorption_grid,node_column(J.coefficients,column),s.ka,s.fa,d.b)
@inline radiance_derivative(t::GasTerm,J,s,d) = optical_depth_derivative(gas_coefficient(J,s,d,t.column),s,d)
@inline radiance_derivative(t::LogGasTerm,J,s,d) =
    optical_depth_derivative(gas_coefficient(J,s,d,t.column)*exp(s.state[t.position,d.b]),s,d)
@inline radiance_derivative(t::PressureTerm,J,s,d) = optical_depth_derivative(pressure_derivative(J,s,d.b,t.position),s,d)

"""
    wavelength_derivative(h, s, d) -> (reflected, emitted)

Radiance derivative of a state that moves the observed wavelength by `h` nm
per unit, through the telluric, absorption and solar wavelengths, the
continuum and the emission. The absorption wavelength moves `1 + δ` times as
far as the telluric wavelength under a residual atmospheric velocity
(`s.absorption_delta`, zero without one).
"""
@inline function wavelength_derivative(h,s,d)
    dλ_telluric = h/s.telluric_doppler_factor[d.j]
    dλ_solar = h/s.solar_to_instrument_doppler_factor[d.j]*(one(h)+s.delta)
    absorption_scale = one(h)+s.absorption_delta
    dλ_absorption = dλ_telluric*absorption_scale

    # Product rule for P × S × T. The spectral slopes use different rest frames.
    solar_term = d.solar_slope*dλ_solar*s.attenuation
    absorption_term = d.path*d.τ_slope*dλ_absorption*s.reflected
    continuum_term = s.reflected*d.dP*dλ_telluric/s.half_width
    reflected = (solar_term - absorption_term)*d.P + continuum_term

    # Wavelength changes both the intrinsic emission spectrum and its transmission,
    # whose optical depth is sampled at the absorption wavelength.
    τ_surface_slope = d.τ_surface_slope*absorption_scale
    sif_slope = d.shape_slope*d.emission + d.shape*d.emission_slope*τ_surface_slope
    line_slope = d.line_offset_slope*d.line_emission + d.line*d.line_emission_slope*τ_surface_slope
    emitted = (d.emission_weight*sif_slope + d.line_weight*line_slope)*dλ_telluric
    return reflected, emitted
end
@inline radiance_derivative(::ShiftTerm,J,s,d) = wavelength_derivative(oftype(d.P,NANOMETERS_PER_PICOMETER),s,d)
@inline radiance_derivative(t::CalibrationTerm,J,s,d) =
    wavelength_derivative(oftype(d.P,NANOMETERS_PER_PICOMETER)*s.calibration_basis[d.i,t.calibration],s,d)
@inline function radiance_derivative(t::SolarTerm,J,s,d)
    v = solar_wavelength_delta_derivative(s.solar_state_kind,s.state[t.position,d.b])*(s.unstretched+s.grid_center_nm)
    return d.solar_slope*v*s.attenuation*d.P, zero(d.P)
end
@inline radiance_derivative(::WidthTerm,J,s,d) =
    (zero(d.P), d.line_weight*d.line_width_slope*oftype(d.P,NANOMETERS_PER_PICOMETER)*d.line_emission)

"""
    radiance_derivative(::AtmosphericVelocityTerm, J, s, d) -> (reflected, emitted)

Derivative with respect to a residual atmospheric velocity `v` (m/s). The gas
optical depths are sampled at `λ_a = λ_t (1 + δ(v))` (absolute wavelengths,
`λ_t` the telluric wavelength, `δ = recession_delta(v)`), so

    ∂λ_a/∂v = δ'(v) · λ_t,     ∂τ/∂v = τ'(λ_a) · ∂λ_a/∂v,

with `δ'(v) = -c/(c + v)²` (`recession_delta_derivative`). Positive `v`
samples shorter rest wavelengths, which moves the gas lines toward longer
observed wavelengths. Through Beer–Lambert:

    ∂reflected/∂v = -(m_sun + m_view) · τ'(λ_a) · ∂λ_a/∂v · reflected · P
    ∂emitted/∂v   = (a_sif · shape · ∂T_sif/∂τ + a_line · line · ∂T_line/∂τ) · τ_surface'(λ_a) · ∂λ_a/∂v

The solar spectrum, the emission shape, the K I profile and the continuum do
not depend on `v`. A separately prepared surface column (`surface_depth`) is
atmospheric absorption too and moves with the gas lines.
"""
@inline function radiance_derivative(t::AtmosphericVelocityTerm,J,s,d)
    dλ = recession_delta_derivative(s.state[t.position,d.b])*(s.telluric_wavelength+s.grid_center_nm)
    reflected = -d.path*d.τ_slope*dλ*s.reflected*d.P
    emitted = (d.emission_weight*d.shape*d.emission_slope + d.line_weight*d.line*d.line_emission_slope)*d.τ_surface_slope*dλ
    return reflected, emitted
end

# Storage of the contracted fine-grid derivatives. A detector-space continuum
# multiplies the reflected beam after integration, so its reflected and
# emission derivatives are convolved separately. Log radiance uses only the
# reflected beam, through the affine offset.
struct FoldedDerivative end
struct SplitDerivative end
struct ReflectedDerivative end
derivative_mode(::RadianceSpace,::BeforeILS) = FoldedDerivative()
derivative_mode(::RadianceSpace,::AfterILS) = SplitDerivative()
derivative_mode(::LogRadianceSpace,placement) = ReflectedDerivative()
derivative_columns(::SplitDerivative,n) = 2n
derivative_columns(mode,n) = n
@inline store_derivative!(::FoldedDerivative,out,i,m,b,n,reflected,emission) = (out[i,m,b] = reflected + emission; nothing)
@inline function store_derivative!(::SplitDerivative,out,i,m,b,n,reflected,emission)
    out[i,m,b] = reflected
    out[i,n+m,b] = emission
    return nothing
end
@inline store_derivative!(::ReflectedDerivative,out,i,m,b,n,reflected,emission) = (out[i,m,b] = reflected; nothing)

@inline emitted_derivative(::SurfaceSIF,τ,m) = -m*exp(-τ*m)
@inline emitted_derivative(::Union{ApparentSIF,NoEmission},τ,m) = zero(τ)

"""Derivative of `solar_wavelength_delta` with respect to the solar state."""
solar_wavelength_delta_derivative(::SolarStretch,value) = one(value)
solar_wavelength_delta_derivative(::ResidualSolarVelocity,value) = recession_delta_derivative(value)

@inline surface_slope(scheme,::Nothing,grid,k,f,x,b,slope) = slope
@inline surface_slope(scheme,depth,grid,k,f,x,b,slope) = interpolant_slope(scheme,grid,depth,k,f,x,b)

"""
Voigt profile of `potassium_profile` with its derivatives with respect to the
wavelength offset and the Lorentz half-width, from the derivative of the same
complex probability function (`AtmosphericAbsorption.dw`).
"""
@inline function potassium_profile_derivatives(offset,gaussian,lorentz)
    scale = oftype(gaussian,SQRT_LN2)/gaussian
    z = complex(scale*offset,scale*lorentz)
    w, dw = AA.LineShapes.w(POTASSIUM_CPF,z), AA.LineShapes.dw(POTASSIUM_CPF,z)
    norm = oftype(gaussian,VOIGT_NORMALIZATION)/gaussian
    return norm*real(w), norm*scale*real(dw), -norm*scale*imag(dw)
end

"""
    NodeColumn(values, column)

Column `column` of node × column (× sounding) values, read by the
interpolation schemes as the node values of one quantity.
"""
struct NodeColumn{A}
    values::A
    column::Int32
end
@inline at_sounding(x::NodeColumn,i,b) = at_sounding(x.values,i,x.column,b)

# Column of prepared node values: a prepared array, or each array of a prepared
# tuple. A scheme whose prepared form is another type adds a method.
@inline node_column(values::AbstractArray,column) = NodeColumn(values,Int32(column))
@inline node_column(prepared::Union{Tuple,NamedTuple},column) = map(v -> node_column(v,column),prepared)

# ∂τ/∂p of a partial reflecting layer at the sample, as in `add_optical_depth`:
# the node derivatives of each layer are linear in its prepared total and
# curvature depths, so they are interpolated with the window's scheme. On a
# layer edge, such as the Met surface where an effective O₂ path prior starts,
# each adjacent layer contributes half its one-sided slope: the symmetric
# derivative that central differences see.
@inline function pressure_derivative(J,s,b,position)
    p = s.state[position,b]
    T = typeof(p)
    slope = zero(T)
    half = one(T)/2
    for l in Base.OneTo(J.layers)
        lower, upper = at_sounding(J.reflector_edges_hpa,l,b), at_sounding(J.reflector_edges_hpa,l+1,b)
        upper > lower || continue
        raw = (p-lower)/(upper-lower)
        if zero(T) <= raw <= one(T)
            weight = (raw == zero(T) || raw == one(T)) ? half : one(T)
            total = interpolant_value(s.interpolant,s.absorption_grid,node_column(J.reflector_layer_depth,l),s.ka,s.fa,b)
            curvature = interpolant_value(s.interpolant,s.absorption_grid,node_column(J.reflector_layer_curvature,l),s.ka,s.fa,b)
            slope += weight*muladd(2raw-one(T),curvature,total)/(upper-lower)
        end
    end
    return slope
end

"""
    derivative_context(J, i, b, j, s) -> NamedTuple

Quantities shared by the `radiance_derivative` methods of one fine-grid
sample: its indices `i`, `b`, `j`; the total air mass `path` (incident plus
viewing; the incident leg alone for a direct-sun window) and `viewing_airmass`; the wavelength slopes of the optical depth (`τ_slope`,
`τ_surface_slope`, per unit absorption wavelength), solar spectrum (`solar_slope`) and emission shape
(`shape_slope`); the fine-grid continuum `P` and its derivative `dP` in the
normalized wavelength; and the weighted emission and potassium line values and
slopes. Terms that do not read a value leave its computation to be eliminated.
"""
@inline function derivative_context(J,i,b,j,s)
    T = typeof(s.reflected)
    scheme = s.interpolant
    path = s.incident_airmass[j] + s.viewing_airmass[j]
    viewing_airmass = s.viewing_airmass[j]
    # Optical-depth slopes per unit absorption wavelength, where the depths are sampled.
    τ_slope = interpolant_slope(scheme,s.absorption_grid,s.depth,s.ka,s.fa,s.absorption_wavelength,b)
    τ_surface_slope = surface_slope(scheme,s.surface_optical_depth,s.absorption_grid,s.ka,s.fa,s.absorption_wavelength,b,τ_slope)
    solar_slope = interpolant_slope(scheme,s.solar_grid,s.solar,s.ks,s.fs,s.solar_wavelength,b)
    weights = J.weights
    # Fine-grid continuum and its derivative in the normalized wavelength x.
    x = s.telluric_wavelength/s.half_width
    P, dP = weights[1,b], zero(T)
    previous, current, dprevious, dcurrent = one(x), x, zero(x), one(x)
    for n in 1:s.order
        P = muladd(weights[n+1,b],current,P)
        dP = muladd(weights[n+1,b],dcurrent,dP)
        previous, current, dprevious, dcurrent = current, next_term(s.basis_family,n,x,previous,current),
            dcurrent, next_term_derivative(s.basis_family,n,x,previous,current,dprevious,dcurrent)
    end
    emission = emission_context(s.plane,J,b,viewing_airmass,s)
    line = line_context(s.potassium,J,b,viewing_airmass,s)
    return (; i, b, j, path, viewing_airmass, τ_slope, τ_surface_slope, solar_slope, P, dP, emission..., line...)
end

# Weighted emission shape and its transmission, with their wavelength and
# optical-depth derivatives; zero without linear emission.
@inline function emission_context(plane,J,b,viewing_airmass,s)
    ke, fe = s.emission_at
    return (; emission_weight=J.weights[s.order+2,b],
              shape=interpolant_value(s.interpolant,s.emission_wavelength_nm,s.emission_shape,ke,fe,b),
              shape_slope=interpolant_slope(s.interpolant,s.emission_wavelength_nm,s.emission_shape,ke,fe,s.telluric_wavelength,b),
              emission=emitted(plane,s.τ_surface,viewing_airmass), emission_slope=emitted_derivative(plane,s.τ_surface,viewing_airmass))
end
@inline function emission_context(::NoEmission,J,b,viewing_airmass,s)
    z = zero(s.reflected)
    return (; emission_weight=z, shape=z, shape_slope=z, emission=z, emission_slope=z)
end

# Weighted potassium line profile with its offset and width derivatives and
# its transmission; zero without a line.
@inline function line_context(k::PotassiumLine,J,b,viewing_airmass,s)
    T = typeof(s.reflected)
    width = lorentz_width(k,s.width_row,s.state,b,T)
    line, line_offset_slope, line_width_slope = potassium_profile_derivatives(s.telluric_wavelength-k.center_nm,k.gaussian_hwhm_nm,width)
    return (; line_weight=J.weights[size(J.weights,1),b], line, line_offset_slope, line_width_slope,
              line_emission=emitted(k.plane,s.τ_surface,viewing_airmass), line_emission_slope=emitted_derivative(k.plane,s.τ_surface,viewing_airmass))
end
@inline function line_context(::Nothing,J,b,viewing_airmass,s)
    z = zero(s.reflected)
    return (; line_weight=z, line=z, line_offset_slope=z, line_width_slope=z, line_emission=z, line_emission_slope=z)
end

# Unrolled over the heterogeneous tuple of window terms.
@inline store_terms!(::Tuple{},m,n,J,s,d) = nothing
@inline function store_terms!(terms::Tuple,m,n,J,s,d)
    reflected, emitted = radiance_derivative(first(terms),J,s,d)
    store_derivative!(J.mode,J.out,d.i,m,d.b,n,reflected,emitted)
    return store_terms!(Base.tail(terms),m+1,n,J,s,d)
end

@inline radiance_derivatives!(::Nothing,i,b,j,s) = nothing

"""
Differentiate one fine-grid sample with respect to the nonlinear window
states at fixed linear coefficients. For the reflected beam, differentiate
both the solar irradiance and the Beer–Lambert transmission. Emission has a
viewing-path derivative only at the surface. `s` holds the interpolation
brackets and forward values. Dispatch on each `RadianceTerm` selects its
derivative before the detector integrates the contracted columns.
"""
@inline function radiance_derivatives!(J,i,b,j,s)
    d = derivative_context(J,i,b,j,s)
    store_terms!(J.terms,1,length(J.terms),J,s,d)
    return nothing
end

@inline radiance_derivative(::RelativeSIFTerm,J,s,d) = (zero(d.P),zero(d.P))
