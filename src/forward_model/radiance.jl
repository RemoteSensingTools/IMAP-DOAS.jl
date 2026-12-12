# The fine-grid radiance kernel (`radiance_basis!`): solar irradiance times two-way
# Beer–Lambert transmission, plus SIF and the K I line, one basis column per linear coefficient.

"""
    emitted(plane, τ, m) -> transmission

Transmission of emitted radiance from its emission plane to the sensor, for
vertical optical depth `τ` (dimensionless) below the sensor and viewing air
mass `m`: `exp(-τ m)` from the surface (`SurfaceSIF`), one for an emission
defined at the sensor (`ApparentSIF`), and zero without emission.
"""
@inline emitted(::SurfaceSIF,τ,m) = exp(-τ*m)
@inline emitted(::ApparentSIF,τ,m) = one(τ)
@inline emitted(::NoEmission,τ,m) = zero(τ)

"""
    surface_depth(scheme, grid, surface_optical_depth, k, f, b, τ) -> τ_surface

Vertical optical depth between the surface and the sensor at this sample.
Without a separately prepared surface column (`nothing`) the emission crosses
the same atmosphere as the reflected beam, so the result is `τ`. The column
exists only in a window that fits the effective O₂-path reflecting pressure
and has surface SIF or a surface K I line: `τ` then ends at the fitted
reflector, while surface emission crosses the full meteorological column
`surface_optical_depth`, interpolated with the window's scheme at the bracket
`(k, f)` of sounding `b`. That column holds all gas optical depth of the
window except the layers of fitted gas states, which are absent from it (not
held at their prior). Recipe validation rejects fitted gas states in any
window with a fitted reflecting boundary (`validate_window_states`), so the
column holds every gas of such a window.
"""
@inline surface_depth(scheme,grid,::Nothing,k,f,b,τ) = τ
@inline surface_depth(scheme,grid,surface_optical_depth,k,f,b,τ) = interpolant_value(scheme,grid,surface_optical_depth,k,f,b)

"""
    emission_bracket(plane, emission_grid, atm_wavelength) -> (k, f) or nothing

Interpolation bracket of the emission shape at the terrestrial wavelength
(nm, relative to the grid center), found once per sample for its forward and
Jacobian columns. A window without emission has none.
"""
@inline emission_bracket(plane,emission_grid,atm_wavelength) = bracket(emission_grid,atm_wavelength)
@inline emission_bracket(::NoEmission,emission_grid,atm_wavelength) = nothing

"""
    emission_basis!(plane, basis, i, b, order, interpolant, emission_grid, emission_shape, bracket, τ_surface, view_path)

Write the unit-amplitude emission column of fine sample `i`, sounding `b`:

    basis[i, order+2, b] = shape(λ) · emitted(plane, τ_surface, view_path)

`shape` is the tabulated spectral shape of the emission (SIF) at the
terrestrial wavelength and `emitted` its transmission to the sensor. The fitted
amplitude multiplies this column, so it has the radiance units of the fit: the
scene radiance divided by `radiance_scale_photons`. For native OCO that scale is
the L1B band continuum in photons s⁻¹ m⁻² sr⁻¹ µm⁻¹ (`native_window_input` in
ext/oco/windows.jl), so the amplitude is a fraction of the continuum; the
product's `sif_amplitude` times `radiance_scale_photons` is photon radiance.
Nothing is written without emission.
"""
@inline function emission_basis!(plane,basis,i,b,order,interpolant,emission_grid,emission_shape,(k,f),τ_surface,view_path)
    basis[i,order+2,b] = interpolant_value(interpolant,emission_grid,emission_shape,k,f,b) * emitted(plane,τ_surface,view_path)
    return nothing
end
@inline emission_basis!(::NoEmission,basis,i,b,order,interpolant,emission_grid,emission_shape,emission_at,τ_surface,view_path) = nothing

"""
    line_basis!(potassium, basis, i, b, state, width_row, atm_wavelength, τ_surface, view_path)

Write the unit-area K I emission-line column (the last basis column) of fine
sample `i`, sounding `b`: the Voigt profile at `atm_wavelength` (nm) times its
transmission to the sensor (`potassium_basis`). The Lorentz half-width is the
line's fixed value or the fitted width state (`lorentz_width`). Its fitted
coefficient is the line area in radiance × nm. Nothing is written for a
window without a line (`nothing`).
"""
@inline function line_basis!(potassium::PotassiumLine,basis,i,b,state,width_row,atm_wavelength,τ_surface,view_path)
    width_nm = lorentz_width(potassium,width_row,state,b,eltype(basis))
    basis[i,size(basis,2),b] = potassium_basis(potassium,atm_wavelength,τ_surface,view_path,width_nm)
    return nothing
end
@inline line_basis!(::Nothing,basis,i,b,state,width_row,atm_wavelength,τ_surface,view_path) = nothing

"""
    radiance_basis!(backend)(basis, λ, state, solar_table, absorption, emission_table, geometry,
                             calibration, rows, spectral, jacobian; ndrange)

Fill the fine-grid radiance basis for a non-scattering window. Each kernel
index is one wavelength sample `i` and one sounding `b`; `j = columns[b]` is
the sounding's column in the geometry arrays. The inputs arrive in named
groups (built by `window_basis!`): the solar and absorption tables, the
emission shape, the per-sounding `geometry` (air masses and Doppler mappings),
the wavelength `calibration` basis, the optional state `rows` and the window's
`spectral` constants (continuum basis, grid center, emission plane, K I line,
interpolation scheme).

Wavelengths (nm, relative to `grid_center_nm`):

    observed       = λ[i] + shift + calibration polynomial      (detector frame)
    atm_wavelength = (observed + telluric_offset[j]) / telluric_factor[j]
    sun_wavelength = (observed + solar_offset[j]) / solar_factor[j], then the fitted solar stretch

Vertical optical depth `τ` (`depth`) is sampled at the terrestrial wavelength
and solar irradiance `S` (`solar`) at the solar wavelength. The reflected beam
per unit continuum is

    reflected = S · exp[-(sun_path[j] + view_path[j]) · τ]

with `sun_path` and `view_path` the incident and viewing air masses. Column 1
holds `reflected`; columns `2:order+1` multiply it by the continuum polynomial
terms in `x = atm_wavelength / half_width` (a pre-ILS continuum; a post-ILS
continuum has `order = 0` and is applied in detector space). A window with
emission has column `order+2`, the emission shape times its transmission
(`emission_basis!`): a unit apparent-SIF amplitude has no atmospheric
attenuation, a unit surface-SIF amplitude is attenuated along the viewing leg.
A window with a K I line has it as its last column (`line_basis!`).

Each optional component (surface column, emission plane, K I line, state rows)
is selected by the type of its argument, so the kernel compiles only the
branches a window uses. The optional derivative pass reuses this sample's
values and interpolation brackets. The same kernel serves CPU and CUDA through
KernelAbstractions.
"""
@kernel function radiance_basis!(basis, λ, state, solar_table, absorption, emission_table, geometry, calibration,
                                 rows, spectral, jacobian)
    i,b = @index(Global,NTuple)
    (; solar_grid, solar, solar_lengths) = solar_table
    (; gas_grid, gas_lengths, depth, surface_optical_depth) = absorption
    (; emission_grid, emission_shape) = emission_table
    (; columns, sun_path, view_path, telluric_factor, solar_factor, telluric_offset, solar_offset) = geometry
    (; calibration_basis, calibration_indices) = calibration
    (; shift_row, solar_row, solar_state_kind, width_row) = rows
    (; basis_family, order, grid_center_nm, half_width, plane, potassium, interpolant) = spectral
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

    # Sample each spectrum in its own rest frame.
    gas = sounding_grid(gas_grid,gas_lengths,b)
    ka, fa = bracket(gas,atm_wavelength)
    τ = interpolant_value(interpolant,gas,depth,ka,fa,b)
    # Surface emission can traverse the full Met column even for a fitted reflector.
    τ_surface = surface_depth(interpolant,gas,surface_optical_depth,ka,fa,b,τ)
    sun_grid = sounding_grid(solar_grid,solar_lengths,b)
    ks, fs = bracket(sun_grid,sun_wavelength)
    irradiance = interpolant_value(interpolant,sun_grid,solar,ks,fs,b)

    # Unit reflected continuum and its higher polynomial orders.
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

    # Each emission amplitude multiplies a separate unit-radiance basis column.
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

fine_order(::BeforeILS, degree) = degree
fine_order(::AfterILS, degree) = 0
# Log-radiance fits keep a constant fine-grid column; the continuum follows after the logarithm.
fine_order(::RadianceSpace, continuum, degree) = fine_order(continuum, degree)
fine_order(::LogRadianceSpace, continuum, degree) = 0

"""
Emission plane of a window's linear emission column: its emission in radiance
space, none in log-radiance space, where SIF enters as the relative offset state.
"""
linear_emission_plane(w) = linear_emission_plane(w.fit_space,w.emission)
linear_emission_plane(::RadianceSpace,emission) = emission
linear_emission_plane(::LogRadianceSpace,emission) = NoEmission()
# Linear columns of an emission plane and of an optional potassium line.
emission_columns(::NoEmission) = 0
emission_columns(::Union{ApparentSIF,SurfaceSIF}) = 1
line_columns(::Nothing) = 0
line_columns(::PotassiumLine) = 1
emission_count(w) = emission_columns(linear_emission_plane(w)) + line_columns(w.potassium)
nlinear(w) = w.degree + 1 + emission_count(w)
