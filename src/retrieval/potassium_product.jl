# The K I line product of a fit: integrated D1 radiance, its uncertainty and the
# intrinsic FWHM (`potassium_product`).

function intrinsic_fwhm(gaussian,lorentz)
    isfinite(lorentz) && lorentz >= 0 || return NaN
    half_peak = potassium_profile(0.0,gaussian,lorentz) / 2
    lo,hi = 0.0,2*(gaussian+lorentz)
    for _ in 1:INTRINSIC_FWHM_BISECTION_STEPS
        mid = (lo+hi)/2
        if potassium_profile(mid,gaussian,lorentz) > half_peak
            lo = mid
        else
            hi = mid
        end
    end
    return lo+hi
end

const PotassiumProduct{T} = @NamedTuple{
    area::T, sigma::T, area_mw_m2_sr::Float64, sigma_mw_m2_sr::Float64,
    intrinsic_fwhm_nm::Float64, intrinsic_fwhm_sigma_nm::Float64,
    area_fwhm_covariance::Float64, area_fwhm_covariance_mw_m2_sr_nm::Float64,
    lorentz_hwhm_nm::Float64, width_fitted::Bool, width_at_bound::Bool,
    width_interval_in_bounds::Bool, width_usable::Bool, width_measurement_response::Union{T,Float64}}

# The state coefficient integrates the line in nm. OCO's radiance scale is photons
# per µm; conversion to photons per nm cancels W → mW in the energy product.
# `area_mw_m2_sr` (and the other `_mw_` fields) are in the polarization the scene
# radiance represents (OCO L1B: one linear polarization; the total intensity of
# unpolarized K I emission is twice this), and NaN when the scene has no photon
# radiance scale. `factor` is `radiance_scale × photon_to_mw_m2_sr_nm(center_nm)`
# up to rounding; it keeps this order of operations, which reproduces earlier
# products bit for bit (the library function associates the product differently
# and changes the last bit of many values).
function potassium_product(w, i, names, state, covariance, averaging_kernel, accepted)
    area = state[i]
    sigma = sqrt(max(zero(area),covariance[i,i]))
    line = w.window.potassium
    factor = w.radiance_scale * (PLANCK_CONSTANT_J_S * SPEED_OF_LIGHT_M_S) / (line.center_nm*METERS_PER_NANOMETER)
    width_id = findfirst(s -> s.kind isa PotassiumWidth,w.states)
    fitted = !isnothing(width_id)
    gaussian = Float64(line.gaussian_hwhm_nm)
    lorentz = Float64(line.lorentz_hwhm_nm)
    width_at_bound = false
    width_interval_in_bounds = false
    width_usable = false
    width_response = NaN
    fwhm_sigma = area_fwhm_covariance = NaN
    if fitted
        s = w.states[width_id]
        j = only(findall(==(s.id),names))
        z = state[j]
        lorentz = pm_to_nm(Float64(z))
        if isfinite(lorentz) && lorentz >= 0
            # Differentiate the half-height root in rest-frame nm per state pm.
            step = cbrt(eps(Float64))*max(gaussian,lorentz)
            low = max(0.0,lorentz-step)
            high = lorentz+step
            derivative = pm_to_nm(intrinsic_fwhm(gaussian,high)-intrinsic_fwhm(gaussian,low))/(high-low)
            lorentz_sigma_pm = sqrt(max(zero(area),covariance[j,j]))
            fwhm_sigma = abs(derivative)*lorentz_sigma_pm
            area_fwhm_covariance = derivative*covariance[i,j]
            width_response = averaging_kernel[j,j]
            tol = max(s.step*WIDTH_BOUND_STEP_FRACTION,WIDTH_BOUND_ULPS*eps(eltype(state))*max(abs(z),1))
            width_at_bound = z <= s.lower+tol || z >= w.priors[s.id].upper-tol
            width_interval_in_bounds = s.lower < z-lorentz_sigma_pm && z+lorentz_sigma_pm < w.priors[s.id].upper
            width_usable = accepted && !width_at_bound && width_interval_in_bounds && isfinite(fwhm_sigma) &&
                           fwhm_sigma > 0 && width_response > sqrt(eps(eltype(state)))
        end
    end
    return PotassiumProduct{eltype(state)}((; area, sigma, area_mw_m2_sr=area*factor, sigma_mw_m2_sr=sigma*factor,
        intrinsic_fwhm_nm=intrinsic_fwhm(gaussian,lorentz),intrinsic_fwhm_sigma_nm=fwhm_sigma,
        area_fwhm_covariance,area_fwhm_covariance_mw_m2_sr_nm=area_fwhm_covariance*factor,
        lorentz_hwhm_nm=lorentz,width_fitted=fitted,width_at_bound,width_interval_in_bounds,width_usable,
        width_measurement_response=width_response))
end
