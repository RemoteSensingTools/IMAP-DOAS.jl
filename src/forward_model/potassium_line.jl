# The K I D1 Voigt line on the device: the kernel form of `PotassiumLine` and its
# complex probability function.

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

# Lorentz half-width of the potassium line in nm: fixed, or the fitted state in pm.
@inline lorentz_width(k,::NoStateRow,state,b,::Type{T}) where T = k.lorentz_hwhm_nm
@inline lorentz_width(k,r::StateRow,state,b,::Type{T}) where T = pm_to_nm(state[r.row,b],T)
