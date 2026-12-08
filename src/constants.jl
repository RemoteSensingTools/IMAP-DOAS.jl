# Unit conversions used throughout the package. Physical and numerical
# constants of one component stay next to it; these are shared.

"""Wavelength in nm per picometer of a fitted shift, calibration or potassium width state."""
const NANOMETERS_PER_PICOMETER = 0.001

"""Product of a vacuum wavenumber in cm⁻¹ and its wavelength in nm: ν = 1e7 / λ."""
const WAVENUMBER_WAVELENGTH_PRODUCT = 1e7

"""Wavenumber in cm⁻¹ of a wavelength in nm, and back (the same reciprocal)."""
nm_to_cm1(x) = WAVENUMBER_WAVELENGTH_PRODUCT / x
