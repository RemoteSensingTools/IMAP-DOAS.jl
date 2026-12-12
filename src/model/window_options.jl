# Window option types: continuum placement, fit space, emission plane, the K I line
# and the optical path (reflected or direct sun).

abstract type ContinuumPlacement end
"""Evaluate the multiplicative continuum on the fine grid before instrument integration."""
struct BeforeILS <: ContinuumPlacement end
"""Evaluate the multiplicative continuum at detector wavelengths after integration."""
struct AfterILS <: ContinuumPlacement end
abstract type FitSpace end
"""Fit calibrated radiance and its radiance uncertainty."""
struct RadianceSpace <: FitSpace end
"""Fit natural log radiance with a detector polynomial and an optional relative fluorescence offset."""
struct LogRadianceSpace <: FitSpace end
abstract type EmissionPlane end
"""A radiance model without an additive emission source."""
struct NoEmission <: EmissionPlane end
"""Additive fluorescence reported at the sensor."""
struct ApparentSIF <: EmissionPlane end
"""Surface fluorescence transmitted along the viewing leg."""
struct SurfaceSIF <: EmissionPlane end
"""Whether a window with this emission plane fits a SIF term."""
fits_emission(::NoEmission) = false
fits_emission(::Union{ApparentSIF,SurfaceSIF}) = true

"""K I Voigt emission line. The fitted coefficient is its wavelength-integrated radiance."""
struct PotassiumLine{T,P<:EmissionPlane}
    center_nm::T
    gaussian_hwhm_nm::T
    lorentz_hwhm_nm::T
    plane::P
    fire_only::Bool
end
PotassiumLine(center,g,l,plane) = PotassiumLine(center,g,l,plane,false)

abstract type OpticalPath end
"""Sunlight reflected toward an observing instrument, with incident and viewing paths."""
struct ReflectedSun <: OpticalPath end
"""Direct solar transmission to a ground-based spectrometer through one atmospheric path."""
struct DirectSun <: OpticalPath end

"""Fixed detector IDs eligible for protection from signed SpikeEOF downweighting."""
struct SpikeEOFPolicy
    pixels::Dict{Int,Vector{Int}}
    fire_only::Bool
end
