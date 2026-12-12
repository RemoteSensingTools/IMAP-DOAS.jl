# Native OCO run choices: slant-path geometry, atmosphere (hydrostatic or archived
# v4.2.4) and detector-quality policy, with their run-file labels.

# Path lengths apply to the incident and viewing legs independently.
struct PlaneParallelAirMass end
struct ArchivedOCOAirMass end
geometry_name(::PlaneParallelAirMass) = "plane_parallel"
geometry_name(::ArchivedOCOAirMass) = "oco_v42_4"
"""Slant-path geometries accepted by the run key `oco.geometry`."""
const OCO_GEOMETRIES = label_table(geometry_name, (PlaneParallelAirMass(), ArchivedOCOAirMass()))
within_solar_range(::PlaneParallelAirMass,s) = 0 <= s < 90
within_solar_range(::ArchivedOCOAirMass,s) = 0 < s < 85
slant_air_mass(::PlaneParallelAirMass,z) = secd(z)
function slant_air_mass(::ArchivedOCOAirMass,z)
    a, b, c = ARCHIVE_AIR_MASS_COEFFICIENTS
    return inv(cosd(z) + a * (b-z)^(-c))
end

struct HydrostaticOCOAtmosphere end
struct ArchivedOCOAtmosphere end
atmosphere_name(::HydrostaticOCOAtmosphere) = "hydrostatic"
atmosphere_name(::ArchivedOCOAtmosphere) = "oco_v42_4"
"""Native OCO atmospheres accepted by the run key `oco.atmosphere`."""
const OCO_ATMOSPHERES = label_table(atmosphere_name, (HydrostaticOCOAtmosphere(), ArchivedOCOAtmosphere()))

"""Which flagged native OCO detector pixels keep their noise (run key `oco.detector_quality`)."""
abstract type DetectorQuality end
"""Only pixels with quality flag 0 (the default, `"strict"`)."""
struct StrictDetectorQuality <: DetectorQuality end
"""
Also the spatial-only flag of the first O₂ A-band pixels, as the archived
early-A-band SIF window did (`"early_o2_spatial"`).
"""
struct EarlyO2SpatialQuality <: DetectorQuality end
"""
The archived OCO v4.2.4 preprocessor (`"oco_v42_4"`): the early O₂ A-band
spatial flag as `EarlyO2SpatialQuality`, and signed calibrated radiance in the
two gas bands.
"""
struct ArchivedOCODetectorQuality <: DetectorQuality end
detector_quality_name(::StrictDetectorQuality) = "strict"
detector_quality_name(::EarlyO2SpatialQuality) = "early_o2_spatial"
detector_quality_name(::ArchivedOCODetectorQuality) = "oco_v42_4"
"""Detector-quality policies accepted by the run key `oco.detector_quality`."""
const DETECTOR_QUALITIES = label_table(detector_quality_name,
                                       (StrictDetectorQuality(), EarlyO2SpatialQuality(), ArchivedOCODetectorQuality()))
"""Whether the spatial-only flag of the first O₂ A-band pixels keeps nominal noise."""
keeps_early_o2_spatial_flag(::DetectorQuality) = false
keeps_early_o2_spatial_flag(::Union{EarlyO2SpatialQuality,ArchivedOCODetectorQuality}) = true
"""Whether calibrated radiance in the gas bands may be negative (dark channels after background subtraction)."""
keeps_signed_gas_radiance(::DetectorQuality) = false
keeps_signed_gas_radiance(::ArchivedOCODetectorQuality) = true
