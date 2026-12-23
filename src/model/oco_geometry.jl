# Native OCO run choices: slant-path geometry and atmosphere (hydrostatic or archived
# v42_4), with their run-file labels. The detector-quality policy is in oco_detector_quality.jl.

# Path lengths apply to the incident and viewing legs independently.
struct PlaneParallelAirMass end
struct ArchivedOCOAirMass end
geometry_name(::PlaneParallelAirMass) = "plane_parallel"
geometry_name(::ArchivedOCOAirMass) = "oco_v42_4"
"""Slant-path geometries accepted by the run key `oco.geometry`."""
const OCO_GEOMETRIES = label_table(geometry_name, (PlaneParallelAirMass(), ArchivedOCOAirMass()))
within_solar_range(::PlaneParallelAirMass,s) = 0 <= s < 90
within_solar_range(::ArchivedOCOAirMass,s) = 0 < s < ARCHIVE_MAX_SOLAR_ZENITH_DEG
slant_air_mass(::PlaneParallelAirMass,z) = secd(z)
function slant_air_mass(::ArchivedOCOAirMass,z)
    a, b, c = ARCHIVE_AIR_MASS_COEFFICIENTS
    return inv(cosd(z) + a * (b-z)^(-c))
end

struct HydrostaticOCOAtmosphere end
struct ArchivedOCOAtmosphere end
atmosphere_name(::HydrostaticOCOAtmosphere) = "hydrostatic"
atmosphere_name(::ArchivedOCOAtmosphere) = "oco_v42_4"
"""Gravity that turns layer pressure thickness into air mass, as products record it (`native_fixed_inputs_toml`)."""
gravity_origin(::HydrostaticOCOAtmosphere) = "WGS 84 normal gravity at the sounding latitude, at each layer's height above sounding_altitude"
gravity_origin(::ArchivedOCOAtmosphere) = "oco_v42_4: archived surface formula with inverse-square reduction to the height of each layer's lower edge"
"""Native OCO atmospheres accepted by the run key `oco.atmosphere`."""
const OCO_ATMOSPHERES = label_table(atmosphere_name, (HydrostaticOCOAtmosphere(), ArchivedOCOAtmosphere()))
