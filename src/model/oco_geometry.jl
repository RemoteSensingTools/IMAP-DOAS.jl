# Path lengths apply to the incident and viewing legs independently.
struct PlaneParallelAirMass end
struct ArchivedOCOAirMass end
geometry_name(::PlaneParallelAirMass) = "plane_parallel"
geometry_name(::ArchivedOCOAirMass) = "oco_v42_4"
within_solar_range(::PlaneParallelAirMass,s) = 0 <= s < 90
within_solar_range(::ArchivedOCOAirMass,s) = 0 < s < 85
slant_air_mass(::PlaneParallelAirMass,z) = secd(z)
slant_air_mass(::ArchivedOCOAirMass,z) = inv(cosd(z) + 0.50572 * (96.07995-z)^(-1.6364))

struct HydrostaticOCOAtmosphere end
struct ArchivedOCOAtmosphere end
atmosphere_name(::HydrostaticOCOAtmosphere) = "hydrostatic"
atmosphere_name(::ArchivedOCOAtmosphere) = "oco_v42_4"
