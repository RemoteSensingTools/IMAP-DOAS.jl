# Air mass of hydrostatic atmospheric layers: pressure thickness over local gravity, which
# varies with latitude (Earth's rotation and flattening) and falls with height.

"""
    normal_gravity(latitude_deg, height_m) -> g

Normal gravity (m s⁻²) of the WGS 84 ellipsoid at geodetic latitude
`latitude_deg` and height `height_m` (m) above it: on the ellipsoid
(Somigliana)

    g₀ = g_e (1 + k sin²φ) / √(1 − e² sin²φ)

and above it (second-order series in the height)

    g = g₀ [1 − 2 (1 + f + m − 2 f sin²φ) z/a + 3 (z/a)²]

(NIMA TR8350.2, eqs. 4-1 and 4-3). It includes the centrifugal acceleration,
so it is the gravity of the hydrostatic equation. It rises by 0.53 % from
the equator to the poles and falls by 0.031 % per kilometre. Local gravity
anomalies, mostly below 1e-3 m s⁻² (0.01 %), and the height of the geoid above
the ellipsoid (at most about 100 m, 0.003 %) are not included.
"""
function normal_gravity(latitude_deg, height_m)
    s = sind(latitude_deg)^2
    surface = WGS84_EQUATORIAL_GRAVITY_M_S2 * (1 + WGS84_SOMIGLIANA_CONSTANT*s) / sqrt(1 - WGS84_ECCENTRICITY_SQUARED*s)
    z = height_m / WGS84_SEMIMAJOR_AXIS_M
    f = WGS84_FLATTENING
    return surface * (1 - 2*(1 + f + WGS84_GRAVITY_RATIO - 2f*s)*z + 3z^2)
end

"""Whether a latitude (degrees) and surface altitude (m) are usable for `normal_gravity`, not fill values."""
valid_location(latitude_deg,altitude_m) = isfinite(latitude_deg) && abs(latitude_deg) <= 90 &&
    first(SURFACE_ALTITUDE_LIMITS_M) < altitude_m < last(SURFACE_ALTITUDE_LIMITS_M)

"""
    virtual_temperature(temperature_k, specific_humidity)

Temperature (K) at which dry air has the density of moist air of the same
pressure: `T [1 + (M_dry/M_water − 1) q]`, `q` in kg water per kg moist air.
"""
virtual_temperature(temperature_k,specific_humidity) =
    temperature_k * (1 + (DRY_AIR_MOLAR_MASS_KG_MOL/WATER_MOLAR_MASS_KG_MOL - 1)*specific_humidity)

"""
    hydrostatic_moist_masses(edges_hpa, temperature_k, specific_humidity, latitude_deg, surface_altitude_m)

Moist air mass per area (kg m⁻²) of each layer between the pressure edges
`edges_hpa` (top to surface),

    Δp / g(φ, z)        with        dz = −(R T_v / (M_dry g)) d ln p,

for gravity `normal_gravity` at the layer's own height. Heights are integrated
upward from the surface altitude. Each layer has one temperature and humidity,
and its gravity is that at its mass-weighted mean height above its lower edge,

    ⟨z⟩ = H [1 − p_top ln(p_bottom/p_top) / (p_bottom − p_top)],     H = R T_v / (M_dry g).

The top edge may be zero pressure, where `⟨z⟩ = H`.
"""
function hydrostatic_moist_masses(edges_hpa,temperature_k,specific_humidity,latitude_deg,surface_altitude_m)
    masses = zeros(length(temperature_k))
    altitude = Float64(surface_altitude_m)          # of the lower edge of layer k
    for k in reverse(eachindex(masses))
        top, bottom = edges_hpa[k], edges_hpa[k+1]
        # Geopotential (m² s⁻²) per unit of ln p.
        geopotential = MOLAR_GAS_CONSTANT_J_MOL_K / DRY_AIR_MOLAR_MASS_KG_MOL *
            virtual_temperature(temperature_k[k],specific_humidity[k])
        # p ln p → 0 at zero pressure, and no layer lies above that edge.
        log_ratio = iszero(top) ? zero(altitude) : log(bottom/top)
        mean_height = geopotential/normal_gravity(latitude_deg,altitude) * (1 - top*log_ratio/(bottom-top))
        gravity = normal_gravity(latitude_deg,altitude+mean_height)
        masses[k] = PASCAL_PER_HECTOPASCAL*(bottom-top) / gravity
        altitude += geopotential/gravity * log_ratio
    end
    return masses
end

"""Dry-air column (molecules cm⁻²) of a moist air mass per area (kg m⁻²) at specific humidity `q`."""
dry_molecular_column(moist_mass,q) =
    (AVOGADRO_PER_MOL / (SQUARE_CM_PER_SQUARE_M * DRY_AIR_MOLAR_MASS_KG_MOL)) * (1-q) * moist_mass
