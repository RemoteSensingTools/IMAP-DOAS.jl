# Layer air masses under gravity that varies with latitude and height, against the potential
# theory of the rotating Earth and a thin-slice integration that share no code with the package.
using IMAPDOAS, Test

# Gravity at the equator and at a pole from the Earth's gravitational constant (m³ s⁻²), its J₂
# and J₄ and its rotation (rad s⁻¹).
function potential_gravity(radius,sin2,centrifugal)
    GM, a, J2, J4 = 3.986004418e14, 6378137.0, 1.08262982e-3, -2.37091e-6
    P2, P4 = (3sin2-1)/2, (35sin2^2-30sin2+3)/8
    return GM/radius^2 * (1 - 3J2*(a/radius)^2*P2 - 5J4*(a/radius)^4*P4) - centrifugal*7.292115e-5^2*radius
end

@testset "Layer air mass under local gravity" begin
    for height in (0.,8e3,3e4)
        @test IMAPDOAS.normal_gravity(0.,height) ≈ potential_gravity(6378137.0+height,0,1) rtol=2e-6
        @test IMAPDOAS.normal_gravity(-90.,height) ≈ potential_gravity(6356752.3142+height,1,0) rtol=2e-6
    end
    # Published GRS 80 value at 45° (Moritz 2000), scaled by the two systems' equatorial gravities.
    @test IMAPDOAS.normal_gravity(45.,0.) ≈ 9.806199203 * 9.7803253359/9.7803267715 atol=2e-8

    # Thin slices of dm = dp/g(z), dz = dp/(ρ g): layers from zero pressure to an elevated surface.
    edges, temperature, humidity = [0.,60.,350.,700.], [215.,240.,285.], [3e-6,8e-4,1.2e-2]
    latitude, surface_altitude = 28., 2900.
    density(p,t,q) = 100p / (8.314462618*t*((1-q)/0.0289647 + q/0.01801528))
    slices, altitude, expected = 20_000, surface_altitude, zeros(3)
    for k in 3:-1:1
        dp = (edges[k+1]-edges[k])/slices
        for i in 1:slices
            p = edges[k+1] - (i-0.5)*dp
            g = IMAPDOAS.normal_gravity(latitude,altitude)
            expected[k] += 100dp/g
            altitude += 100dp/(density(p,temperature[k],humidity[k])*g)
        end
    end
    masses = IMAPDOAS.hydrostatic_moist_masses(edges,temperature,humidity,latitude,surface_altitude)
    @test masses[2:3] ≈ expected[2:3] rtol=2e-6
    # The layer up to zero pressure spreads over tens of kilometres around its mean height.
    @test masses[1] ≈ expected[1] rtol=1e-5
end
