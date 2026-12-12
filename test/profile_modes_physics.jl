using IMAPDOAS, LinearAlgebra, Test
import OptimalEstimationRetrievals as OE
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

function check_profile_modes_physics(backend; precision=Float64)
    (; pressure, U, modes, upper, window, recipe, R, incident, viewing, τ, dry, vmr, truth, injected_factors, data, scene) =
        profile_mode_problem(;precision)
    prepared = only(only(scene.groups))
    modeled_reference = R*exp.(-(incident+viewing).*vec(sum(τ;dims=2)))
    @test simulate(scene,[1.0],zeros(3)) ≈ modeled_reference atol=(precision === Float32 ? 2e-6 : 1e-12)
    fits = only(retrieve(recipe,scene;backend)).fits
    for (j,fit) in pairs(fits)
        @test fit.status === :converged
        @test fit.names == ["profile.P0","gas_mode1","gas_mode2","upper"]
        @test fit.state ≈ truth[:,j] atol=(precision === Float32 ? 4e-5 : 2e-6)
        @test minimum(diag(fit.averaging_kernel)) > 0.99

        profile = profile_diagnostics(fit,prepared,Gas(:CO2))
        @test profile.pressure_hpa == pressure && profile.reference_vmr == vmr
        @test profile.coordinate_names == fit.names[2:end]
        @test profile.response_coordinate_names == fit.names
        @test profile.posterior_vmr ≈ vmr .* injected_factors(j) rtol=(precision === Float32 ? 4e-5 : 2e-6)
        @test profile.posterior_vmr[end] == vmr[end]
        J = zeros(6,3)
        J[3:5,1:2] .= vmr[3:5] .* U
        J[1:2,3] .= vmr[1:2] .* exp(fit.state[4])
        @test profile.jacobian ≈ J
        @test profile.covariance ≈ J * fit.covariance[2:end,2:end] * J' rtol=3e-6
        @test profile.coordinate_response ≈ J * fit.averaging_kernel[2:end,:] rtol=3e-6
        @test all(iszero,profile.covariance[end,:])
        @test all(iszero,profile.coordinate_response[end,:])

        column = fit.columns["profile.CO2"]
        g = [0.0; J'*(dry ./ sum(dry))]
        @test column.vertical_column ≈ dot(dry,profile.posterior_vmr) rtol=2e-7
        @test column.dry_mole_fraction ≈ dot(dry ./ sum(dry),profile.posterior_vmr) rtol=2e-7
        @test column.sigma ≈ sqrt(dot(g,fit.covariance,g)) rtol=3e-6
        @test column.averaging_kernel ≈ fit.averaging_kernel'*g rtol=3e-6
    end
    @test_throws "no prepared VMR profile" profile_diagnostics(first(fits),prepared,"H2O")
    widened = merge(data,Dict("prior_upper/gas_mode1"=>2*first(modes.states).upper))
    @test_throws "configured nonnegative VMR bounds" prepare(recipe,Dict("profile"=>widened);precision)
    prior = GaussianPrior(PhysicalEstimate(GasReference()),Specified(0.1))
    unsupported = GasProfile(:gas,"CO2",modes.basis;prior)
    unsupported_model = RetrievalModel((window,unsupported,upper))
    @test_throws "gas_reference requires a scale or log_scale state" prepare(
        unsupported_model,Dict("profile"=>data);precision)
end

@testset "Profile modes and a log scale of CO₂" begin
    check_profile_modes_physics(CPU())
    extended_tests(() -> check_profile_modes_physics(CPU();precision=Float32))
end
