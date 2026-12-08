using IMAPDOAS, LinearAlgebra, Test
import OptimalEstimationRetrievals as OE

# Two profile modes and a log scale of CO₂; also an analytic Jacobian fixture.
function profile_mode_problem(; precision=Float64)
    # The upper edges 400 and 700 belong to the pressure interval ending there.
    # The ordinary log scale is disjoint from the modes, including at 150 hPa.
    pressure = [100.0,150.0,400.0,700.0,900.0,1080.0]
    edges = [150.0,400.0,700.0,950.0]
    U = [0.6 0.2; -0.1 0.6; 0.3 -0.4]
    modes = GasProfile(:gas,"CO2",ProfileModes(edges,U))
    upper = State(:upper,GasLogScale();species="CO2",pressure_hpa=(0.0,150.0),lower=-0.4,upper=0.4)
    window = Window(:profile;range_nm=(1600.0,1601.2),states=(modes,upper))
    recipe = RetrievalModel((window,modes,upper);algorithm=OE.SafeguardedGaussNewton(max_iter=30,tol=1e-7))
    fine = collect(1600.0:0.004:1601.2)
    kept = 3:4:length(fine)-2
    detector = fine[kept]
    bell(λ,center,width) = exp(-((λ-center)/width)^2)
    τ = [0.20bell(λ,1600.10+0.17k,0.026+0.002k) +
         0.026bell(λ,1600.07+0.16mod(k,5),0.018) for λ in fine, k in eachindex(pressure)]
    R = zeros(length(detector),length(fine))
    for (i,k) in pairs(kept)
        R[i,k-1:k+1] .= (0.17,0.66,0.17)
    end
    incident, viewing = 1.4, 1.1
    dry = [1.0e23,1.2e23,2.5e23,3.0e23,4.0e23,3.0e23]
    vmr = [420e-6,403e-6,410e-6,422e-6,425e-6,433e-6]
    truth = [0.84 0.91; 0.25 -0.14; -0.18 0.16; 0.17 -0.08]
    function injected_factors(j)
        m = 1 .+ U*truth[2:3,j]
        upper_scale = exp(truth[4,j])
        return [upper_scale,upper_scale,m...,1.0]
    end
    observations = hcat([truth[1,j].*(R*exp.(-(incident+viewing).*(τ*injected_factors(j))))
                         for j in axes(truth,2)]...)
    data = Dict{String,Any}("wavelength_nm"=>fine,"detector_nm"=>detector,"response"=>R,
        "solar"=>ones(length(fine)),"pressure_hpa"=>pressure,"optical_depth/CO2"=>τ,
        "dry_air_column"=>dry,"prior_vmr/CO2"=>vmr,"incident_airmass"=>incident,
        "viewing_airmass"=>viewing,"radiance"=>observations,"noise_sigma"=>fill(0.001,size(observations)))
    scene = prepare(recipe,Dict("profile"=>data);precision)
    return NamedTuple(Base.@locals())
end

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
