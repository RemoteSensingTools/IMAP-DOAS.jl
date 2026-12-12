using Test, IMAPDOAS, LinearAlgebra

# Two Gaussian widths stand in for a pressure-dependent line shape.
# Disable the upper layer's line in the control to remove its spectral information.
function check_direct_sun_recovery(backend)
    λ = collect(1612.8:0.005:1613.2)
    p = [800., 400.]                     # hPa
    dry = [1.6e25, 0.7e25]                # dry molecules per cm²
    vmr = [410e-6, 395e-6]                # prior dry CO₂ mole fractions
    scales = [1.12, 0.78]                 # injected lower and upper multipliers
    airmass, continuum, noise = 1.6, 0.97, 5e-5
    lower = @. 0.20 * exp(-((λ - 1613) / 0.060)^2)
    upper = @. 0.12 * exp(-((λ - 1613) / 0.020)^2)
    window = Window(:fts; range_nm=extrema(λ), path=DirectSun(), states=(:lower,:upper))
    layer(id, pressure, prior) = State(id, GasScale(); species="CO2", pressure_hpa=pressure, prior, step=1e-4)
    prior = GaussianPrior(1.,0.4)
    lower_state = layer(:lower,(600.,1000.),prior)
    model(upper_prior) = RetrievalModel((window,lower_state,layer(:upper,(0.,600.),upper_prior)))
    recipe = model(prior)

    for upper_visible in (true,false)
        τ = hcat(lower, upper_visible .* upper)
        # Independent Beer–Lambert calculation. No package simulation enters the data.
        y = continuum .* exp.(-airmass .* (τ * scales))
        data = Dict("wavelength_nm"=>λ, "detector_nm"=>λ, "response"=>Matrix(1.0I,length(λ),length(λ)),
                    "solar"=>ones(length(λ)), "incident_airmass"=>airmass, "pressure_hpa"=>p,
                    "optical_depth/CO2"=>τ, "dry_air_column"=>dry, "prior_vmr/CO2"=>vmr,
                    "radiance"=>y, "noise_sigma"=>fill(noise,length(λ)))
        observation = Dict("fts"=>data)
        fit = only(only(retrieve(recipe,prepare(recipe,observation);backend)).fits)
        @test fit.status === :converged
        @test fit.nonlinear_initial == [1.,1.]
        @test fit.names == ["fts.P0","lower","upper"]
        expected = upper_visible ? scales : [scales[1],1.]
        # With a resolved line, the weak Gaussian prior shifts the MAP slightly.
        @test fit.state ≈ [continuum; expected] atol=1e-5
        @test maximum(abs,fit.residual) < 0.01noise
        xco2 = dot(dry,vmr .* expected) / sum(dry)
        column = fit.columns["fts.CO2"]
        @test column.dry_mole_fraction ≈ xco2 atol=2e-9
        # Differentiate the independent Beer–Lambert expression at the fitted state.
        beam = exp.(-airmass .* (τ * fit.state[2:3]))
        J = hcat(beam, -airmass .* fit.state[1] .* beam .* τ) ./ noise
        covariance = inv(Symmetric(J' * J + Diagonal([0., inv(0.4^2), inv(0.4^2)])))
        gradient = [0.; dry .* vmr ./ sum(dry)]
        @test column.sigma ≈ sqrt(dot(gradient,covariance,gradient)) rtol=1e-5
        if upper_visible
            @test fit.averaging_kernel[3,3] > 0.99
            @test sqrt(fit.covariance[3,3]) < 0.01
        else
            @test maximum(abs,fit.averaging_kernel[3,:]) < 1e-8
            @test maximum(abs,fit.covariance[3,1:2]) < 1e-10
            @test sqrt(fit.covariance[3,3]) ≈ 0.4
            # Remove its last source of information. This case has no unique solution.
            unconstrained = model(Uninformative(1.))
            failed = only(only(retrieve(unconstrained,prepare(unconstrained,observation);backend)).fits)
            @test failed.status === :rank_deficient
            @test all(isnan,failed.state)
        end
    end
end

@testset "Direct-sun CO₂ layers and their sensitivity" begin
    check_direct_sun_recovery(CPU())
end
