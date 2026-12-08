using IMAPDOAS, LinearAlgebra, Test
import OptimalEstimation as OE

function check_truth_recovery(backend)
    band = Window(:truth; range_nm=(758.,759.), reference_nm=757., continuum_degree=1,
                  continuum=AfterILS(), emission=ApparentSIF(), states=(:shift,:water))
    shift = State(:shift, Shift(); prior=Uninformative(-4.), lower=-15., upper=15., step=0.025)
    water = State(:water, GasLogScale(); species="H2O", lower=-1., upper=1., step=0.001)
    recipe = RetrievalModel((band,shift,water); algorithm=OE.SafeguardedGaussNewton(max_iter=30,tol=1e-7))

    # Radiance is in units of 2e20 photons s⁻¹ m⁻² sr⁻¹ µm⁻¹. The continuum
    # coefficients and apparent SIF use those same units. Shift is in pm.
    continuum = [0.87,-0.06]
    sif, water_scale, shift_pm = 0.018, 1.35, 3.7
    truth = [continuum; sif; shift_pm; log(water_scale)]
    radiance_scale = 2e20
    incident, viewing = 1.65, 1.12
    telluric_doppler, solar_doppler = 1.000013, 0.999978

    padded = collect(757.96:0.004:759.04)
    wavelength = padded[11:end-10]
    detector = wavelength[21:3:end-20]
    # Sample the line functions in their own rest frames. The true shifted
    # coordinates lie on table knots, so interpolation error does not enter the
    # injected spectrum. Padding also covers every allowed trial shift.
    gas_grid = (padded .+ shift_pm/1000) ./ telluric_doppler
    solar_grid = (padded .+ shift_pm/1000) ./ (telluric_doppler*solar_doppler)
    bell(λ, center, width) = exp(-((λ-center)/width)^2)
    solar(λ) = 1 - 0.54*bell(λ,758.21,0.016) - 0.32*bell(λ,758.47,0.027) - 0.43*bell(λ,758.78,0.019)
    upper_water(λ) = 0.040*bell(λ,758.34,0.020) + 0.021*bell(λ,758.63,0.017)
    lower_water(λ) = 0.108*bell(λ,758.34,0.024) + 0.051*bell(λ,758.63,0.022)
    optical_depth = hcat(upper_water.(gas_grid), lower_water.(gas_grid))

    # Integrate through finite, normalized Gaussian detector responses, with a
    # 0.040 nm FWHM and support truncated at ±0.080 nm around each pixel.
    response = [abs(λ-d) <= 0.080 ? exp(-4 * log(2) * ((λ-d)/0.040)^2) : 0.0
                for d in detector, λ in wavelength]
    response ./= sum(response;dims=2)
    reflected = map(wavelength) do λ
        λgas = (λ + shift_pm/1000) / telluric_doppler
        λsun = λgas / solar_doppler
        slant_depth = (incident + viewing) * water_scale * (upper_water(λgas) + lower_water(λgas))
        solar(λsun) * exp(-slant_depth)
    end
    # A first-degree Legendre continuum on [758,759] nm acts on the convolved
    # reflected beam. Flat apparent SIF adds the same radiance at each pixel.
    clean = map(eachindex(detector)) do i
        x = (detector[i] - 758.5)/0.5
        (continuum[1] + continuum[2]*x) * dot(response[i,:],reflected) + sif
    end
    noise_sigma = collect(range(0.0012,0.0018;length=length(detector)))
    perturbation = [sin(2.17i) + cos(1.33i + 0.45) for i in eachindex(detector)]
    perturbation ./= sqrt(sum(abs2,perturbation)/length(perturbation))
    noisy = clean .+ noise_sigma .* perturbation
    dry_column, dry_vmr = [4e24,1.5e25], [0.002,0.009]
    observations = Dict("wavelength_nm"=>wavelength, "detector_nm"=>detector, "response"=>response,
        "solar_wavelength_nm"=>solar_grid, "solar"=>solar.(solar_grid), "absorption_wavelength_nm"=>gas_grid,
        "pressure_hpa"=>[450.0,850.0], "optical_depth/H2O"=>optical_depth,
        "dry_air_column"=>dry_column, "prior_vmr/H2O"=>dry_vmr,
        "incident_airmass"=>incident, "viewing_airmass"=>viewing, "telluric_doppler_factor"=>telluric_doppler,
        "solar_doppler_factor"=>solar_doppler, "radiance_scale_photons"=>radiance_scale,
        "radiance"=>hcat(clean,noisy), "noise_sigma"=>hcat(noise_sigma,noise_sigma))
    scene = prepare(recipe,Dict("truth"=>observations))
    exact, perturbed = only(retrieve(recipe,scene;backend)).fits

    @test exact.status === perturbed.status === :converged
    @test exact.names == ["truth.P0","truth.P1","truth.sif","shift","water"]
    @test exact.units[4:5] == ["pm","1"]
    @test exact.nonlinear_initial == [-4.0,0.0]
    @test abs(exact.nonlinear_initial[1] - shift_pm) > 5.0
    @test abs(exact.nonlinear_initial[2] - log(water_scale)) > 0.25
    @test all(exact.mask) && all(perturbed.mask)
    # Allow for floating-point interpolation and solver stopping. These bounds
    # are much smaller than either the injected signal or the fit's noise errors.
    @test all(abs.(exact.state .- truth) .<= [5e-7,5e-7,5e-7,1e-4,5e-6])
    @test only(exact.sif_products).amplitude ≈ sif atol=5e-7
    @test exp(exact.state[5]) ≈ water_scale rtol=5e-6
    @test exact.columns["truth.H2O"].vertical_column ≈ water_scale*dot(dry_column,dry_vmr) rtol=5e-6
    @test maximum(abs.(exact.modeled .- clean) ./ noise_sigma) < 1e-4
    @test exact.chi2 < 1e-8

    # A single reproducible noise realization should fit within its own
    # uncertainty. Check each marginal rather than expecting exact recovery.
    posterior_sigma = sqrt.(diag(perturbed.covariance))
    @test all(isfinite,posterior_sigma) && all(>(0),posterior_sigma)
    @test all(abs.(perturbed.state .- truth) .<= 4 .* posterior_sigma)
    residual = noisy .- perturbed.modeled
    @test perturbed.residual ≈ residual atol=1e-14
    # All five independent fitted coordinates have zero prior precision.
    expected_chi2 = sum(abs2,residual ./ noise_sigma) / (length(detector) - length(truth))
    @test perturbed.chi2 ≈ expected_chi2 rtol=1e-8
    @test 0.5 < perturbed.chi2 < 1.6
    return (;detector,clean,noisy,noise_sigma,exact,perturbed,truth)
end
