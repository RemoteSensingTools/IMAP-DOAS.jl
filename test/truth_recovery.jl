using IMAPDOAS, LinearAlgebra, Test, HDF5
import OptimalEstimationRetrievals as OE
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

# A 758 nm window with analytic solar and H₂O lines, a finite instrument
# response, a first-degree continuum and flat SIF; the second sounding adds
# deterministic noise.
function truth_fixture()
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
    return (;recipe,observations,truth,continuum,sif,water_scale,shift_pm,radiance_scale,detector,clean,noisy,noise_sigma,
            dry_column,dry_vmr)
end

function check_truth_recovery(backend)
    (;recipe,observations,truth,sif,water_scale,shift_pm,detector,clean,noisy,noise_sigma,dry_column,dry_vmr) = truth_fixture()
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

# Continuum of the full-state products against the injected one and against
# the CPU fit. The joint covariance tolerance is FULL_STATE_COVARIANCE_TOL
# (fixtures.jl).
const FULL_STATE_CONTINUUM_RTOL = Dict(Float64=>1e-6, Float32=>1e-4)
# A noisy fit lies within this many posterior standard deviations of the truth.
const FULL_STATE_NOISE_SIGMAS = 4

"""
The full state of the truth scene on `backend`: kinds, owning windows, priors
and posterior σ of every state, the continuum at the window midpoint against
the injected one and the CPU fit, and the joint posterior covariance against
a dense Float64 reference.
"""
function check_full_state(backend; precision=Float64)
    (;recipe,observations,continuum,radiance_scale) = truth_fixture()
    scene = prepare(recipe,Dict("truth"=>observations);precision)
    fits = only(retrieve(recipe,scene;backend)).fits
    cpu = only(retrieve(recipe,scene;backend=CPU())).fits
    reference_scene = prepare(recipe,Dict("truth"=>observations))
    rtol = FULL_STATE_CONTINUUM_RTOL[precision]
    for (k,(fit,reference)) in enumerate(zip(fits,cpu))
        @test fit.status === :converged
        @test fit.kinds == ["continuum_polynomial","continuum_polynomial","emission","shift","log_scale"]
        @test fit.state_window == fill("truth",length(fit.names))
        @test fit.prior_mean == [0.0; 0.0; 0.0; fit.nonlinear_prior_mean]
        @test all(isinf,fit.prior_sigma)
        @test fit.posterior_sigma == sqrt.(Float64.(diag(fit.covariance)))
        level = only(fit.continuum).no_sif
        # The first-degree Legendre continuum at x = 0 is its constant coefficient.
        @test level.wavelength_nm == 758.5
        @test level.normalized == fit.product_state[1]
        @test level.normalized_sigma == fit.posterior_sigma[1]
        @test level.radiance == level.normalized * radiance_scale
        @test level.radiance_sigma == level.normalized_sigma * radiance_scale
        @test level.normalized ≈ only(reference.continuum).no_sif.normalized rtol=rtol
        @test abs(level.normalized - first(continuum)) <= FULL_STATE_NOISE_SIGMAS*level.normalized_sigma
        # With SIF: P(0) plus the SIF coefficient times the flat shape, σ from their joint block.
        with = only(fit.continuum).with_sif
        g = [1.0,0.0,1.0]
        @test with.normalized ≈ fit.product_state[1] + fit.product_state[3]
        @test with.normalized_sigma ≈ sqrt(dot(g,Float64.(fit.covariance[1:3,1:3]),g))
        @test with.normalized_sigma < level.normalized_sigma
        dense = dense_joint_covariance(reference_scene,fit,k)
        σ = sqrt.(diag(dense))
        @test maximum(abs.(Float64.(fit.covariance) .- dense) ./ (σ*σ')) <= FULL_STATE_COVARIANCE_TOL[precision]
    end
    @test only(first(fits).continuum).no_sif.normalized ≈ first(continuum) rtol=rtol
    check_product_round_trip(recipe,scene,fits)
    return fits
end




function check_dense_covariance_mixed()
    recipe, scene = dense_covariance_mixed_fixture()
    fit = only(only(retrieve(recipe,scene)).fits)
    @test fit.status === :converged
    @test fit.names == ["a.P0","a.P1","a.P2","b.P0","b.sif","b.straylight","o2","f"]
    @test fit.kinds == ["continuum_polynomial","continuum_polynomial","continuum_polynomial",
                        "continuum_polynomial","emission","detector_offset","scale","relative_sif"]
    # Linear terms are reported flat (the log-space regularization is
    # negligible); both nonlinear states have finite Gaussian priors.
    @test all(isinf,fit.prior_sigma[1:6]) && fit.prior_sigma[7:8] == [0.05,0.05]
    check_dense_covariance(scene,fit,1)
    # A joint log/radiance group with a tabulated recipe SIF shape, through the product.
    check_product_round_trip(recipe,scene,[fit])
    # The same converged fit is rejected once its reduced χ² exceeds the ceiling.
    @test fit.accepted && fit.chi2 <= IMAPDOAS.DEFAULT_REDUCED_CHI2_CEILING
    strict = IMAPDOAS.ReducedChi2Ceiling(recipe.acceptance.policy,fit.chi2/2)
    rejected = only(only(retrieve(with_fit_acceptance(recipe,strict),scene)).fits)
    @test rejected.status === :converged && !rejected.accepted && rejected.chi2 == fit.chi2
    @test rejected.nonlinear_at_bound == fit.nonlinear_at_bound
    return fit
end
# The same recipe with another fit-acceptance policy.
with_fit_acceptance(r,acceptance) = IMAPDOAS.with_fields(r;acceptance)

@testset "Known state of a 758 nm SIF, water and shift fit" begin
    check_truth_recovery(CPU())
    check_full_state(CPU())
    # The Float32 repeat; the CUDA Float32 suite runs it on the device.
    extended_tests(() -> check_full_state(CPU();precision=Float32))
    check_dense_covariance_mixed()
end
