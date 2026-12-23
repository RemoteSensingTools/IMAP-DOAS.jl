using Test, IMAPDOAS, LinearAlgebra
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures
# JET is in the test environment, not in examples/cuda, whose CUDA suites reuse these checks.
Base.find_package("JET") === nothing || @eval import JET

# The fitted K screen on potassium_offset_observation (an independent
# Gaussian–Lorentz convolution and a detector offset): apparent emission and a
# fire-only line screened at three Lorentz widths. Returns the table, the
# inputs, the K core channel and the spectrum without the line.
function screened_observation()
    table,inputs,pattern = potassium_offset_observation()
    window = table["windows"]["red"]
    window["emission"] = "apparent"
    window["potassium"]["fire_only"] = true
    window["potassium"]["detection"] = Dict("min_snr"=>3.,"lorentz_hwhm_pm"=>[7.5,15.,30.])
    obs = inputs["red"]
    center = argmin(abs.(obs["detector_nm"] .- window["potassium"]["center_nm"]))
    background = 0.8 .* (obs["response"]*obs["solar"]) .+ POTASSIUM_OFFSET_AMPLITUDE .* pattern
    return (;table,inputs,center,background)
end

# Accuracy of the screened intrinsic FWHM (an independent scipy Voigt
# half-maximum root): the Float64 screen fit, and Float32 at its resolution.
screened_fwhm_tolerance(::Type{Float64}) = (rtol=2e-4, atol=0.0)
screened_fwhm_tolerance(::Type{Float32}) = (rtol=0.0, atol=3e-5)

# The public model switch on a line, its no-line control and an unusable
# spectrum, with the K core channel masked in every spectrum. A second window
# without the line, fitted in a group of its own, loses its SIF to the candidate.
function check_screened_width(backend,T)
    (;table,inputs,center,background) = screened_observation()
    table["solver"]["tolerance"] = 1e-5
    table["windows"]["other"] = Dict("range_nm"=>table["windows"]["red"]["range_nm"],"emission"=>"apparent")
    obs = inputs["red"]
    noise = repeat(obs["noise_sigma"],1,3)
    noise[:,3] .= Inf
    noise[center,:] .= Inf
    no_line = 0.8 .* (obs["response"]*obs["solar"])
    obs["radiance"] = hcat(obs["radiance"],background,background)
    obs["noise_sigma"] = noise
    inputs["other"] = merge(obs,Dict("radiance"=>hcat(no_line,no_line,no_line)))
    model = Recipe(table)
    scene = prepare(model,inputs;precision=T)
    groups = @inferred retrieve(model,scene;backend)
    red, other = (only(g for g in groups if only(g.windows) == id) for id in ("red","other"))
    fits = red.fits
    line,control,masked = fits
    @test getproperty.(fits,:status) == [:converged,:converged,:no_measurements]
    @test line.potassium_candidate && !only(line.sif_products).usable
    @test only(line.sif_products).reason === :potassium_candidate
    @test !control.potassium_candidate && only(control.sif_products).usable
    @test isempty(control.potassium_products) && isempty(masked.potassium_products)
    @test only(line.prior_trace).initial_source == "potassium_width_screen"
    screen, null = (fit.potassium_screen["red"] for fit in (line,control))
    @test screen.status === :candidate && null.status === :not_detected
    @test screen.seed_lorentz_hwhm_pm == 15.0
    @test screen.clean_core_pixels >= 2
    @test abs(null.score) < 1e-2
    product = line.potassium_products["red"]
    @test product.area ≈ T(0.001) rtol=0.002
    @test product.lorentz_hwhm_nm ≈ 0.015 rtol=0.002
    fwhm = screened_fwhm_tolerance(T)
    @test isapprox(product.intrinsic_fwhm_nm,0.030564791958215706;rtol=fwhm.rtol,atol=fwhm.atol)
    @test product.width_usable && product.area_fwhm_covariance > 0
    @test isfinite(product.intrinsic_fwhm_sigma_nm)
    @test product.width_measurement_response isa T
    for fit in (line,control)
        offset_index = only(findall(==("red.instrument_pattern"),fit.names))
        @test fit.state[offset_index] ≈ POTASSIUM_OFFSET_AMPLITUDE rtol=0.002
        @test !fit.mask[center] && count(fit.mask) == size(noise,1)-1
    end
    candidate, clean = other.fits
    @test candidate.status === clean.status === :converged
    @test candidate.potassium_candidate && !only(candidate.sif_products).usable
    @test only(candidate.sif_products).reason === :potassium_candidate
    @test !clean.potassium_candidate && only(clean.sif_products).usable
    return model,scene,groups
end

# The screen in production Float32 and in Float64; in Float32 also on the GPU.
@testset "Screened fire-only K I line" begin
    model,scene,groups = check_screened_width(CPU(),Float64)
    _,single,_ = check_screened_width(CPU(),Float32)
    window = only(w for w in model.windows if w.id == "red")
    for s in (scene,single)
        template = only(w for g in s.groups for w in g if w.window.id == "red").potassium_template
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false IMAPDOAS.potassium_screen(
            template,window,model.detection["red"],s,model.algorithm,CPU();jacobian=AnalyticJacobian(),acceptance=model.acceptance)
    end
    @test !scene.is_fire
    mktempdir() do dir
        # A product holds one spectrum per scene: row 1 holds the fits of the first
        # (the line and the candidate), row 2 those of the second (no line).
        spectrum(j) = [merge(r,(;fits=r.fits[j:j])) for r in groups]
        path = product_of_results(model,scene,[spectrum(1),spectrum(2)],dir)
        stored(name) = vec(IMAPDOAS.RetrievalIO.read_variable(IMAPDOAS.RetrievalIO.CDF5(),path,name))
        @test stored("potassium_candidate") == [1,0]
        @test stored("is_fire") == [0,0]
        @test [IMAPDOAS.SCREEN_STATUS_MEANINGS[c+1] for c in stored("red__potassium_screen_status")] == ["candidate","not_detected"]
        width_sigma = stored("red__potassium_intrinsic_fwhm_sigma_nm")
        @test width_sigma[1] > 0 && isnan(width_sigma[2])
        @test stored("red__sif_usable") == [0,1]
        @test stored("other__sif_usable") == [0,1]
    end
    # An externally labeled observation still receives a fit if the spectrum gives no detection.
    (;table,inputs,background) = screened_observation()
    unlabeled = merge(inputs["red"],Dict("radiance"=>background))
    flagged = prepare(model,Dict("red"=>unlabeled,"other"=>unlabeled);is_fire=true)
    raw = only(only(g for g in retrieve(model,flagged) if only(g.windows) == "red").fits)
    @test !raw.potassium_candidate && haskey(raw.potassium_products,"red")
    @test only(raw.sif_products).reason === :fire
    # Explicit always-on science mode can still study the fitted line on a
    # nondetection, and a candidate suppresses SIF in a window without the line.
    line = table["windows"]["red"]["potassium"]
    line["fire_only"] = false
    table["windows"]["other"] = Dict("range_nm"=>table["windows"]["red"]["range_nm"],"emission"=>"apparent")
    inputs["other"] = inputs["red"]
    prepared = prepare(Recipe(table),inputs)
    probe, other = (only(w for g in prepared.groups for w in g if w.window.id == id) for id in ("red","other"))
    @test !isnothing(probe.window.potassium)
    @test !isnothing(IMAPDOAS.screened_window(probe,1,Dict("red"=>[(detected=false,)]),false,false).window.potassium)
    @test IMAPDOAS.screened_window(other,1,Dict("red"=>[(detected=true,)]),true,false).window.emission === NoEmission()
    @test IMAPDOAS.screened_window(other,1,Dict("red"=>[(detected=false,)]),false,false).window.emission === ApparentSIF()
    delete!(line,"fire_only")
    @test only(w for w in Recipe(table).windows if w.id == "red").potassium.fire_only
end

# Screen statuses on a line, no line, an absorption, a SpikeEOF-triggered core
# and a core with one clean channel. A bounded shift with a footprint walk takes
# the batched screen solver and the walk; the screen above takes the dense one.
@testset "K screen profiles broadband emission and keeps ordinary spike weights" begin
    table, inputs = width_observation()
    window = table["windows"]["red"]
    window["emission"] = "apparent"
    window["potassium"]["detection"] = Dict("lorentz_hwhm_pm"=>[7.5,15.,30.],
                                              "min_core_pixels"=>2,"min_snr"=>5.)
    table["states"]["shift"] = Dict("kind"=>"shift","unit"=>"pm","mean"=>0.0,"sigma"=>1.0,
                                     "lower"=>-3., "upper"=>3., "step"=>0.05,"walk_sigma"=>0.2)
    push!(window["states"],"shift")
    obs = inputs["red"]
    detector = obs["detector_nm"]
    center = argmin(abs.(detector .- window["potassium"]["center_nm"]))
    window["spike_eof"] = Dict("protected_pixels"=>[center])
    window["potassium"]["fire_only"] = true
    n = length(detector)
    solar = obs["response"] * obs["solar"]
    baseline = 0.8 .* solar .+ 0.02
    area_signal = obs["radiance"] .- 0.8 .* solar
    obs["radiance"] = hcat(baseline.+area_signal, baseline, baseline.-area_signal,
                            baseline.+area_signal, baseline.+area_signal)
    noise = repeat(obs["noise_sigma"],1,5)
    score = zeros(n,5)
    score[center,4] = 100
    noise[center,4] *= 1e6
    # Simulate hard/legacy exclusions across the K core, retaining only one good pixel.
    noise[abs.(detector .- detector[center]) .<= 0.065,5] .*= 1e6
    noise[center,5] = noise[center,1]
    obs["noise_sigma"] = noise
    obs["detector_pixel"] = collect(1:n)
    obs["noise_sigma_nominal"] = repeat(noise[:,1],1,5)
    obs["spike_eof_score"] = score
    obs["detector_usable"] = trues(n,5)
    recipe = Recipe(table)
    for is_fire in (false,true)
        scene = prepare(recipe,inputs;is_fire)
        w = only(only(scene.groups)).potassium_template
        # The unconditional protected-pixel recipe can restore nominal science
        # weight; the screen always uses the ordinary inflated uncertainty.
        @test w.noise[center,4] ≈ obs["noise_sigma_nominal"][center,4]
        result = @inferred IMAPDOAS.potassium_screen(w,only(recipe.windows),recipe.detection["red"],
                                           scene,recipe.algorithm,CPU();jacobian=AnalyticJacobian(),recipe.acceptance)
        @test getproperty.(result,:status) == [:candidate,:not_detected,:not_detected,
                                               :spike_ambiguous,:insufficient_support]
        @test getproperty.(result,:detected) == [true,false,false,false,false]
        @test result[1].seed_lorentz_hwhm_pm == 15.0
        @test result[1].score > 5 && abs(result[2].score) < 1e-4 && result[3].score < 0
        @test result[4].triggered_core_pixels == 1 && result[4].spike_available
        @test result[5].clean_core_pixels <= 1
        @test w.noise[center,4] ≈ obs["noise_sigma_nominal"][center,4]
    end
    window["spike_eof"] = Dict("protected_pixels"=>[center],"fire_only"=>true)
    with_ambiguity = Recipe(table)
    one_observation = merge(obs,Dict(key=>obs[key][:,4] for key in
        ("radiance","noise_sigma","noise_sigma_nominal","spike_eof_score","detector_usable")))
    scene = prepare(with_ambiguity,Dict("red"=>one_observation);frame=1,footprint=4,sounding_id=2020090715400574)
    fit = only(only(retrieve(with_ambiguity,scene)).fits)
    @test fit.potassium_ambiguous && !fit.potassium_candidate && !scene.is_fire
    @test isempty(fit.potassium_products)
    @test only(fit.sif_products).reason === :potassium_spike_ambiguous
    @test !only(fit.sif_products).usable
    @test isnan(only(fit.sif_products).amplitude) && isnan(only(fit.sif_products).sigma)
    @test only(only(scene.groups)).noise[center] == noise[center,4]
end

@testset "Detection keys core_sensitivity_fraction and clean_noise_ratio" begin
    defaults = PotassiumDetection()
    @test (defaults.core_sensitivity_fraction, defaults.clean_noise_ratio) == (0.25, 1e5)
    custom = IMAPDOAS.potassium_detection(Dict("core_sensitivity_fraction" => 1.0, "clean_noise_ratio" => 2.0), "detection")
    @test (custom.core_sensitivity_fraction, custom.clean_noise_ratio) == (1.0, 2.0)
    @test custom.min_snr == defaults.min_snr
    for fraction in (0.0, -0.1, 1.5)
        @test_throws "core_sensitivity_fraction must be in (0, 1]" PotassiumDetection(core_sensitivity_fraction=fraction)
    end
    for ratio in (1.0, 0.5, Inf, NaN)
        @test_throws "clean_noise_ratio must be finite and greater than one" PotassiumDetection(clean_noise_ratio=ratio)
    end
    @test_throws "invalid potassium detection settings" PotassiumDetection(clean_noise_ratio=true)
    @test_throws "invalid potassium detection settings" PotassiumDetection(core_sensitivity_fraction="0.5")
end
