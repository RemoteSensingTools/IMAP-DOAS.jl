using Test, IMAPDOAS, LinearAlgebra
import JET
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

# width_observation supplies an independent Gaussian–Lorentz convolution.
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

@testset "Nonzero detector offset with a masked K core channel" begin
    for T in (Float32,Float64)
        table,data = width_observation()
        table["solver"]["tolerance"] = 1e-5
        w,obs = table["windows"]["red"],data["red"]
        w["potassium"]["detection"] = Dict("min_snr"=>3.,"lorentz_hwhm_pm"=>[7.5,15.,30.])
        λ = obs["detector_nm"]
        pattern = sin.(range(0,5π;length=length(λ)))
        shape = Dict("kind"=>"tabulated","wavelength_nm"=>λ,"values"=>pattern)
        w["detector_offsets"] = [Dict("id"=>"instrument_pattern","shape"=>shape)]
        offset = 0.012
        no_line = 0.8 .* (obs["response"] * obs["solar"])
        obs["radiance"] = hcat(obs["radiance"] .+ offset.*pattern,no_line .+ offset.*pattern)
        center = argmin(abs.(λ .- w["potassium"]["center_nm"]))
        sigma = repeat(obs["noise_sigma"],1,2)
        sigma[center,:] .= Inf
        obs["noise_sigma"] = sigma
        recipe = Recipe(table)
        scene = prepare(recipe,data;precision=T)
        template = only(only(scene.groups)).potassium_template
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false IMAPDOAS.potassium_screen(
            template,only(recipe.windows),recipe.detection["red"],scene,recipe.algorithm,CPU();jacobian=AnalyticJacobian(),recipe.acceptance)
        positive, null = only(retrieve(recipe,scene)).fits
        p, n = (fit.potassium_screen["red"] for fit in (positive,null))
        @test p.status === :candidate && n.status === :not_detected
        @test p.seed_lorentz_hwhm_pm == 15.0
        @test p.clean_core_pixels >= 2
        @test abs(n.score) < 1e-2
        @test positive.potassium_products["red"].area ≈ 0.001 rtol=0.002
        for fit in (positive,null)
            offset_index = only(findall(==("red.instrument_pattern"),fit.names))
            @test fit.state[offset_index] ≈ offset rtol=0.002
            @test !fit.mask[center] && count(fit.mask) == length(λ)-1
        end
    end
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
