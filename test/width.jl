# Independently integrate the Gaussian–Lorentzian convolution, then apply a
# detector response broader than the intrinsic line before fitting it back.
function width_observation(; prior=9., upper=40., true_width=15.)
    g, center = 0.002, 770.108
    λ = collect(center .+ (-0.21:0.001:0.21))
    detector = λ[26:8:end-25]
    R = [exp(-0.5*((w-d)/0.012)^2) for d in detector, w in λ]
    R ./= sum(R;dims=2)
    solar = @. 1 - 0.4*exp(-((λ-center+0.065)/0.014)^2)
    z = collect(-8:0.1:8)
    gaussian_mass = exp.(-z.^2 ./ 2)
    gaussian_mass ./= sum(gaussian_mass)
    offsets = (g/sqrt(2log(2))) .* z
    lorentz = true_width * 0.001
    profile = [sum(gaussian_mass .* (lorentz/π) ./ ((w-center .- offsets).^2 .+ lorentz^2)) for w in λ]
    area = 0.001
    y = R * (0.8 .* solar .+ area .* profile)
    table = Dict("recipe_version"=>1,
        "windows"=>Dict("red"=>Dict("range_nm"=>collect(extrema(λ)),"states"=>["width"],
            "potassium"=>Dict("center_nm"=>center,"gaussian_hwhm_nm"=>g,"lorentz_hwhm_nm"=>0.006,"plane"=>"apparent"))),
        "states"=>Dict("width"=>Dict("kind"=>"potassium_width","mean"=>prior,"sigma"=>2000.,
            "upper"=>upper,"lower"=>0.,"step"=>0.05)),
        "solver"=>Dict("tolerance"=>1e-9,"max_iter"=>40))
    data = Dict("red"=>Dict("wavelength_nm"=>λ,"detector_nm"=>detector,"response"=>R,
        "solar"=>solar,"radiance"=>y,"noise_sigma"=>fill(5e-5,length(y))))
    return table,data
end

function check_potassium_width(backend)
    table,data = width_observation()
    r = Recipe(table)
    scene = prepare(r,data)
    fit = only(only(retrieve(r,scene;backend)).fits)
    @test fit.status === :converged
    @test fit.names == ["red.P0","red.potassium_area","width"]
    @test fit.units[end] == "pm"
    @test fit.state ≈ [0.8,0.001,15.] rtol=2e-5
    k = fit.potassium_products["red"]
    @test k.width_fitted == k.width_usable == k.width_interval_in_bounds == 1 && k.width_at_bound == 0
    @test k.lorentz_hwhm_nm ≈ 0.015 rtol=2e-5
    # Independent scipy.special.voigt_profile half-maximum root and derivative.
    @test k.intrinsic_fwhm_nm ≈ 0.030564791958215706 rtol=2e-5
    d = 1.9639037559388006 * 0.001 # d(FWHM / nm) / d(state / pm)
    @test k.intrinsic_fwhm_sigma_nm ≈ d*sqrt(fit.covariance[3,3]) rtol=1e-5
    @test k.area_fwhm_covariance ≈ d*fit.covariance[2,3] rtol=1e-5
    @test k.width_measurement_response > 0.99
    @test k.area_fwhm_covariance > 0
    @test k.sigma ≈ sqrt(fit.covariance[2,2])
    constrained = Recipe(merge(table,Dict("states"=>Dict("width"=>merge(table["states"]["width"],Dict("upper"=>12.))))))
    capped = only(only(retrieve(constrained,prepare(constrained,data);backend)).fits).potassium_products["red"]
    @test capped.width_at_bound == 1 && capped.width_usable == capped.width_interval_in_bounds == 0
    @test capped.lorentz_hwhm_nm ≈ 0.012

    if backend isa CPU
        cfg = table["states"]["width"]
        # The estimate is interior but its local two-sided interval intersects the limit.
        almost = Recipe(merge(table,Dict("states"=>Dict("width"=>merge(cfg,Dict("upper"=>15.01))))))
        unresolved = only(only(retrieve(almost,prepare(almost,data))).fits).potassium_products["red"]
        @test unresolved.width_at_bound == 0
        @test unresolved.width_interval_in_bounds == unresolved.width_usable == 0
        for bad in (Dict("unit"=>"nm"),Dict("lower"=>-1.),Dict("upper"=>Inf))
            altered = merge(table,Dict("states"=>Dict("width"=>merge(cfg,bad))))
            @test_throws ArgumentError Recipe(altered)
        end
        # A coarse cell lies away from the nominal line center, but within the shift bounds.
        shift = IMAPDOAS.parse_state("shift",Dict("kind"=>"shift","mean"=>0,"sigma"=>2,"lower"=>-20,"upper"=>20))
        priors = Dict("shift"=>(upper=20.,))
        line = only(r.windows).potassium
        offsets = filter(x -> !(5 <= x <= 7),collect(-50:50)) .* 0.001
        wave = line.center_nm .+ offsets
        sampling(states) = IMAPDOAS.check_line_sampling(line,wave,wave,[1.],only(r.windows),states,priors,eltype(wave))
        @test_throws "finer spectral grid" sampling((only(r.states),shift))
        wider = IMAPDOAS.parse_state("width",merge(cfg,Dict("lower"=>5.)))
        @test isnothing(sampling((wider,shift)))
        shared_table = deepcopy(table)
        first_window = shared_table["windows"]["red"]
        first_window["potassium"]["fire_only"] = true
        shared_table["windows"]["second"] = deepcopy(first_window)
        shared = Recipe(shared_table)
        both = Dict("red"=>data["red"],"second"=>data["red"])
        ordinary = prepare(shared,both)
        fire = prepare(shared,both;is_fire=true)
        @test length(ordinary.groups) == 2 && all(g -> isempty(only(g).states),ordinary.groups)
        @test length(fire.groups) == 1 && length(only(fire.groups)) == 2
        fixed_table = deepcopy(table)
        empty!(fixed_table["states"])
        empty!(fixed_table["windows"]["red"]["states"])
        fixed = Recipe(fixed_table)
        fp = only(only(retrieve(fixed,prepare(fixed,data))).fits).potassium_products["red"]
        @test fp.width_fitted == fp.width_usable == 0
        @test fp.intrinsic_fwhm_nm > 0 && isnan(fp.intrinsic_fwhm_sigma_nm)
        @test isnan(fp.area_fwhm_covariance)
        row = copy(data["red"])
        row["radiance"] = row["response"] * (0.8 .* row["solar"])
        null_fit = only(only(retrieve(r,prepare(r,Dict("red"=>row)))).fits)
        @test null_fit.potassium_products["red"].width_usable == 0
        delete!(table["windows"]["red"],"potassium")
        @test_throws "needs a potassium line" Recipe(table)
    end
end

function check_float32_width(backend)
    table,data = width_observation()
    table["solver"]["tolerance"] = 1e-5
    r = Recipe(table)
    fit = only(only(retrieve(r,prepare(r,data;precision=Float32);backend)).fits)
    product = fit.potassium_products["red"]
    @test fit.status == :converged && product.width_usable == 1
    @test product.intrinsic_fwhm_nm ≈ 0.030564791958215706 atol=3e-5
    @test product.area ≈ 0.001 rtol=2e-3
    @test isfinite(product.intrinsic_fwhm_sigma_nm) && product.area_fwhm_covariance > 0
    if backend isa CPU
        red = data["red"]
        failed_radiance = fill(NaN,length(red["radiance"]))
        batch = merge(red,Dict("radiance"=>hcat(red["radiance"],failed_radiance),
                               "noise_sigma"=>repeat(red["noise_sigma"],1,2)))
        fits = only(retrieve(r,prepare(r,Dict("red"=>batch);precision=Float32))).fits
        @test [f.status for f in fits] == [:converged,:no_measurements]
        @test fits[1].potassium_products["red"].width_measurement_response isa Float32
        @test isnan(fits[2].potassium_products["red"].width_measurement_response)
    end
end

# Test the public model switch on a line, its no-line control and an unusable spectrum.
function check_screened_width(backend,T)
    table,inputs = width_observation()
    table["solver"]["tolerance"] = 1e-5
    win = table["windows"]["red"]
    win["emission"] = "apparent"
    win["potassium"]["fire_only"] = true
    win["potassium"]["detection"] = Dict("min_snr"=>3.,"lorentz_hwhm_pm"=>[7.5,15.,30.])
    obs = inputs["red"]
    no_line = 0.8 .* (obs["response"]*obs["solar"])
    obs["radiance"] = hcat(obs["radiance"],no_line,no_line)
    noise = repeat(obs["noise_sigma"],1,3)
    noise[:,3] .= Inf
    obs["noise_sigma"] = noise
    model = Recipe(table)
    scene = prepare(model,inputs;precision=T)
    fits = only(@inferred retrieve(model,scene;backend)).fits
    line,control,masked = fits
    @test getproperty.(fits,:status) == [:converged,:converged,:no_measurements]
    @test line.potassium_candidate && !only(line.sif_products).usable
    @test !control.potassium_candidate && only(control.sif_products).usable
    @test isempty(control.potassium_products) && isempty(masked.potassium_products)
    product = line.potassium_products["red"]
    @test product.area ≈ T(0.001) rtol=0.002
    @test product.lorentz_hwhm_nm ≈ 0.015 rtol=0.002
    @test product.width_usable && product.area_fwhm_covariance > 0
    @test product.width_measurement_response isa T
    return nothing
end

"""
Linear-term order with a potassium line and a detector offset (P, potassium
area, offset) and the joint covariance against the dense reference.
"""
function check_dense_covariance_potassium_offset()
    table,data = width_observation()
    w,obs = table["windows"]["red"],data["red"]
    λ = obs["detector_nm"]
    pattern = sin.(range(0,5π;length=length(λ)))
    w["detector_offsets"] = [Dict("id"=>"instrument_pattern","shape"=>Dict("kind"=>"tabulated","wavelength_nm"=>λ,"values"=>pattern))]
    obs["radiance"] = obs["radiance"] .+ POTASSIUM_OFFSET_AMPLITUDE .* pattern
    recipe = Recipe(table)
    scene = prepare(recipe,data)
    fit = only(only(retrieve(recipe,scene)).fits)
    @test fit.status === :converged
    @test fit.names == ["red.P0","red.potassium_area","red.instrument_pattern","width"]
    @test fit.state[3] ≈ POTASSIUM_OFFSET_AMPLITUDE rtol=POTASSIUM_OFFSET_RTOL
    check_dense_covariance(scene,fit,1)
    return nothing
end
const POTASSIUM_OFFSET_AMPLITUDE = 0.012
# The noise-free fit recovers the injected offset to this relative accuracy.
const POTASSIUM_OFFSET_RTOL = 1e-4
