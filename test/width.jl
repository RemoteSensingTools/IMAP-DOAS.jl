using Test, IMAPDOAS, LinearAlgebra
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

# The noise-free fit recovers the injected detector offset to this relative accuracy.
const POTASSIUM_OFFSET_RTOL = 1e-4

# The fitted width, its Voigt FWHM product and width flags, with a detector
# offset among the linear terms (P, potassium area, offset) ahead of the width.
function check_potassium_width(backend)
    table,data,_ = potassium_offset_observation()
    r = Recipe(table)
    scene = prepare(r,data)
    fit = only(only(retrieve(r,scene;backend)).fits)
    @test fit.status === :converged
    @test fit.names == ["red.P0","red.potassium_area","red.instrument_pattern","width"]
    @test fit.units[end] == "pm"
    @test fit.state ≈ [0.8,0.001,POTASSIUM_OFFSET_AMPLITUDE,15.] rtol=2e-5
    @test fit.state[3] ≈ POTASSIUM_OFFSET_AMPLITUDE rtol=POTASSIUM_OFFSET_RTOL
    k = fit.potassium_products["red"]
    @test k.width_fitted == k.width_usable == k.width_interval_in_bounds == 1 && k.width_at_bound == 0
    @test k.lorentz_hwhm_nm ≈ 0.015 rtol=2e-5
    # Independent scipy.special.voigt_profile half-maximum root and derivative.
    @test k.intrinsic_fwhm_nm ≈ 0.030564791958215706 rtol=2e-5
    d = 1.9639037559388006 * 0.001 # d(FWHM / nm) / d(state / pm)
    @test k.intrinsic_fwhm_sigma_nm ≈ d*sqrt(fit.covariance[4,4]) rtol=1e-5
    @test k.area_fwhm_covariance ≈ d*fit.covariance[2,4] rtol=1e-5
    @test k.width_measurement_response > 0.99
    @test k.area_fwhm_covariance > 0
    @test k.sigma ≈ sqrt(fit.covariance[2,2])
    constrained = Recipe(merge(table,Dict("states"=>Dict("width"=>merge(table["states"]["width"],Dict("upper"=>12.))))))
    capped = only(only(retrieve(constrained,prepare(constrained,data);backend)).fits).potassium_products["red"]
    @test capped.width_at_bound == 1 && capped.width_usable == capped.width_interval_in_bounds == 0
    @test capped.lorentz_hwhm_nm ≈ 0.012

    if backend isa CPU
        check_dense_covariance(scene,fit,1)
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
        # A spectrum without the line, and a failed one that keeps its slot.
        red = data["red"]
        no_line = red["response"] * (0.8 .* red["solar"])
        batch = merge(red,Dict("radiance"=>hcat(no_line,fill(NaN,length(no_line))),
                               "noise_sigma"=>repeat(red["noise_sigma"],1,2)))
        null_fit, failed = only(retrieve(r,prepare(r,Dict("red"=>batch)))).fits
        @test null_fit.potassium_products["red"].width_usable == 0
        @test failed.status === :no_measurements
        @test isnan(failed.potassium_products["red"].width_measurement_response)
        delete!(table["windows"]["red"],"potassium")
        @test_throws "needs a potassium line" Recipe(table)
    end
end

@testset "Fitted intrinsic potassium linewidth" begin
    check_potassium_width(CPU())
end
