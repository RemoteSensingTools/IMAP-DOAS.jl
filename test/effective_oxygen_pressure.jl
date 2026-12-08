using IMAPDOAS, LinearAlgebra, Test, TOML
import AtmosphericAbsorption as AA
import OptimalEstimationRetrievals as OE

@testset "Effective reflecting pressure" begin
    path = EffectiveOxygenPath()
    @test path.maximum_pressure_factor == 1.3
    @test_throws ArgumentError EffectiveOxygenPath(1.0)
    @test_throws ArgumentError EffectiveOxygenPath(Inf)
    policy = TOML.parse("""
        kind = "effective_oxygen_path_pressure"
        lower = 100
        maximum_pressure_factor = 1.3
        [prior]
        kind = "gaussian"
        center = { source = "scene_field", path = "prior_mean/pressure", unit = "hPa" }
        uncertainty = { source = "specified", value = 300.0 }
        """)
    state = IMAPDOAS.parse_state("pressure",policy)
    @test state.kind.policy.maximum_pressure_factor == 1.3
    @test_throws ArgumentError IMAPDOAS.parse_state("pressure",merge(policy,Dict("kind"=>"reflector_pressure")))
    @test_throws ArgumentError State(:pressure,ReflectorPressure(path);prior=GaussianPrior(1000,300))

    λ = collect(range(769.6,770.3;length=101))
    detector = λ[3:2:end-2]
    response = Matrix{Float64}(I,length(λ),length(λ))[3:2:end-2,:]
    pressures = [100., 450., 800., 1000., 1200.]
    temperatures = repeat([230., 310.],1,length(pressures))
    absorption(λ,p,t) = 2e-25 * ((0.3+p/1400)*exp(-((λ-769.79)/0.030)^2) +
                                  (0.4+t/450)*exp(-((λ-770.13)/0.047)^2))
    # One table node beyond each end of the window, read by the default Catmull–Rom lookup.
    λtable = [2λ[1]-λ[2]; λ; 2λ[end]-λ[end-1]]
    cross_sections = [absorption(λtable[k],p,t) for k in reverse(eachindex(λtable)), _ in (0.0,),
                      t in temperatures[:,1], p in pressures]
    atlas = AA.AbscoLUT(AA.resolve_molecule("O2"),-1,reverse(1e7 ./ λtable),pressures,temperatures,[0.0],
                       cross_sections;architecture=AA.CPU())
    surface, upper = 1000., 1300.
    layer_p, layer_t, humidity = [450.,800.], [255.,280.], [0.001,0.012]
    oxygen_vmr = 0.2095
    dry_column(dp,q) = 100dp / 9.80665 * (1-q) / 0.0289647 * 6.02214076e23 / 1e4
    dry = dry_column.(400.,humidity)
    input = Dict("wavelength_nm"=>λ, "detector_nm"=>detector,"response"=>response,
                 "solar"=>1 .- 0.3 .* exp.(-((λ .- 769.95)./0.021).^2),
                 "pressure_hpa"=>layer_p, "temperature_k"=>layer_t,
                 "pressure_edges_hpa"=>[200.,600.,surface],"dry_air_column"=>dry,
                 "prior_vmr/O2"=>fill(oxygen_vmr,2),"incident_airmass"=>1.3,"viewing_airmass"=>1.1,
                 "surface_pressure_hpa"=>surface,"near_surface_specific_humidity"=>humidity[end],
                 "prior_upper/pressure"=>upper,"prior_mean/pressure"=>surface,
                 "radiance"=>ones(length(detector)),"noise_sigma"=>fill(1e-5,length(detector)))
    window = Window(:test;range_nm=(first(λ),last(λ)),reference_nm=771.,
                    continuum_degree=0,emission=ApparentSIF(),states=(:pressure,),fixed_gases=("O2",))
    water = State(:water,GasScale();species="H2O")
    mixed = Window(:mixed;range_nm=(first(λ),last(λ)),reference_nm=771.,
                   continuum_degree=0,states=(:pressure,:water),fixed_gases=("O2",))
    @test_throws ArgumentError RetrievalModel((mixed,state,water);spectroscopy=Dict("O2"=>atlas))
    recipe = RetrievalModel((window,state);spectroscopy=Dict("O2"=>atlas),
                            algorithm=OE.SafeguardedGaussNewton(max_iter=30,tol=1e-7))
    scene = prepare(recipe,Dict("test"=>input))
    prepared = only(only(scene.groups))
    @test prepared.pressure == layer_p
    @test prepared.dry == dry
    @test prepared.edges == [200.,600.,surface,upper]
    @test prepared.surface_pressure_hpa == surface
    @test prepared.priors["pressure"].mean == surface
    @test prepared.priors["pressure"].upper == upper
    @test iszero(prepared.curvature)
    slab = oxygen_vmr * dry_column(upper-surface,humidity[end]) .*
        absorption.(λ,surface,layer_t[end])
    @test prepared.pressure_depth[:,end] ≈ slab rtol=1e-12

    c, sif = 0.91,0.017
    function expected_radiance(p)
        layer_depth = sum(oxygen_vmr*dry[k]*clamp((p-[200.,600.][k])/400.,0,1) .*
                          absorption.(λ,layer_p[k],layer_t[k]) for k in 1:2)
        full_depth = layer_depth .+ clamp((p-surface)/(upper-surface),0,1).*slab
        return response * (c .* input["solar"] .* exp.(-2.4 .* full_depth) .+ sif)
    end
    for p in (700.,surface,1110.,upper)
        @test simulate(scene,[c,sif],[p]) ≈ expected_radiance(p) atol=2e-14
    end
    physical = State(:pressure,ReflectorPressure();prior=state.prior,lower=state.lower)
    physical_recipe = RetrievalModel((window,physical);spectroscopy=Dict("O2"=>atlas))
    physical_input = merge(input,Dict("prior_upper/pressure"=>surface))
    delete!(physical_input,"near_surface_specific_humidity")
    physical_scene = prepare(physical_recipe,Dict("test"=>physical_input))
    @test only(only(physical_scene.groups)).edges == [200.,600.,surface]
    @test simulate(physical_scene,[c,sif],[700.]) == simulate(scene,[c,sif],[700.])
    @test simulate(physical_scene,[c,sif],[surface]) == simulate(scene,[c,sif],[surface])
    @test simulate(prepare(recipe,Dict("test"=>input);precision=Float32),[c,sif],[1110.]) ≈
        expected_radiance(1110.) atol=2e-6
    truth = 1155.
    input["radiance"] = expected_radiance(truth)
    fitted = only(only(retrieve(recipe,prepare(recipe,Dict("test"=>input)))).fits)
    @test fitted.status === :converged
    @test fitted.state ≈ [c,sif,truth] atol=1e-4
    scheme = recipe.absco_interpolation
    @test_throws IMAPDOAS.InvalidSounding IMAPDOAS.effective_oxygen_slab(atlas,λ,1250.,1450.,280.,0.01,oxygen_vmr;absco_interpolation=scheme)
    @test_throws IMAPDOAS.InvalidSounding IMAPDOAS.effective_oxygen_slab(atlas,λ,surface,upper,315.,0.01,oxygen_vmr;absco_interpolation=scheme)
    # A slab that a higher-order lookup drives below zero rejects the sounding;
    # a nonfinite slab is a model error.
    @test IMAPDOAS.checked_oxygen_slab([0.0,0.2]) == [0.0,0.2]
    rejected = try
        IMAPDOAS.checked_oxygen_slab([0.1,-1e-6])
    catch err
        err
    end
    @test rejected == IMAPDOAS.InvalidSounding(:negative_effective_oxygen_optical_depth)
    @test_throws ArgumentError IMAPDOAS.checked_oxygen_slab([0.1,NaN])
end
