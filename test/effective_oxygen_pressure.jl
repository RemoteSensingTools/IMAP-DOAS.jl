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
    # Not at standard gravity: the slab must take its air per hPa from the lowest layer.
    dry_column(dp,q) = 100dp / 9.78 * (1-q) / 0.0289647 * 6.02214076e23 / 1e4
    dry = dry_column.(400.,humidity)
    input = Dict("wavelength_nm"=>λ, "detector_nm"=>detector,"response"=>response,
                 "solar"=>1 .- 0.3 .* exp.(-((λ .- 769.95)./0.021).^2),
                 "pressure_hpa"=>layer_p, "temperature_k"=>layer_t,
                 "pressure_edges_hpa"=>[200.,600.,surface],"dry_air_column"=>dry,
                 "prior_vmr/O2"=>fill(oxygen_vmr,2),"incident_airmass"=>1.3,"viewing_airmass"=>1.1,
                 "surface_pressure_hpa"=>surface,
                 "prior_upper/pressure"=>upper,"prior_mean/pressure"=>surface,
                 "radiance"=>ones(length(detector)),"noise_sigma"=>fill(1e-5,length(detector)))
    window = Window(:test;range_nm=(first(λ),last(λ)),reference_nm=771.,
                    continuum_degree=0,emission=ApparentSIF(),states=(:pressure,),fixed_gases=("O2",))
    water = State(:water,GasScale();species="H2O")
    mixed = Window(:mixed;range_nm=(first(λ),last(λ)),reference_nm=771.,
                   continuum_degree=0,states=(:pressure,:water),fixed_gases=("O2",))
    @test_throws "requires fixed gas profiles" RetrievalModel((mixed,state,water);spectroscopy=Dict("O2"=>atlas))
    # Surface emission would cross a surface column without the fitted gas: rejected the same way.
    for (emission,line) in ((SurfaceSIF(),nothing),(ApparentSIF(),PotassiumLine(770.108,0.002,0.015,SurfaceSIF())))
        emitting = Window(:emitting;range_nm=(first(λ),last(λ)),reference_nm=771.,continuum_degree=0,
                          emission,potassium=line,states=(:pressure,:water),fixed_gases=("O2",))
        @test_throws "requires fixed gas profiles" RetrievalModel((emitting,state,water);spectroscopy=Dict("O2"=>atlas))
    end
    recipe = RetrievalModel((window,state);spectroscopy=Dict("O2"=>atlas),
                            algorithm=OE.SafeguardedGaussNewton(max_iter=30,tol=1e-7))
    scene = prepare(recipe,Dict("test"=>input))
    prepared = only(only(scene.groups))
    @test prepared.pressure_hpa == layer_p
    @test prepared.dry_air_column_molec_cm2 == dry
    @test prepared.reflector_edges_hpa == [200.,600.,surface,upper]
    @test prepared.surface_pressure_hpa == surface
    @test prepared.priors["pressure"].mean == surface
    @test prepared.priors["pressure"].upper == upper
    @test iszero(prepared.reflector_layer_curvature)
    slab = oxygen_vmr * dry_column(upper-surface,humidity[end]) .*
        absorption.(λ,surface,layer_t[end])
    @test prepared.reflector_layer_depth[:,end] ≈ slab rtol=1e-12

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
    physical_scene = prepare(physical_recipe,Dict("test"=>physical_input))
    @test only(only(physical_scene.groups)).reflector_edges_hpa == [200.,600.,surface]
    @test simulate(physical_scene,[c,sif],[700.]) == simulate(scene,[c,sif],[700.])
    @test simulate(physical_scene,[c,sif],[surface]) == simulate(scene,[c,sif],[surface])
    # The production precision forward model, and a fit of a pressure beyond the surface.
    @test simulate(prepare(recipe,Dict("test"=>input);precision=Float32),[c,sif],[1110.]) ≈
        expected_radiance(1110.) atol=2e-6
    truth = 1155.
    input["radiance"] = expected_radiance(truth)
    fitted = only(only(retrieve(recipe,prepare(recipe,Dict("test"=>input)))).fits)
    @test fitted.status === :converged
    @test fitted.state ≈ [c,sif,truth] atol=1e-4

    @testset "Fixed water in a log-radiance reflector fit" begin
        function broadening_table(nodes)
            sections = [absorption(λtable[k],p,t)*(1+10vmr)
                        for k in reverse(eachindex(λtable)), vmr in nodes,
                            t in temperatures[:,1], p in pressures]
            return AA.AbscoLUT(AA.resolve_molecule("O2"),-1,reverse(1e7 ./ λtable),
                               pressures,temperatures,nodes,sections;architecture=AA.CPU())
        end
        wet_atlas = broadening_table([0.,0.03,0.06])
        no_dry_atlas = broadening_table([0.03,0.06])
        slab_for(lut) = IMAPDOAS.effective_oxygen_slab(lut,λ,surface,upper,layer_t[end],
            dry_column(1.,humidity[end]),oxygen_vmr;absco_interpolation=recipe.absco_interpolation)
        @test slab_for(wet_atlas) ≈ slab rtol=1e-12
        @test_throws ArgumentError slab_for(no_dry_atlas)

        wet = Window(:wet;range_nm=extrema(λ),reference_nm=771.,continuum_degree=0,
                     continuum=AfterILS(),fit_space=LogRadianceSpace(),emission=ApparentSIF(),
                     states=(:pressure,:f),fixed_gases=("O2","H2O"))
        fluorescence = State(:f,RelativeSIF())
        wet_recipe = RetrievalModel((wet,state,fluorescence);spectroscopy=Dict("O2"=>wet_atlas),
                                     algorithm=OE.SafeguardedGaussNewton(max_iter=30,tol=1e-7))
        invalid = Window(:invalid;range_nm=extrema(λ),states=(:pressure,),fixed_gases=("O2","CO2"))
        @test_throws ArgumentError RetrievalModel((invalid,state);spectroscopy=Dict("O2"=>atlas))
        water_line = @. exp(-((λ-770.01)/0.022)^2)
        water_depth = hcat(0.012 .* water_line,0.075 .* water_line)
        broadener = [0.006,0.019]
        wet_input = merge(input,Dict("optical_depth/H2O"=>water_depth,"broadener_vmr/O2"=>broadener))
        function wet_radiance(p)
            fraction = clamp.((p .- [200.,600.])./400.,0.,1.)
            full_depth = sum(fraction[k]*oxygen_vmr*dry[k]*(1+10broadener[k]).*
                             absorption.(λ,layer_p[k],layer_t[k]) for k in 1:2) .+
                         water_depth*fraction .+ clamp((p-surface)/(upper-surface),0.,1.) .* slab
            return c .* (response * (input["solar"] .* exp.(-2.4 .* full_depth)) .+ sif)
        end
        for p in (740.,surface,truth,upper)
            synthetic = wet_radiance(p)
            tested = merge(wet_input,Dict("radiance"=>synthetic))
            prepared_wet = prepare(wet_recipe,Dict("wet"=>tested))
            @test simulate(prepared_wet,[log(c)],[p,sif]) ≈ synthetic atol=2e-14
            p in (740.,truth) || continue
            wet_fit = only(only(retrieve(wet_recipe,prepared_wet)).fits)
            @test wet_fit.status === :converged
            @test wet_fit.state ≈ [log(c),p,sif] atol=1e-4
        end
    end

    scheme = recipe.absco_interpolation
    @test_throws IMAPDOAS.InvalidSounding IMAPDOAS.effective_oxygen_slab(atlas,λ,1250.,1450.,280.,dry_column(1.,0.01),oxygen_vmr;absco_interpolation=scheme)
    @test_throws IMAPDOAS.InvalidSounding IMAPDOAS.effective_oxygen_slab(atlas,λ,surface,upper,315.,dry_column(1.,0.01),oxygen_vmr;absco_interpolation=scheme)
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
