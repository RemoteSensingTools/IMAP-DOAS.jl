using Test, IMAPDOAS, LinearAlgebra, TOML

@testset "Footprint sequence priors and evidence" begin
    module_ref = IMAPDOAS
    function sequence_recipe(pressure)
        Recipe(Dict("recipe_version"=>1, "states"=>Dict(
            "shift"=>Dict("kind"=>"shift", "lower"=>-3., "upper"=>3., "mean"=>0.1, "sigma"=>1.0,
                          "sequence"=>Dict("kind"=>"previous_accepted", "process_sigma"=>0.2, "accept_chi2"=>2.0)),
            "water"=>Dict("kind"=>"log_scale", "species"=>"H2O", "mean"=>0.0, "sigma"=>1.3,
                          "pressure_hpa"=>pressure)),
            "windows"=>Dict(id=>Dict("range_nm"=>[758.,759.], "states"=>["shift","water"]) for id in ("a","b"))))
    end
    recipe = sequence_recipe([0.,Inf])
    function group(anchor; second_anchor=anchor, shift_mean=0.1, shift_upper=3., active_recipe=recipe)
        Tuple(map(active_recipe.windows) do w
            priors = Dict("shift"=>module_ref.ResolvedPrior(w.id=="a" ? 0.1 : shift_mean,1.,shift_upper,"calibration", "specified"),
                          "water"=>module_ref.ResolvedPrior(0.,1.3,2.,"anchor/$(w.id)","specified"))
            (;window=w,states=Tuple(active_recipe.states),y=ones(Float32,5,1),noise=ones(Float32,5,1),priors,
              h2o_anchor_kg_m2=w.id == "a" ? anchor : second_anchor)
        end)
    end
    context(frame; footprint=2, is_fire=false) = (;frame,footprint,sounding_id=Int64(1000+frame),is_fire)
    first_group = group(2.)
    next_group = group(8.)
    history = module_ref.walk_history(Float32)
    base = @inferred module_ref.group_inputs(first_group,context(1),history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
    shift = findfirst(s -> s.id == "shift",base.states)
    water = findfirst(s -> s.id == "water",base.states)
    @test base.states[shift].unit == "pm"
    @test base.states[water].unit == "1"
    @test length(base.prior_trace) == 2
    @test base.prior_trace[shift].sequence_status == "no_previous"
    @test base.prior_trace[shift].previous_sounding_id == 0
    @test base.prior_trace[water].sequence_status == "independent"
    @test occursin("a: anchor/a",base.prior_trace[water].mean_source)
    @test occursin("b: anchor/b",base.prior_trace[water].mean_source)
    @test base.prior_trace[water].sigma_source == "specified"
    @test base.prior_trace[water].upper == 2.0
    @test base.prior_trace[shift].base_mean == 0.1
    @test base.prior_trace[water].base_sigma == 1.3
    # Distinct source values remain inconsistent even when they round to the same Float32.
    @test_throws ArgumentError module_ref.group_inputs(group(2.;shift_mean=nextfloat(0.1)),context(1),history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)

    p = length(base.linear)
    state = zeros(Float32,p+2)
    state[p+shift] = 0.6f0
    state[p+water] = 0.4f0
    posterior = Diagonal(fill(0.09f0,p+2))
    # The fields of a retrieval fit that `save_walk!` reads.
    # Acceptance follows the default policy, as `result` records it.
    fake_fit(state;status=:converged,solver_status=module_ref.OE.BatchConverged,chi2=1.,decrement=0.) =
        (;status,solver_status,accepted=module_ref.accepted_fit(module_ref.DEFAULT_FIT_ACCEPTANCE,solver_status,decrement,chi2),
          chi2,state,product_state=module_ref.reported_state(Float64,base.states,p,state),covariance=posterior)
    accepted = fake_fit(state)
    module_ref.save_walk!(history,context(1),first_group,base,accepted)

    warm = @inferred module_ref.group_inputs(next_group,context(2),history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
    @test warm.used_previous
    @test warm.μ[shift,1] == 0.6f0
    @test warm.σ[shift,1] ≈ hypot(0.3f0,0.2f0)
    @test warm.μ[water,1] == base.μ[water,1]
    @test warm.σ[water,1] == base.σ[water,1]
    @test warm.initial[water,1] ≈ Float32(Float32(0.4f0 + log(2.)) - log(8.))
    @test warm.prior_trace[shift].sequence_status == "previous_accepted"
    @test warm.prior_trace[water].sequence_status == "independent"
    @test all(r -> r.warm_started && r.previous_frame == 1 && r.previous_sounding_id == 1001,warm.prior_trace)
    @test warm.prior_trace[shift].base_mean == 0.1
    @test warm.prior_trace[shift].base_sigma == 1.0
    ambiguous = group(8.;second_anchor=9.)
    @test_throws "one positive slant-column anchor" module_ref.group_inputs(ambiguous,context(2),history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
    @test_throws "one positive slant-column anchor" module_ref.save_walk!(copy(history),context(2),ambiguous,warm,accepted)
    @test_throws "one positive slant-column anchor" module_ref.group_inputs(group(0.),context(2),history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)

    partial_recipe = sequence_recipe([700.,Inf])
    partial_previous = group(2.;second_anchor=3.,active_recipe=partial_recipe)
    partial_current = group(8.;second_anchor=9.,active_recipe=partial_recipe)
    partial_history = empty(history)
    partial_base = module_ref.group_inputs(partial_previous,context(1),partial_history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
    module_ref.save_walk!(partial_history,context(1),partial_previous,partial_base,accepted)
    partial_warm = module_ref.group_inputs(partial_current,context(2),partial_history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
    @test partial_warm.initial[water,1] == state[p+water]
    @test partial_warm.μ[water,1] == partial_base.μ[water,1]
    @test partial_warm.σ[water,1] == partial_base.σ[water,1]
    @test partial_warm.prior_trace[water].warm_started
    for (obs,reason) in ((context(2;footprint=1),"no_previous"),
                         (context(3),"frame_gap"), (context(2;is_fire=true),"fire_change"))
        reset = module_ref.group_inputs(next_group,obs,history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
        @test reset.prior_trace[shift].sequence_status == reason
        @test reset.μ == base.μ && reset.σ == base.σ && reset.initial == base.initial
        @test !reset.used_previous && !any(r -> r.warm_started,reset.prior_trace)
    end
    disabled = module_ref.group_inputs(next_group,context(2),nothing;use_walk=false,acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
    @test disabled.prior_trace[shift].sequence_status == "disabled"
    @test disabled.initial == base.initial

    boundary_state = copy(state)
    boundary_state[p+shift] = 2.95f0
    for rejected in (fake_fit(state;status=:iteration_limit,solver_status=module_ref.OE.BatchIterationLimit),
                     fake_fit(state;status=:no_descent,solver_status=module_ref.OE.BatchNoDescent,
                              decrement=2module_ref.DEFAULT_DECREMENT_BOUND),
                     fake_fit(state;chi2=nextfloat(2.0)), fake_fit(boundary_state))
        module_ref.save_walk!(history,context(2),next_group,warm,rejected)
        reset = module_ref.group_inputs(next_group,context(3),history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
        @test reset.prior_trace[shift].sequence_status == "previous_rejected"
        @test reset.prior_trace[shift].previous_frame == 2
        @test reset.prior_trace[shift].previous_sounding_id == 1002
        @test reset.μ == base.μ && reset.σ == base.σ && reset.initial == base.initial
    end
    module_ref.save_walk!(history,context(2),next_group,warm,fake_fit(state;chi2=2.0))
    @test module_ref.group_inputs(next_group,context(3),history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE).used_previous

    tighter = group(8.;shift_upper=Float64(state[p+shift]))
    tightened = module_ref.group_inputs(tighter,context(2),empty(history);acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE)
    module_ref.save_walk!(history,context(2),tighter,tightened,accepted)
    @test !module_ref.group_inputs(next_group,context(3),history;acceptance=module_ref.DEFAULT_FIT_ACCEPTANCE).used_previous
end

@testset "Walking warm starts keep the fitted solar stretch" begin
    I = IMAPDOAS
    recipe = Recipe(Dict("recipe_version"=>1, "states"=>Dict(
        "shift"=>Dict("kind"=>"shift", "lower"=>-3., "upper"=>3., "mean"=>0., "sigma"=>1.0,
                      "sequence"=>Dict("kind"=>"previous_accepted", "process_sigma"=>0.2, "accept_chi2"=>2.0)),
        "stretch"=>Dict("kind"=>"solar_stretch", "lower"=>0.999, "upper"=>1.001, "mean"=>1.0, "sigma"=>1e-4)),
        "windows"=>Dict("a"=>Dict("range_nm"=>[758.,759.], "states"=>["shift","stretch"]))))
    window = only(recipe.windows)
    priors = Dict("shift"=>I.ResolvedPrior(0.,1.,3.,"base","specified"),
                  "stretch"=>I.ResolvedPrior(1.,1e-4,1.001,"base","specified"))
    group = ((;window,states=Tuple(recipe.states),y=ones(Float32,5,1),noise=ones(Float32,5,1),priors,h2o_anchor_kg_m2=NaN),)
    context(frame) = (;frame,footprint=1,sounding_id=Int64(3000+frame),is_fire=false)
    history = I.walk_history(Float32)
    base = I.group_inputs(group,context(1),history;acceptance=I.DEFAULT_FIT_ACCEPTANCE)
    p = length(base.linear)
    shift = findfirst(s -> s.id == "shift",base.states)
    stretch = findfirst(s -> s.id == "stretch",base.states)
    # Bounds are fitted offsets δ = s - 1 in the solver and reported in the trace.
    @test base.hi[stretch,1] == Float32(0.001)
    @test base.prior_trace[stretch].upper == Float64(Float32(0.001)) + 1
    @test base.prior_trace[stretch].lower == Float64(Float32(-0.001)) + 1
    # A fitted stretch offset finer than Float32 resolves near one.
    δ = 3.7f-6
    fitted = zeros(Float32,p+2)
    fitted[p+shift] = 0.4f0
    fitted[p+stretch] = δ
    product_state = I.reported_state(Float64,base.states,p,fitted)
    fit = (;status=:converged,solver_status=I.OE.BatchConverged,accepted=true,chi2=1.,
           state=I.reported_state(base.states,p,fitted),product_state,covariance=Diagonal(fill(0.09f0,p+2)))
    I.save_walk!(history,context(1),group,base,fit)
    record = history["shift",1]
    @test record.posterior.warm["stretch"] === δ
    @test record.posterior.warm["shift"] === 0.4f0
    warm = I.group_inputs(group,context(2),history;acceptance=I.DEFAULT_FIT_ACCEPTANCE)
    @test warm.initial[stretch,1] === δ
    @test warm.initial[shift,1] === 0.4f0
    @test warm.prior_trace[stretch].initial_source == "previous_posterior"
    # The checkpoint stores the fitted offset and restores it exactly.
    checkpoint = I.NativeSequenceCheckpoint(Float32,Set{Int64}())
    checkpoint.coverage[1] = [1:1]
    I.checkpoint_history!(checkpoint,1)[("shift",1)] = record
    run = (;precision=Float32,recipe)
    stored(version) = TOML.parse(I.checkpoint_toml(Dict{String,Any}("version"=>version,
        "fire_sounding_ids"=>Int64[],"footprints"=>I.checkpoint_footprints(checkpoint))))
    data = stored(I.SEQUENCE_CHECKPOINT_VERSION)
    @test only(data["footprints"])["walking_states"]["shift"]["warm"]["stretch"] == Float64(δ)
    restored = I.decode_sequence_checkpoint(run,data).histories[1]["shift",1]
    @test restored.posterior.warm == record.posterior.warm
    resumed = I.group_inputs(group,context(2),I.decode_sequence_checkpoint(run,data).histories[1];acceptance=I.DEFAULT_FIT_ACCEPTANCE)
    @test resumed.initial == warm.initial
    # A version-1 checkpoint stored the reported stretch s.
    legacy = stored(1)
    only(legacy["footprints"])["walking_states"]["shift"]["warm"]["stretch"] = product_state[p+stretch]
    @test I.decode_sequence_checkpoint(run,legacy).histories[1]["shift",1].posterior.warm["stretch"] == δ
end

@testset "Shift acceptance uses the actual interval in pm" begin
    inside = IMAPDOAS.inside_walk_bounds
    for (lower,upper) in ((-5.,5.), (10.,20.), (-20.,-10.))
        @test inside(lower+0.3,lower,upper)
        @test inside(upper-0.3,lower,upper)
        @test !inside(lower+0.25,lower,upper)
        @test !inside(upper-0.25,lower,upper)
    end
    @test inside(1.0,0.0,Inf)
    @test !inside(0.0,0.0,Inf)
    @test inside(-1.0,-Inf,0.0)
    @test !inside(0.0,-Inf,0.0)
end

function check_sequence_retrieval(backend)
    recipe = Recipe(Dict("recipe_version"=>1, "states"=>Dict("shift"=>Dict("kind"=>"shift",
        "mean"=>0., "sigma"=>1., "lower"=>-10., "upper"=>10., "walk_sigma"=>0.25)),
        "windows"=>Dict("a"=>Dict("range_nm"=>[758.,759.], "states"=>["shift"]))))
    wavelength = collect(range(758.,759.;length=41))
    pixels = 3:39
    solar = @. 1 - 0.3*exp(-((wavelength-758.4)/0.05)^2)
    inputs = Dict("a"=>Dict("wavelength_nm"=>wavelength, "detector_nm"=>wavelength[pixels],
        "solar"=>solar, "response"=>Matrix{Float64}(I,41,41)[pixels,:], "pressure_hpa"=>[750.],
        "radiance"=>0.8 .* solar[pixels], "noise_sigma"=>fill(0.002,length(pixels))))
    scenes = [prepare(recipe,inputs;frame,footprint=2,sounding_id=2026113000000000+frame) for frame in 1:2]
    results = retrieve_batch(recipe,scenes;backend)
    first_fit, second_fit = [only(only(r).fits) for r in results]
    @test first_fit.status === second_fit.status === :converged
    @test !first_fit.used_previous && second_fit.used_previous
    before, after = only(first_fit.prior_trace), only(second_fit.prior_trace)
    @test before.sequence_status == "no_previous"
    @test after.sequence_status == "previous_accepted"
    @test after.previous_frame == 1
    @test after.previous_sounding_id == first(scenes).sounding_id
    @test after.warm_started
    @test after.base_mean == 0. && after.base_sigma == 1.
    @test only(second_fit.nonlinear_initial) ≈ first_fit.state[end]
    @test only(second_fit.nonlinear_prior_mean) ≈ first_fit.state[end]
    @test only(second_fit.nonlinear_prior_sigma) ≈ hypot(sqrt(first_fit.covariance[end,end]),0.25)
end

@testset "Retrieval applies its footprint sequence" begin
    check_sequence_retrieval(CPU())
end

@testset "Mixed-precision spectral groups keep their own walking priors" begin
    recipe = Recipe(Dict("recipe_version"=>1,
        "states"=>Dict("shift_$id"=>Dict("kind"=>"shift","mean"=>0.,"sigma"=>1.,
            "lower"=>-10.,"upper"=>10.,"walk_sigma"=>0.25) for id in ("a","b")),
        "windows"=>Dict(id=>Dict("range_nm"=>[758.,759.],"states"=>["shift_$id"]) for id in ("a","b"))))
    wavelength = collect(range(758.,759.;length=41))
    pixels = 3:39
    solar = @. 1 - 0.3*exp(-((wavelength-758.4)/0.05)^2)
    data = Dict("wavelength_nm"=>wavelength,"detector_nm"=>wavelength[pixels],
        "solar"=>solar,"response"=>Matrix{Float64}(I,41,41)[pixels,:],"pressure_hpa"=>[750.],
        "radiance"=>0.8 .* solar[pixels],"noise_sigma"=>fill(0.002,length(pixels)))
    inputs = Dict("a"=>data,"b"=>data)
    function mixed_scene(frame)
        low = prepare(recipe,inputs;precision=Float32,frame,footprint=2)
        high = prepare(recipe,inputs;precision=Float64,frame,footprint=2)
        return SpectralScene([low.groups[1],high.groups[2]],frame,2,Int64(frame),UInt64(0),:ready)
    end
    first_scene, second_scene = mixed_scene(1), mixed_scene(2)
    first, second = retrieve_batch(recipe,[first_scene,second_scene])
    @test isequal(retrieve(recipe,first_scene),first)
    for (j,precision) in enumerate((Float32,Float64))
        initial, next = only(first[j].fits), only(second[j].fits)
        @test initial.status === next.status === :converged
        @test eltype(initial.state) === eltype(next.state) === precision
        @test !initial.used_previous && next.used_previous
        @test only(next.prior_trace).previous_sounding_id == first_scene.sounding_id
        @test only(next.nonlinear_prior_sigma) ≈ hypot(sqrt(initial.covariance[end,end]),0.25)
    end
end
