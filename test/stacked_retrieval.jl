using IMAPDOAS, LinearAlgebra, Test
import OptimalEstimationRetrievals as OE
const IStack = IMAPDOAS

# Independent single-sounding scenes in the 758–759 nm window. Each sounding has
# its own SIF, H₂O, shift, air masses, Doppler factors, gas and solar grid
# lengths and noise. Two have masked detectors, one has no usable detector and
# one uses a different detector selection, which needs its own batch.
function stacked_scenes(; precision=Float64, solver=OE.SafeguardedGaussNewton, first_guess=RecipeFirstGuess())
    band = Window(:stack; range_nm=(758.,759.), reference_nm=757., continuum_degree=1,
                  continuum=AfterILS(), emission=ApparentSIF(), states=(:shift,:water))
    shift = State(:shift, Shift(); prior=Uninformative(-4.), lower=-15., upper=15., step=0.025, first_guess)
    water = State(:water, GasLogScale(); species="H2O", lower=-1., upper=1., step=0.001)
    tol = precision === Float32 ? 1e-5 : 1e-7
    recipe = RetrievalModel((band,shift,water); algorithm=solver(max_iter=30,tol=tol))
    padded = collect(757.96:0.004:759.04)
    wavelength = padded[11:end-10]
    bell(λ, center, width) = exp(-((λ-center)/width)^2)
    solar(λ) = 1 - 0.54*bell(λ,758.21,0.016) - 0.32*bell(λ,758.47,0.027) - 0.43*bell(λ,758.78,0.019)
    upper_water(λ) = 0.040*bell(λ,758.34,0.020) + 0.021*bell(λ,758.63,0.017)
    lower_water(λ) = 0.108*bell(λ,758.34,0.024) + 0.051*bell(λ,758.63,0.022)
    function observation(k; selection=21:3:length(wavelength)-20, masked=Int[])
        detector = wavelength[selection]
        shift_pm = -3 + 1.7k
        water_scale = 0.8 + 0.15k
        incident, viewing = 1.2 + 0.11k, 1.02 + 0.03k
        telluric, solar_doppler = 1 + 2e-6*(k-3), 1 - 3e-6*k
        sif = 0.004k
        continuum = [0.87-0.02k, -0.06+0.01k]
        # Distinct grid lengths per sounding exercise the padded device layout.
        gas_grid = padded[1:end-mod(k,3)] ./ telluric
        solar_grid = padded[1+mod(k,2):end] ./ (telluric*solar_doppler)
        response = [abs(λ-d) <= 0.080 ? exp(-4*log(2)*((λ-d)/0.040)^2) : 0.0 for d in detector, λ in wavelength]
        response ./= sum(response;dims=2)
        reflected = map(wavelength) do λ
            λgas = (λ + shift_pm/1000)/telluric
            slant = (incident+viewing)*water_scale*(upper_water(λgas)+lower_water(λgas))
            solar(λgas/solar_doppler)*exp(-slant)
        end
        clean = map(eachindex(detector)) do i
            x = (detector[i]-758.5)/0.5
            (continuum[1] + continuum[2]*x)*dot(response[i,:],reflected) + sif
        end
        noise = collect(range(0.0012,0.0018;length=length(detector)))
        radiance = clean .+ noise .* [sin(2.17i+k) + cos(1.33i+0.45k) for i in eachindex(detector)]
        noise[masked] .= Inf
        Dict("wavelength_nm"=>wavelength, "detector_nm"=>detector, "response"=>response,
            "solar_wavelength_nm"=>solar_grid, "solar"=>solar.(solar_grid), "absorption_wavelength_nm"=>gas_grid,
            "pressure_hpa"=>[450.0,850.0],
            "optical_depth/H2O"=>hcat(upper_water.(gas_grid),lower_water.(gas_grid)) .* (1 + 0.05k),
            "dry_air_column"=>[4e24,1.5e25], "prior_vmr/H2O"=>[0.002,0.009] .* (1 + 0.05k),
            "incident_airmass"=>incident, "viewing_airmass"=>viewing, "telluric_doppler_factor"=>telluric,
            "solar_doppler_factor"=>solar_doppler, "radiance_scale_photons"=>2e20,
            "radiance"=>radiance, "noise_sigma"=>noise)
    end
    scene(k; kw...) = prepare(recipe,Dict("stack"=>observation(k;kw...));precision,frame=k,footprint=1,sounding_id=k)
    ready = [scene(1), scene(2;masked=[3,4,9]), scene(3), scene(4;selection=22:3:length(wavelength)-20),
             scene(5;masked=[1]), scene(6), scene(7;masked=collect(1:length(21:3:length(wavelength)-20)))]
    # A hard L1 rejection keeps its slot without window groups.
    rejected = SpectralScene((),8,1,Int64(8),UInt64(1),:l1_quality)
    scenes = IStack.SpectralScene[ready[1:3]...,rejected,ready[4:end]...]
    return recipe, scenes
end

# The batched solver on one sounding at a time, as the unchunked CUDA path fits each scene.
function single_sounding_fits(recipe,scene,backend)
    isempty(scene.groups) && return IStack.retrieve_scene(recipe,scene,backend,IStack.walk_history(Float64))
    map(collect(scene.groups)) do group
        args = IStack.group_inputs(group,scene,IStack.walk_history(Float64);acceptance=IStack.DEFAULT_FIT_ACCEPTANCE)
        (;windows=[w.window.id for w in group],fits=IStack.batch_fit(group,args,recipe.algorithm,backend,
                                                               any(IStack.requires_affine,group);
                                                               jacobian=IStack.nonlinear_jacobian(recipe)))
    end
end

# Float32 designs can differ in the last bit when the convolution multiplies
# more columns at once. The iterative fit amplifies that to small posterior
# differences and can move a stopping test by one iteration.
function compare_stacked(chunked,reference;tol,exact=tol < 1e-6)
    worst = (state=0.0,covariance=0.0,modeled=0.0)
    @test length(chunked) == length(reference)
    for (groups,expected) in zip(chunked,reference)
        @test length(groups) == length(expected)
        for (group,ref) in zip(groups,expected)
            @test group.windows == ref.windows
            for (fit,base) in zip(group.fits,ref.fits)
                @test fit.status === base.status
                @test fit.mask == base.mask
                @test fit.names == base.names
                @test exact ? fit.iterations == base.iterations : abs(fit.iterations-base.iterations) <= 1
                @test fit.prior_trace == base.prior_trace
                @test isequal(fit.nonlinear_prior_mean,base.nonlinear_prior_mean)
                @test isequal(fit.nonlinear_initial,base.nonlinear_initial)
                # Stalled fits sit at their solution too, so their states are compared.
                base.status in (:converged,:no_descent) || continue
                sd = sqrt.(diag(base.covariance))
                worst = (state=max(worst.state,maximum(abs,(fit.state-base.state)./sd)),
                         covariance=max(worst.covariance,maximum(abs,(fit.covariance-base.covariance)./(sd*sd'))),
                         modeled=max(worst.modeled,maximum(abs,(fit.modeled-base.modeled)[fit.mask])))
            end
        end
    end
    @test worst.state <= tol && worst.covariance <= tol
    return worst
end

"""
Float32 agreement, in posterior σ, of stacked and one-sounding fits. Trials
within the cost's resolution (128 ε relative) are accepted, so the two solves
may stop at different points of that plateau: 1.6 × 10⁻³ σ on these scenes.
"""
const STACKED_FLOAT32_TOL = 5e-3
function check_stacked_retrieval(backend; precision=Float64, tol=precision === Float32 ? STACKED_FLOAT32_TOL : 1e-8)
    recipe, scenes = stacked_scenes(;precision)
    reference = [single_sounding_fits(recipe,scene,backend) for scene in scenes]
    responses = IdDict{Any,Any}()
    stages = Dict{Symbol,Int}()
    measure(f,stage) = (stages[stage] = get(stages,stage,0) + 1; f())
    chunked = IStack.retrieve_chunk(recipe,scenes,backend;responses,measure)
    # One solve for the shared detector selection and one for the other selection.
    @test stages[:batch_solve] == 2
    @test isempty(chunked[4]) && isempty(reference[4])
    statuses = [only(only(r).fits).status for r in chunked[[1:3;5:end]]]
    @test count(==(:converged),statuses) == 6 && last(statuses) === :no_measurements
    worst = compare_stacked(chunked,reference;tol)
    # The writer receives the same concrete result types as the scene-by-scene retrieval.
    @test all(typeof(c) == typeof(r) for (c,r) in zip(chunked,IStack.retrieve_batch(recipe,scenes;backend)) if !isempty(r))
    @test eltype(only(only(chunked[1]).fits).state) === precision
    return worst
end

# Two independent optima of one sounding: within twice the Gauss–Newton step
# the stopping rule leaves, 2√(tol·s) posterior σ for s states.
first_guess_tolerance(recipe,fit) = 2sqrt(recipe.algorithm.tol*length(fit.names))

function compare_first_guess(fits,reference,recipe)
    worst = 0.0
    for (groups,expected) in zip(fits,reference), (group,ref) in zip(groups,expected), (fit,base) in zip(group.fits,ref.fits)
        @test fit.status === base.status && fit.accepted == base.accepted
        # Only the start moves: priors and bounds stay the recipe's.
        @test isequal(fit.nonlinear_prior_mean,base.nonlinear_prior_mean)
        @test isequal(fit.nonlinear_prior_sigma,base.nonlinear_prior_sigma)
        @test [t.lower for t in fit.prior_trace] == [t.lower for t in base.prior_trace]
        @test [t.upper for t in fit.prior_trace] == [t.upper for t in base.prior_trace]
        base.accepted || continue
        difference = maximum(abs,(fit.state-base.state)./sqrt.(diag(base.covariance)))
        @test difference <= first_guess_tolerance(recipe,base)
        worst = max(worst,difference)
    end
    return worst
end

"""
A previous-footprint first guess changes only where each fit starts. The first
chunk starts at the recipe value; later chunks start at the median of the
accepted fits before them, also after a jump of the carried value, and a chunk
without accepted fits keeps the carried value.
"""
function check_first_guess(backend; precision=Float64)
    recipe, scenes = stacked_scenes(;precision)
    carried, carried_scenes = stacked_scenes(;precision,first_guess=PreviousFootprintMedian())
    @test IStack.remembers_first_guess(carried) && !IStack.remembers_first_guess(recipe)
    @test isnothing(IStack.first_guess_memory(recipe))
    reference = IStack.retrieve_chunk(recipe,scenes,backend)
    memory = IStack.FirstGuessMemory()
    first = IStack.retrieve_chunk(carried,carried_scenes,backend;first_guess=memory)
    compare_stacked(first,reference;tol=precision === Float32 ? STACKED_FLOAT32_TOL : 1e-8)
    accepted = [fit for result in first for group in result for fit in group.fits if fit.accepted]
    shifts = sort!([fit.product_state[findfirst(==("shift"),fit.names)] for fit in accepted])
    # The six accepted fits are frames 1–6; the value carries the latest of them.
    @test length(shifts) == 6 && memory.values[("shift",1)] == (;value=(shifts[3]+shifts[4])/2,frame=6)
    @test !haskey(memory.values,("water",1))
    for start in (memory.values[("shift",1)].value, 12.0)
        memory.values[("shift",1)] = (;value=start,frame=6)
        fits = IStack.retrieve_chunk(carried,carried_scenes,backend;first_guess=memory)
        for result in fits, group in result, fit in group.fits
            @test fit.nonlinear_initial[1] == Float64(precision(start))
            @test fit.prior_trace[1].initial_source == "previous_footprint_median"
            @test fit.prior_trace[2].initial_source == "base"
        end
        compare_first_guess(fits,reference,carried)
    end
    # A start beyond a bound is clamped to it.
    memory.values[("shift",1)] = (;value=40.0,frame=6)
    clamped = IStack.retrieve_chunk(carried,carried_scenes[1:1],backend;first_guess=memory)
    @test only(only(clamped[1]).fits).nonlinear_initial[1] == 15.0
    # Only rejected fits: the carried value is held.
    held = copy(memory.values)
    IStack.retrieve_chunk(carried,carried_scenes[end:end],backend;first_guess=memory)
    @test memory.values == held
    @test IStack.median!([3.0,1.0,2.0]) == 2.0 && IStack.median!([4.0,1.0,3.0,2.0]) == 2.5
    # A fit at a bound does not seed the next soundings; an interior one does.
    pinned(value;frame=9,chi2=1.0) = (((;footprint=1,frame,fits=[(;accepted=true,chi2,names=["shift"],product_state=[value],
                                                                  prior_trace=[(;id="shift",lower=-15.0,upper=15.0)])]),),)
    IStack.remember_first_guess!(memory,carried,pinned(-15.0))
    @test memory.values == held
    IStack.remember_first_guess!(memory,carried,pinned(1.0))
    @test memory.values[("shift",1)] == (;value=1.0,frame=9)
    # A χ² ceiling keeps poor fits out; a frame gap expires the value.
    limited, _ = stacked_scenes(;precision,first_guess=PreviousFootprintMedian(max_frame_gap=2,accept_chi2=4.0))
    expiring = only(filter(s -> s.id == "shift",limited.states))
    bounded = IStack.FirstGuessMemory()
    IStack.remember_first_guess!(bounded,limited,pinned(1.0;chi2=5.0))
    @test isempty(bounded.values)
    IStack.remember_first_guess!(bounded,limited,pinned(1.0;chi2=3.0))
    @test bounded.values[("shift",1)] == (;value=1.0,frame=9)
    @test IStack.first_guess_value(expiring.first_guess,bounded,expiring,(;frame=11,footprint=1)) == 1.0
    @test isnothing(IStack.first_guess_value(expiring.first_guess,bounded,expiring,(;frame=12,footprint=1)))
    @test isnothing(IStack.first_guess_value(expiring.first_guess,bounded,expiring,(;frame=11,footprint=2)))
    # `retrieve` carries no memory: every state starts at its recipe value.
    alone = only(only(retrieve(carried,carried_scenes[1];backend)).fits)
    @test all(t -> t.initial_source == "base",alone.prior_trace)
    # Carried first guesses, like walking priors, fit each footprint in order.
    @test IStack.sequential_footprints(carried) && !IStack.sequential_footprints(recipe)
    return nothing
end

function check_first_guess_config()
    table(guess) = Dict("recipe_version"=>1, "states"=>Dict(
        "shift"=>Dict("kind"=>"shift","mean"=>0.0,"sigma"=>1.0,"lower"=>-3.,"upper"=>3.,"first_guess"=>guess)),
        "windows"=>Dict("a"=>Dict("range_nm"=>[758.,759.],"states"=>["shift"])))
    @test only(Recipe(table("previous_footprint_median")).states).first_guess === PreviousFootprintMedian()
    limited = Dict("kind"=>"previous_footprint_median","max_frame_gap"=>40,"accept_chi2"=>3.0)
    @test only(Recipe(table(limited)).states).first_guess === PreviousFootprintMedian(max_frame_gap=40,accept_chi2=3.0)
    @test occursin("max_frame_gap 40, accept_chi2 3.0",sprint(inspect,Recipe(table(limited))))
    @test_throws "max_frame_gap" Recipe(table(merge(limited,Dict("max_frame_gap"=>0))))
    @test_throws "max_frame_gap" Recipe(table(merge(limited,Dict("max_frame_gap"=>2.5))))
    @test_throws "unknown" Recipe(table(merge(limited,Dict("process_sigma"=>1.0))))
    @test_throws "max_frame_gap" Recipe(table(Dict("kind"=>"recipe","max_frame_gap"=>3)))
    # Only slowly drifting offsets carry a first guess.
    gas = table("previous_footprint_median")
    gas["states"]["shift"] = Dict("kind"=>"scale","species"=>"O2","unit"=>"1","mean"=>1.0,"sigma"=>0.2,
                                  "first_guess"=>"previous_footprint_median")
    @test_throws "takes shift, wavelength_calibration or solar_stretch states, not scale" Recipe(gas)
    @test IStack.carries_first_guess(Shift()) && IStack.carries_first_guess(SolarStretch())
    @test IStack.carries_first_guess(WavelengthCalibration(1)) && !IStack.carries_first_guess(RelativeSIF())
    @test only(Recipe(table("recipe")).states).first_guess === RecipeFirstGuess()
    @test occursin("first guess previous_footprint_median",sprint(inspect,Recipe(table("previous_footprint_median"))))
    @test_throws "first_guess" Recipe(table("previous_frame"))
    walking = table("previous_footprint_median")
    walking["states"]["shift"]["walk_sigma"] = 0.2
    @test_throws "previous_accepted" Recipe(walking)
    return nothing
end

function check_stacked_streaming(backend; precision=Float64)
    recipe, scenes = stacked_scenes(;precision)
    chunk = (; size=3, fit=part -> IStack.retrieve_chunk(recipe,part,backend))
    delivered = Any[]
    IStack.stream_chunks(push -> foreach(push,scenes),x -> push!(delivered,x),chunk)
    @test [first(d).sounding_id for d in delivered] == [s.sounding_id for s in scenes]
    # The same chunk composition reproduces each sounding exactly.
    expected = reduce(vcat,[IStack.retrieve_chunk(recipe,part,backend) for part in Iterators.partition(scenes,3)])
    for ((scene,results),reference) in zip(delivered,expected)
        @test isequal(results,reference)
    end
end

# Soundings with their own Met surface pressure, layer edges, humidity and
# geometry fit an effective O₂ reflecting boundary, surface SIF and a K I line.
function effective_surface_scenes(; precision=Float64)
    center, gaussian_hwhm = 770.108, 0.002
    λ = collect(769.6:0.001:770.3)
    detector = λ[30:8:end-30]
    R = [exp(-0.5*((w-d)/0.012)^2) for d in detector, w in λ]
    R ./= sum(R;dims=2)
    solar_shape(x) = 1 - 0.25*exp(-((x-769.94)/0.022)^2)
    receding, c = 2275.,299792458.
    solar_factor = 1+receding/c
    solar_grid = collect(769.53:0.0001:770.37) ./ solar_factor
    pressure_grid = [100., 450., 800., 1000., 1200.]
    T_grid = repeat([220., 310.],1,length(pressure_grid))
    σ(w,p,t) = 1.5e-25*((0.3+p/1400)*exp(-((w-769.80)/0.040)^2) + (0.5+t/500)*exp(-((w-center)/0.085)^2))
    # One table node beyond each end of the window, read by the default Catmull–Rom lookup.
    λtable = [2λ[1]-λ[2]; λ; 2λ[end]-λ[end-1]]
    lookup = [σ(λtable[k],p,t) for k in reverse(eachindex(λtable)), _ in (0.,), t in T_grid[:,1], p in pressure_grid]
    atlas = IStack.AA.AbscoLUT(IStack.AA.resolve_molecule("O2"),-1,reverse(1e7 ./ λtable),pressure_grid,
                               T_grid,[0.0],lookup;architecture=IStack.AA.CPU())
    p_state = State(:pressure,ReflectorPressure(EffectiveOxygenPath());lower=100.,step=1.,
        prior=GaussianPrior(SceneField("prior_mean/pressure"),Specified(300.0)))
    width = State(:width,PotassiumWidth();prior=Uninformative(10.0),lower=1.,upper=60.,step=0.1)
    velocity = State(:velocity,ResidualSolarVelocity();prior=Uninformative(0.),lower=-4000.,upper=4000.)
    line = PotassiumLine(center,gaussian_hwhm,0.015,SurfaceSIF(),false)
    w = Window(:red;range_nm=extrema(λ),reference_nm=771.,continuum_degree=0,
        emission=SurfaceSIF(),states=(:pressure,:width,:velocity),fixed_gases=("O2",),potassium=line)
    tol = precision === Float32 ? 1e-5 : 1e-8
    recipe = RetrievalModel((w,p_state,width,velocity);spectroscopy=Dict("O2"=>atlas),
        algorithm=OE.SafeguardedGaussNewton(max_iter=40,tol=tol))
    scenes = map(1:3) do k
        met = 980. + 15k
        upper = p_state.kind.policy.maximum_pressure_factor * met
        q = [0.001,0.010+0.002k]
        sun, view = 1.25 + 0.1k, 1.05 + 0.03k
        detector_noise = fill(5e-5,length(detector))
        k == 2 && (detector_noise[5:7] .= Inf)
        input = Dict("wavelength_nm"=>λ,"detector_nm"=>detector,"response"=>R,"solar"=>solar_shape.(solar_grid),
            "solar_wavelength_nm"=>solar_grid,"pressure_hpa"=>[450.,800.],"temperature_k"=>[254.,281.],
            "pressure_edges_hpa"=>[200.,600.,met],"dry_air_column"=>[1e24,1.4e24] .* (1 .- q),
            "prior_vmr/O2"=>fill(0.2095,2),"incident_airmass"=>sun,"viewing_airmass"=>view,
            "surface_pressure_hpa"=>met,"near_surface_specific_humidity"=>last(q),
            "prior_upper/pressure"=>upper,"prior_mean/pressure"=>met,"noise_sigma"=>detector_noise)
        scene = prepare(recipe,Dict("red"=>merge(input,Dict("radiance"=>zeros(length(detector)))));precision)
        truth = [0.92-0.01k,0.018+0.002k,0.0015]
        modeled = simulate(scene,truth,[met-200+150k,17.0+k,receding-30k])
        noisy = modeled .+ 5e-5 .* sin.(1.7 .* eachindex(modeled) .+ k)
        prepare(recipe,Dict("red"=>merge(input,Dict("radiance"=>noisy)));precision,frame=k,footprint=2,sounding_id=10+k)
    end
    return recipe, IStack.SpectralScene[scenes...]
end

# Reflecting boundary, surface emission path, potassium width and solar velocity
# use the stacked layer, edge and surface-depth arrays.
function check_stacked_reflector(backend; precision=Float64, tol=1e-8)
    recipe, scenes = effective_surface_scenes(;precision)
    reference = [single_sounding_fits(recipe,scene,backend) for scene in scenes]
    chunked = IStack.retrieve_chunk(recipe,scenes,backend)
    return compare_stacked(chunked,reference;tol)
end


# Concrete inputs for the inference checks of one stacked solve.
function stacked_fit_inputs(; precision=Float64)
    recipe, scenes = stacked_scenes(;precision)
    ready = [scenes[k] for k in (1,2,3,6)]
    groups = [only(s.groups) for s in ready]
    inputs = [IStack.group_inputs(g,s,IStack.walk_history(precision);acceptance=IStack.DEFAULT_FIT_ACCEPTANCE) for (g,s) in zip(groups,ready)]
    return groups, inputs, recipe.algorithm
end

# Groups that the CPU fits with the dense per-sounding solver stay scene by
# scene, so a batch size above one reproduces batch size one exactly.
function check_stacked_cpu_solver_choice(; precision=Float64)
    recipe, scenes = stacked_scenes(;precision,solver=OE.GaussNewton)
    group = only(scenes[1].groups)
    args = IStack.group_inputs(group,scenes[1],IStack.walk_history(precision);acceptance=IStack.DEFAULT_FIT_ACCEPTANCE)
    @test !IStack.uses_batch_solver(group,args,recipe.algorithm,CPU())
    @test IStack.uses_batch_solver(group,args,recipe.algorithm,NVIDIA())
    stages = Dict{Symbol,Int}()
    measure(f,stage) = (stages[stage] = get(stages,stage,0) + 1; f())
    chunked = IStack.retrieve_chunk(recipe,scenes,CPU();measure,batch_size=4,precision)
    @test !haskey(stages,:batch_solve)
    @test isequal(chunked,IStack.retrieve_batch(recipe,scenes;backend=CPU()))
end

# A bucket larger than the batch size is split into several solves.
function check_stacked_batch_size(backend; precision=Float64)
    recipe, scenes = stacked_scenes(;precision)
    stages = Dict{Symbol,Int}()
    measure(f,stage) = (stages[stage] = get(stages,stage,0) + 1; f())
    IStack.retrieve_chunk(recipe,scenes,backend;measure,batch_size=2,precision)
    # Six soundings share one detector selection (three solves), one uses another.
    @test stages[:batch_solve] == 4
end

struct FitFailure <: Exception end

# A failing fit or reader surfaces promptly and leaves queued groups unfitted.
function check_stream_failures(; precision=Float64)
    recipe, scenes = stacked_scenes(;precision)
    scene = scenes[1]
    pushes = Ref(0)
    failing = (; size=1, fit=_ -> throw(FitFailure()))
    reader(push) = for _ in 1:1000
        pushes[] += 1
        push(scene)
    end
    @test_throws Exception IStack.stream_chunks(reader,identity,failing)
    @test pushes[] < 1000
    fitted = Threads.Atomic{Int}(0)
    started = Base.Event()
    slow = (; size=1, fit=function (part)
        Threads.atomic_add!(fitted,1)
        notify(started)
        sleep(IStack.CHUNK_QUEUE_DEPTH*0.05)
        return [() for _ in part]
    end)
    function broken_reader(push)
        for _ in 1:IStack.CHUNK_QUEUE_DEPTH
            push(scene)
        end
        wait(started)
        throw(ArgumentError("reader failed"))
    end
    @test_throws ArgumentError IStack.stream_chunks(broken_reader,identity,slow)
    @test fitted[] < IStack.CHUNK_QUEUE_DEPTH
end

# The run TOML key reaches the typed run settings and rejects invalid sizes.
function check_sounding_batch_toml()
    example = joinpath(@__DIR__,"..","examples","spectroscopy")
    mktempdir() do dir
        function run_with(value)
            path = joinpath(dir,"run.toml")
            write(path,"""
                run_version = 1
                recipe = "$(escape_string(joinpath(example,"recipe.toml")))"
                scene = "$(escape_string(joinpath(example,"two_layers.h5")))"
                output = "result.h5"
                backend = "cpu"
                $(isnothing(value) ? "" : "sounding_batch_size = $value")
                """)
            read_run(path)
        end
        @test run_with(nothing).sounding_batch_size == IStack.CPU_SOUNDING_BATCH_SIZE
        @test run_with(64).sounding_batch_size == 64
        for bad in (0,2.5,true,-3)
            @test_throws ArgumentError run_with(bad)
        end
    end
end

@testset "Previous-footprint first guess" begin
    check_first_guess_config()
end

@testset "Fallbacks around stacked soundings" begin
    check_stacked_cpu_solver_choice()
    check_stacked_batch_size(CPU())
    check_stream_failures()
    check_sounding_batch_toml()
    recipe, scenes = stacked_scenes()
    @test all(s -> IStack.stackable_scene(recipe,s),scenes[[1:3;5:end]])
    @test !IStack.stackable_scene(recipe,scenes[4])
    walking = RetrievalModel((recipe.windows...,
        State(:shift,Shift();prior=Uninformative(-4.),lower=-15.,upper=15.,step=0.025,
              sequence=PreviousAccepted(0.3,10.0)),recipe.states[2]); algorithm=recipe.algorithm)
    @test_throws "acquisition order" IStack.retrieve_chunk(walking,scenes,CPU())
    @test IStack.effective_sounding_batch_size((;recipe=walking,sounding_batch_size=64)) == 1
    @test IStack.effective_sounding_batch_size((;recipe,sounding_batch_size=64)) == 64
    @test IStack.default_sounding_batch_size(CPU()) == IStack.CPU_SOUNDING_BATCH_SIZE
    @test IStack.default_sounding_batch_size(NVIDIA()) == IStack.NVIDIA_SOUNDING_BATCH_SIZE
end
