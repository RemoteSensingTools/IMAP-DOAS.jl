using IMAPDOAS, LinearAlgebra, Test
import OptimalEstimationRetrievals as OE
const IStack = IMAPDOAS
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures
# JET is in the test environment, not in examples/cuda, whose CUDA suites reuse these checks.
Base.find_package("JET") === nothing || @eval import JET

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
    # A fitting task's reused staging, over chunks of falling then rising size, gives the bits of new
    # staging. Without staging the design holds other array types, for which the compiler may order
    # sums differently: those fits agree to rounding.
    staging = IStack.ChunkStaging(backend)
    for part in (scenes,scenes[1:3],scenes)
        reused = IStack.retrieve_chunk(recipe,part,backend;staging)
        @test isequal(reused,IStack.retrieve_chunk(recipe,part,backend;staging=IStack.ChunkStaging(backend)))
        compare_stacked(reused,chunked[eachindex(part)];tol)
    end
    IStack.release!(staging)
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
    # A carried value far from the median of these fits (a jump) still reaches the same optima.
    start = 12.0
    memory.values[("shift",1)] = (;value=start,frame=6)
    fits = IStack.retrieve_chunk(carried,carried_scenes,backend;first_guess=memory)
    for result in fits, group in result, fit in group.fits
        @test fit.nonlinear_initial[1] == Float64(precision(start))
        @test fit.prior_trace[1].initial_source == "previous_footprint_median"
        @test fit.prior_trace[2].initial_source == "base"
    end
    compare_first_guess(fits,reference,carried)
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

"""
A fit that ends without descent is accepted by its remaining step √d² in posterior σ, not by the
solver's d²: steps just inside and just outside `DEFAULT_DECREMENT_BOUND`.
"""
function check_stalled_acceptance()
    groups, inputs, alg = stacked_fit_inputs()
    fit = only(first(IStack.stacked_fit(groups,inputs,alg,CPU(),IdDict{Any,Any}();jacobian=AnalyticJacobian())))
    for (step,accepted) in ((0.9IStack.DEFAULT_DECREMENT_BOUND,true),(1.1IStack.DEFAULT_DECREMENT_BOUND,false))
        stalled = IStack.solver_outcome(OE.BatchNoDescent,3,OE.StopNone,step^2)
        r = IStack.result(first(groups),first(inputs),1,fit.state,fit.covariance,fit.averaging_kernel,fit.modeled,stalled)
        @test r.newton_decrement ≈ step && r.accepted == accepted
    end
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
                output = "result.nc"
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

# A stacked solve of the scenes' ready soundings infers a concrete result and
# passes JET. Defined only where the test environment loads JET (not in
# examples/cuda, whose CUDA suites include this file).
isdefined(@__MODULE__, :JET) && @eval function check_stacked_inference(; precision=Float64)
    groups,inputs,alg = stacked_fit_inputs(;precision)
    responses = IdDict{Any,Any}()
    fits = @inferred IMAPDOAS.stacked_fit(groups,inputs,alg,CPU(),responses;jacobian=AnalyticJacobian())
    @test eltype(eltype(fits)) |> isconcretetype
    JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false IMAPDOAS.stacked_fit(groups,inputs,alg,CPU(),responses;jacobian=AnalyticJacobian())
end

@testset "Independent soundings in one batched solve" begin
    check_stacked_retrieval(CPU())
    check_stacked_streaming(CPU())
    check_stacked_inference()
    check_stalled_acceptance()
    check_first_guess(CPU())
    check_stacked_reflector(CPU())
    # The production precision against one-sounding solves.
    check_stacked_retrieval(CPU();precision=Float32)
    # Float32 repeats; the CUDA Float32 suite runs the same checks on the device.
    extended_tests() do
        check_stacked_streaming(CPU();precision=Float32)
        check_stacked_inference(;precision=Float32)
        check_first_guess(CPU();precision=Float32)
    end
end
