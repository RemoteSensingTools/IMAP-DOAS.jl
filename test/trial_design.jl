# Line-search trial designs on the CPU. During a backtracking line search the
# batched solver calls `OE.batch_trial_design!(design!, D, θ, trial)`, where
# `trial = (; status, accepted)` marks the soundings that still need a model.
# A response operator may skip the others (the CUDA footprint kernel does);
# the CPU operators evaluate every sounding. The trial path does not depend on
# the state kinds, so two fixtures cover it: two windows (log radiance after
# the ILS with an affine offset, radiance before it), and two soundings.
using IMAPDOAS, Test
import OptimalEstimationRetrievals as OE
const IJac = IMAPDOAS
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

const TRIAL_DESIGN_CASES = (
    "two windows, log radiance and an affine offset" => (T -> mixed_fit_scene(;precision=T)[1:2]),
    "two soundings" => (T -> ((;recipe,scene) = profile_mode_problem(;precision=T); (recipe,scene))),
)

"""
Response operator that records the trial it was given, then convolves like the
wrapped operator. It shows that the trial of the solver reaches
`convolve_response!` of every `WindowDesign` in the group.
"""
struct TrialRecordingResponse{R}
    response::R
    trials::Vector{Any}
    source_counts::Vector{Int}
end
function IJac.convolve_response!(out,R::TrialRecordingResponse,spectra,trial,nsources)
    push!(R.trials,trial)
    push!(R.source_counts,nsources)
    return IJac.convolve_response!(out,R.response,spectra)
end

"""The window design with its response operator replaced by `response`; every other field is kept by name."""
function with_response(design::IJac.WindowDesign,response)
    fields = map(fieldnames(typeof(design))) do name
        name === :arrays ? merge(design.arrays,(; response)) : getfield(design,name)
    end
    return IJac.WindowDesign(fields...)
end

"""A line-search trial in which sounding `b` is active and unaccepted only where `evaluated[b]`."""
function line_search_trial(evaluated)
    status = [e ? OE.BatchActive : OE.BatchConverged for e in evaluated]
    return (; status, accepted=fill(false,length(evaluated)))
end

function check_trial_designs(precisions=(Float64,))
    # The solver's hook is specialized for the group design, not left at the solver's default.
    design_type = IJac.GroupDesign
    @test which(OE.batch_trial_design!,Tuple{design_type,Array{Float64,3},Matrix{Float64},NamedTuple}).module === IMAPDOAS
    for (name,make) in TRIAL_DESIGN_CASES, T in precisions
        _, scene = make(T)
        for group in scene.groups
            args = IJac.group_inputs(group,scene,IJac.walk_history(T);acceptance=IJac.DEFAULT_FIT_ACCEPTANCE)
            ids = String[s.id for s in args.states]
            affine = any(IJac.requires_affine,group)
            n, p, b = size(args.y,1), length(args.linear), size(args.y,2)
            θ = T.(clamp.(args.initial .+ STATE_OFFSET_FRACTION .* args.steps,args.lo,args.hi))
            designs = IJac.window_designs(group,ids,CPU(),1:b)
            design! = IJac.group_design(designs,group,CPU();affine_offset=affine)
            full = copy(design!(zeros(T,n,p+affine,b),θ))
            @test all(isfinite,full)

            # No sounding, every sounding, or only the first still in the line search.
            for evaluated in (falses(b),trues(b),(1:b) .== 1)
                trial = line_search_trial(evaluated)
                D = fill(T(NaN),n,p+affine,b)
                @test OE.batch_trial_design!(design!,D,θ,trial) === D
                # The CPU response has no trial method: every sounding is evaluated, bit for bit.
                @test isequal(D,full)
                @test isequal(IJac.write_group_design!(fill(T(NaN),n,p+affine,b),design!,θ,trial),full)
            end

            # The trial reaches the response of each window, with the number of fine-grid
            # source columns per sounding; a forward evaluation passes no trial.
            trials, counts = Any[], Int[]
            recording = map(d -> with_response(d,TrialRecordingResponse(d.arrays.response,trials,counts)),designs)
            recorded! = IJac.group_design(recording,group,CPU();affine_offset=affine)
            trial = line_search_trial((1:b) .== 1)
            @test isequal(OE.batch_trial_design!(recorded!,fill(T(NaN),n,p+affine,b),θ,trial),full)
            @test length(trials) == length(designs) && all(t -> t === trial,trials)
            @test counts == [size(d.work.fine,2) for d in designs]
            empty!(trials)
            @test isequal(recorded!(fill(T(NaN),n,p+affine,b),θ),full)
            @test trials == fill(nothing,length(designs))
            for (window,recorded) in zip(designs,recording)
                @test isequal(IJac.trial_window_basis!(recorded,θ,trial),window(θ))
            end
        end
    end
    # A design that is not a `WindowDesign` (a transport window) is evaluated in full.
    evaluations = Ref(0)
    callable = θ -> (evaluations[] += 1; θ .+ 1)
    @test IJac.trial_window_basis!(callable,[1.0 2.0],line_search_trial(falses(2))) == [2.0 3.0]
    @test evaluations[] == 1
end

@testset "Line-search trial designs on the CPU" begin
    check_trial_designs()
    extended_tests(() -> check_trial_designs((Float32,)))
end
