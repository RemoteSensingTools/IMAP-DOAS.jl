# Independent soundings fitted by one batched MAP solve.
#
# A native OCO scene holds one sounding with its own atmosphere, geometry,
# solar Doppler shift, priors and bounds. Soundings whose window groups have the
# same state layout and detector sampling (fine grid, detector centers and IDs,
# instrument response and emission shape) can share one design. The solve then
# evaluates every sounding's forward model and normal equations together while
# each keeps its own products. Masked detectors remain per sounding through
# nonfinite noise, which the batched solver excludes for that sounding only.

# One device copy of each read-only footprint response serves every batch.
# Editable scene responses are uploaded with the batch that uses them.
shared_response!(cache,backend,w) = shared_response!(cache,backend,w,w.response)
shared_response!(cache,backend,w,R) = design_response(backend,w)
shared_response!(cache,backend,w,R::CachedNativeResponse) = get!(() -> design_response(backend,w),cache,(backend,R))
# Concurrent fitting tasks share one locked cache, so each response is built once.
shared_response!(cache::Base.Lockable,backend,w,R::CachedNativeResponse) = @lock cache shared_response!(cache[],backend,w,R)

same_response(a,b) = a === b || a == b
# The native reader caches one read-only response per footprint and window.
# Distinct cached objects therefore belong to different detector samplings.
same_response(a::CachedNativeResponse,b::CachedNativeResponse) = a === b

# Detector sampling that a stacked design takes from its first sounding.
function shares_sampling(a,b)
    a.center_nm == b.center_nm && a.λ == b.λ && a.detector_offset_nm == b.detector_offset_nm && a.detector_ids == b.detector_ids &&
        a.detector_nm == b.detector_nm && a.emission_shape == b.emission_shape && a.emission_wavelength_nm == b.emission_wavelength_nm &&
        same_response(a.response,b.response)
end
shares_sampling(a::Tuple,b::Tuple) = all(map(shares_sampling,a,b))

# A transport model joins stacked fits by adding a `stackable` method and a
# matching `stacked_window_design` method (see `src/forward_model/window_design.jl`).
stackable(transport) = false
stackable(::NonScattering) = true

# Walking priors, screening templates, transport without a stacked design and
# scenes with several spectra per window keep the scene-by-scene retrieval.
stackable_window(w) = stackable(w.transport) && size(w.y,2) == 1 && !hasproperty(w,:potassium_template)
stackable_scene(recipe,scene) = false
stackable_scene(recipe,scene::SpectralScene{<:PreparedWindowGroups}) =
    !isempty(scene.groups) && !screened_groups(recipe,scene.groups) &&
    all(g -> g isa Tuple && all(stackable_window,g),scene.groups.windows)

# Group types fix the physical model choices; dimensions fix the array shapes.
stack_key(group,args) = (typeof(group),args.linear,String[s.id for s in args.states],
    map(w -> (w.window.id,length(w.λ),length(w.detector_offset_nm),length(w.states),length(w.reflector_edges_hpa)),group))

"""
Concatenate per-sounding solver inputs. Priors, bounds, initial values and
measurements stay per sounding; the state layout and step sizes must agree.
"""
function stacked_inputs(inputs::AbstractVector)
    reference = first(inputs)
    ids = String[s.id for s in reference.states]
    for a in inputs
        a.linear == reference.linear && a.steps == reference.steps && a.acceptance == reference.acceptance && isempty(a.walks) &&
            size(a.y,2) == 1 && String[s.id for s in a.states] == ids ||
            throw(ArgumentError("stacked soundings require one state layout without walking priors"))
    end
    root = isnothing(reference.prior_root) ? nothing : stack_prior_root([a.prior_root for a in inputs])
    return (; reference.linear, reference.states, μ=reduce(hcat,[a.μ for a in inputs]), σ=reduce(hcat,[a.σ for a in inputs]),
              lo=reduce(hcat,[a.lo for a in inputs]), hi=reduce(hcat,[a.hi for a in inputs]),
              initial=reduce(hcat,[a.initial for a in inputs]), reference.steps, reference.acceptance, prior_root=root,
              y=reduce(hcat,[a.y for a in inputs]), noise=reduce(hcat,[a.noise for a in inputs]))
end

function stack_prior_root(roots::AbstractVector{<:AbstractArray{T,3}}) where T
    q = size(first(roots),1)
    out = similar(first(roots),q,q,length(roots))
    for (k,root) in pairs(roots)
        size(root) == (q,q,1) || throw(DimensionMismatch("stacked prior roots require one sounding each"))
        out[:,:,k] .= view(root,:,:,1)
    end
    return out
end

"""
    stacked_fit(groups, inputs, alg, backend, responses; jacobian, staging=nothing)

Fit one window group from each of several independently prepared soundings
with a single batched solve. `staging` is the calling task's `ChunkStaging`,
whose host batches the design reuses, or `nothing`. `groups[k]` and `inputs[k]` are the prepared
windows and `group_inputs` of sounding `k`; each returned element is
that sounding's vector of fits, exactly as `fit_group` returns it.
"""
function stacked_fit(groups::AbstractVector{G},inputs::AbstractVector,alg,backend,responses;
                     measure=unmeasured,jacobian::NonlinearJacobian,staging=nothing) where {G<:Tuple}
    group = first(groups)
    args = stacked_inputs(inputs)
    ids = String[s.id for s in args.states]
    affine = any(requires_affine,group)
    design!, nonlinear = measure(:batch_design) do
        designs = ntuple(Val(fieldcount(G))) do i
            stacked_window_design([g[i] for g in groups],ids,backend,shared_response!(responses,backend,group[i]);
                                  staged=window_staging(staging,group[i].window.id,eltype(group[i].λ)))
        end
        group_design(designs,group,backend;affine_offset=affine),
        group_nonlinear_jacobian(jacobian,designs,group,ids,backend;affine_offset=affine)
    end
    sol = measure(() -> batch_solve(design!,group,args,alg,backend,affine;jacobian=nonlinear),:batch_solve)
    return measure(() -> stacked_results(groups,inputs,sol),:batch_results)
end

function stacked_results(groups,inputs,sol)
    T = eltype(first(inputs).y)
    state = host_array(sol.state)::Matrix{T}
    covariance = host_array(sol.covariance)::Array{T,3}
    kernel = host_array(sol.averaging_kernel)::Array{T,3}
    fitted = host_array(sol.fitted)::Matrix{T}
    outcomes = host_array(sol.status)::Vector{OE.BatchFitStatus}
    iterations = host_array(sol.iterations)::Vector{Int32}
    criteria = host_array(sol.criterion)::Vector{OE.BatchStopCriterion}
    decrements = host_array(sol.decrement)::Vector{T}
    return map(eachindex(groups,inputs)) do k
        [result(groups[k],inputs[k],1,state[:,k],covariance[:,:,k],kernel[:,:,k],fitted[:,k],
                solver_outcome(outcomes[k],iterations[k],criteria[k],decrements[k]))]
    end
end

map_indexed_groups(f,groups) = map(f,groups,eachindex(groups))
function map_indexed_groups(f,groups::PreparedWindowGroups)
    results = map(f,groups.windows,ntuple(identity,length(groups.windows)))
    return collect(Union{map(typeof,results)...},results)
end

struct StackEntry{G,A}
    scene::Int
    group::Int
    windows::G
    inputs::A
end

# Groups that `fit_group` would give to the dense CPU solver keep that solver,
# so a chunked run fits each scene exactly as a run with batch size one does.
function collect_stack_entries!(buckets,scene,s,alg,backend,acceptance::FitAcceptance;first_guess=nothing)
    history = walk_history(eltype(first(first(scene.groups)).y))
    windows = scene.groups.windows
    entries = map(windows,ntuple(identity,length(windows))) do group,g
        StackEntry(s,g,group,group_inputs(group,scene,history;acceptance,first_guess))
    end
    all(e -> uses_batch_solver(e.windows,e.inputs,alg,backend),entries) || return false
    for entry in entries
        push!(get!(() -> StackEntry[],buckets,stack_key(entry.windows,entry.inputs)),entry)
    end
    return true
end

# Partition one layout by detector sampling, usually one batch per footprint.
# Each solve holds at most `batch_size` soundings.
function fit_stack_bucket!(fits,entries::AbstractVector{E},alg,backend,responses,measure,batch_size;
                           jacobian::NonlinearJacobian,staging=nothing) where E
    samplings = Vector{Vector{E}}()
    for entry in entries
        i = findfirst(batch -> shares_sampling(first(batch).windows,entry.windows),samplings)
        isnothing(i) ? push!(samplings,E[entry]) : push!(samplings[i],entry)
    end
    for sampling in samplings, batch in Iterators.partition(sampling,batch_size)
        results = stacked_fit([e.windows for e in batch],[e.inputs for e in batch],alg,backend,responses;measure,jacobian,staging)
        for (entry,fit) in zip(batch,results)
            fits[(entry.scene,entry.group)] = fit
        end
    end
    return nothing
end

"""
    retrieve_chunk(recipe, scenes, backend; responses=Base.Lockable(IdDict()), measure, batch_size, precision, first_guess, staging)

Retrieve independently prepared scenes and return their results in input
order, as `retrieve_scene` would. Window groups with the same state
layout and detector sampling are fitted by one batched solve per layout and
sampling, for example per OCO footprint. Rejected scenes, screened potassium
windows, prepared transport and multi-spectrum scenes are retrieved one scene
at a time, as are groups that `fit_group` gives to the dense CPU solver.
Windows that deferred their layer spectroscopy (`BatchedLayerOptics`) evaluate
it in the stacked design, or for one sounding before a scene-by-scene fit.
Walking priors require acquisition order and are rejected here. One solve holds
at most `batch_size` soundings. `responses` keeps device copies of read-only
native responses between chunks, locked for concurrent fitting tasks. `precision` types the history passed to
scene-by-scene fits. `first_guess` carries the initial values of
[`PreviousFootprintMedian`](@ref) states: every scene of the chunk starts
from the values of earlier chunks, which this chunk's accepted fits then
replace. `staging` is the calling task's `ChunkStaging` (`chunk_staging`),
whose host batches every stacked design of the chunk reuses, or `nothing`.
Stage timers: `:batch_inputs`, `:batch_design`,
`:batch_solve` and `:batch_results` for stacked fits, `:retrieval` for each
scene fitted alone. They do not nest.
"""
function retrieve_chunk(recipe,scenes::AbstractVector,backend;responses=Base.Lockable(IdDict{Any,Any}()),measure=unmeasured,
                        batch_size::Int=max(1,length(scenes)),precision::Type{<:AbstractFloat}=Float64,
                        first_guess::Union{Nothing,FirstGuessMemory}=nothing,staging=nothing)
    has_walking_states(recipe) &&
        throw(ArgumentError("walking priors are fitted one sounding at a time in acquisition order"))
    check_prepared_with(recipe,scenes)
    results = Vector{Any}(undef,length(scenes))
    buckets = Dict{Any,Vector{StackEntry}}()
    stacked = falses(length(scenes))
    measure(:batch_inputs) do
        for (s,scene) in pairs(scenes)
            stacked[s] = stackable_scene(recipe,scene) &&
                         collect_stack_entries!(buckets,scene,s,recipe.algorithm,backend,recipe.acceptance;first_guess)
        end
    end
    fits = Dict{Tuple{Int,Int},Any}()
    for entries in values(buckets)
        fit_stack_bucket!(fits,identity.(entries),recipe.algorithm,backend,responses,measure,batch_size;
                          jacobian=nonlinear_jacobian(recipe),staging)
    end
    for (s,scene) in pairs(scenes)
        results[s] = if stacked[s]
            map_indexed_groups(scene.groups) do group,g
                (;windows=[w.window.id for w in group], frame=scene.frame,footprint=scene.footprint,
                  sounding_id=scene.sounding_id,fits=fits[(s,g)])
            end
        else
            measure(() -> retrieve_scene(recipe,scene,backend,walk_history(precision);first_guess),:retrieval)
        end
    end
    # Every scene of the chunk started from the values carried into it.
    remember_first_guess!(first_guess,recipe,results)
    return results
end

"""
Results written on the calling task for each prepared scene that enters a
chunk stream. Writing more than one keeps the queue of fitted results short
while the writes stay interleaved with the preparation of later scenes.
"""
const CHUNK_WRITES_PER_SCENE = 2

"""
Full sounding groups that may wait for the fitting tasks. Eight holds one group
per OCO footprint, so footprints that fill together do not stall preparation.
When fitting falls further behind, adding a group blocks the preparing task.
"""
const CHUNK_QUEUE_DEPTH = 8

"""
Fitting tasks of a chunk stream whose chunks are independent. While one task
assembles a design on the host, the others keep the device busy. Results are
stored by sequence number, so the delivery order does not depend on which
task fits a chunk. Three fit an OCO-2 orbit faster than two on one L40S
(docs/src/performance.md).
"""
const CHUNK_FITTERS = 3

"""Fitting tasks of a chunk stream whose chunks depend on earlier chunks, or that names none: one, in chunk order."""
const SEQUENTIAL_CHUNK_FITTERS = 1

"""
    chunk_fitters(first_guess)

Fitting tasks for a run's chunks: `CHUNK_FITTERS` when the chunks are
independent, one when a [`FirstGuessMemory`](@ref) carries values from each
chunk to the next.
"""
chunk_fitters(::Nothing) = CHUNK_FITTERS
chunk_fitters(::FirstGuessMemory) = SEQUENTIAL_CHUNK_FITTERS

"""
Scenes likely to share detector sampling and therefore one batched solve. An
OCO footprint fixes the ILS, detector wavelengths and pixel selection, so its
frames accumulate together. Prepared files without footprints form one group.
"""
batch_group(scene::SpectralScene) = scene.footprint

const SequencedScenes = Vector{Tuple{Int,SpectralScene}}

"""
    ChunkStream(deliver, chunk)

Accumulate prepared scenes by `batch_group` and fit each group once it
holds `chunk.size` scenes, with `chunk.fit(scenes)` on `chunk.fitters`
fitting tasks (one when `chunk` names none). With `chunk.staging`, each
fitting task creates its own staging once (`chunk.staging()`) and calls
`chunk.fit(scenes, staging)`. A fitting task first passes the
group through `chunk.screen` when the chunk names one
(`screen_deferred_scenes`): it may replace scenes by rejected ones, and the
replacements are fitted and delivered. The caller keeps preparing
scenes meanwhile. `deliver((scene, results))` runs on
the calling task in acquisition order, so output writers need not be thread
safe. Call `finish!` after the last scene.
"""
mutable struct ChunkStream{F,C}
    deliver::F
    chunk::C
    groups::Dict{Int,SequencedScenes}
    jobs::Channel{SequencedScenes}
    fitters::Vector{Task}
    completed::Dict{Int,Any}
    guard::ReentrantLock
    cancelled::Threads.Atomic{Bool}
    pushed::Int
    written::Int
end

# The bounded queue is bound to the fitting tasks: a failed fit closes it, so
# the preparing task's next `put!` raises instead of waiting. The fitting tasks
# never wait on the caller, which therefore cannot deadlock by pushing.
function ChunkStream(deliver,chunk)
    jobs = Channel{SequencedScenes}(CHUNK_QUEUE_DEPTH)
    completed = Dict{Int,Any}()
    guard = ReentrantLock()
    cancelled = Threads.Atomic{Bool}(false)
    fitters = [Threads.@spawn fit_jobs!($completed,$guard,$cancelled,$jobs,$(chunk.fit),$(get(chunk,:screen,identity)),
                                        $(get(chunk,:staging,Returns(nothing))))
               for _ in 1:get(chunk,:fitters,SEQUENTIAL_CHUNK_FITTERS)]
    foreach(fitter -> bind(jobs,fitter),fitters)
    return ChunkStream(deliver,chunk,Dict{Int,SequencedScenes}(),jobs,fitters,completed,guard,cancelled,0,0)
end

# Each task takes the next queued group, screens it and stores its results by
# sequence number. After cancellation the remaining queued groups are dropped unfitted.
# `new_staging()` creates the task's own reused host batches (`chunk.staging`), whose
# backend vectors the task frees when it ends.
function fit_jobs!(completed,guard,cancelled,jobs,fit,screen,new_staging)
    staging = new_staging()
    try
        for job in jobs
            cancelled[] && break
            scenes = screen(SpectralScene[last(entry) for entry in job])
            length(scenes) == length(job) || throw(DimensionMismatch("a chunk screen must return one scene per scene"))
            results = fit_chunk(fit,scenes,staging)
            lock(guard) do
                for ((sequence,_),scene,result) in zip(job,scenes,results)
                    completed[sequence] = (scene,result)
                end
            end
        end
    finally
        release!(staging)
    end
    return nothing
end

# A chunk fit receives the fitting task's staging when the chunk names one.
fit_chunk(fit,scenes,::Nothing) = fit(scenes)
fit_chunk(fit,scenes,staging) = fit(scenes,staging)

function write_ready!(stream::ChunkStream,limit)
    # A failed fit must not leave the caller preparing scenes indefinitely.
    for fitter in stream.fitters
        istaskfailed(fitter) && wait(fitter)
    end
    for _ in 1:limit
        item = lock(stream.guard) do
            pop!(stream.completed,stream.written+1,nothing)
        end
        isnothing(item) && break
        stream.written += 1
        stream.deliver(item)
    end
    return stream
end

function Base.push!(stream::ChunkStream,scene::SpectralScene)
    stream.pushed += 1
    group = get!(() -> SequencedScenes(),stream.groups,batch_group(scene))
    push!(group,(stream.pushed,scene))
    if length(group) >= stream.chunk.size
        put!(stream.jobs,group)
        delete!(stream.groups,batch_group(scene))
    end
    write_ready!(stream,CHUNK_WRITES_PER_SCENE)
    return stream
end

"""Fit the remaining scenes and deliver every result in order."""
function finish!(stream::ChunkStream)
    for group in sort!(collect(values(stream.groups));by=g -> first(first(g)))
        put!(stream.jobs,group)
    end
    empty!(stream.groups)
    close(stream.jobs)
    foreach(wait,stream.fitters)
    write_ready!(stream,stream.pushed-stream.written)
    stream.written == stream.pushed || error("chunked retrieval lost $(stream.pushed-stream.written) scenes")
    return nothing
end

# A failed reader or writer cancels queued fits and joins the fitting tasks.
function abandon!(stream::ChunkStream)
    stream.cancelled[] = true
    close(stream.jobs)
    Base.waitall(stream.fitters;failfast=false,throw=false)
    return nothing
end

"""Stream prepared scenes through chunked fits. `each(push)` supplies scenes in acquisition order."""
function stream_chunks(each,deliver,chunk)
    stream = ChunkStream(deliver,chunk)
    try
        each(scene -> push!(stream,scene))
        finish!(stream)
    finally
        abandon!(stream)
    end
    return nothing
end
