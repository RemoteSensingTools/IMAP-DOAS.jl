# `retrieve` and `retrieve_batch`: fit the groups of prepared scenes, singly or stacked,
# with screening and walking priors.

map_groups(f,groups) = map(f,groups)
function map_groups(f,groups::PreparedWindowGroups)
    results = map(f,groups.windows)
    return collect(Union{map(typeof,results)...},results)
end
screened_groups(recipe,groups) = !isempty(groups) &&
    any(w -> !isnothing(w.potassium) && haskey(recipe.detection,w.id),recipe.windows)
function screened_groups(recipe,groups::PreparedWindowGroups{E,G,Screened}) where {E,G,Screened}
    if Screened || !isempty(recipe.detection)
        for group in groups.windows, w in group
            hasproperty(w,:potassium_template) == haskey(recipe.detection,w.window.id) ||
                throw(ArgumentError("potassium detection windows changed; prepare the scene again"))
        end
    end
    return Screened
end

# Deferred device layer sums of a scene fitted on its own are evaluated first.
retrieve_scene(recipe,scene,backend,history;first_guess=nothing) =
    retrieve_resolved_scene(recipe,resolve_layer_sums(scene,backend),backend,history;first_guess)
function retrieve_resolved_scene(recipe,scene,backend,history;first_guess=nothing)
    if screened_groups(recipe,scene.groups)
        return retrieve_screened_scene(recipe,scene,backend,history;first_guess)
    end
    return retrieve_groups(recipe,scene,backend,history,nonlinear_jacobian(recipe);first_guess)
end
# Function barrier: the recipe resolves its Jacobian method at run time (an
# analytic request falls back to finite differences for components without a
# derivative), so the group fits specialize on the resolved type here.
function retrieve_groups(recipe,scene,backend,history,jacobian::NonlinearJacobian;first_guess=nothing)
    map_groups(scene.groups) do group
        args = group_inputs(group,scene,history;recipe.acceptance,first_guess)
        fits = fit_group(group,args,recipe.algorithm,backend;jacobian)
        save_walk!(history,scene,group,args,first(fits))
        (;windows=[w.window.id for w in group], frame=scene.frame,footprint=scene.footprint,
          sounding_id=scene.sounding_id,fits)
    end
end

const PreparedSceneAtPrecision{T} = SpectralScene{G} where {E,W,Screened,G<:PreparedWindowGroups{E,W,Screened,T}}

# Reader-produced groups carry their solver precision. A union of scene
# layouts can share that precision, including an empty layout for rejection.
has_batch_precision(scenes,::Type) = false
has_batch_precision(::Vector{S},::Type{T}) where
        {T,S<:Union{SpectralScene{Tuple{}},PreparedSceneAtPrecision{T}}} = !(S <: SpectralScene{Tuple{}})

batch_walk_history(scenes,backend) = walk_history()
function batch_walk_history(scenes,::Union{CPU,NVIDIA})
    has_batch_precision(scenes,Float32) && return walk_history(Float32)
    has_batch_precision(scenes,Float64) && return walk_history(Float64)
    return walk_history()
end

map_scene_results(f::F,scenes) where F = map(f,scenes)

# Native rejects have no window groups and cannot update a walking prior.
# Fit the ready slots in acquisition order and put them back at the original indices.
function map_scene_results(f::F,scenes::Vector{S}) where
        {F,S<:Union{SpectralScene{Tuple{}},SpectralScene{<:PreparedWindowGroups}}}
    if !(SpectralScene{Tuple{}} <: S)
        return map(f,scenes)
    end
    ready = findall(scene -> scene isa SpectralScene{<:PreparedWindowGroups},scenes)
    fitted = map(i -> f(scenes[i]::SpectralScene{<:PreparedWindowGroups}),ready)
    results = Vector{Union{Tuple{},eltype(fitted)}}(undef,length(scenes))
    fill!(results,())
    results[ready] = fitted
    return results
end

"""
    check_prepared_with(recipe, scenes)

Throw unless every prepared window of `scenes` (one scene or a collection)
records the [`prepared_fingerprint`](@ref IMAPDOAS.prepared_fingerprint) of
`recipe`. The scene owns its windows, priors and bounds; the recipe supplies
the solver, acceptance, Jacobian method and potassium screen, so both must
describe the same model.
"""
check_prepared_with(recipe::Recipe,scenes) = check_prepared_with(prepared_fingerprint(recipe),recipe,scenes)
check_prepared_with(fingerprint::UInt,recipe,scenes::AbstractVector) =
    foreach(scene -> check_prepared_with(fingerprint,recipe,scene),scenes)
prepared_window_groups(groups) = groups
prepared_window_groups(groups::PreparedWindowGroups) = groups.windows
function check_prepared_with(fingerprint::UInt,recipe,scene::SpectralScene)
    matches(group) = all(w -> w.recipe_fingerprint == fingerprint,group)
    all(matches,prepared_window_groups(scene.groups)) || prepared_mismatch(recipe,scene)
    return nothing
end
@noinline function prepared_mismatch(recipe,scene)
    layout(ws) = join(("$(w.id)[$(join(w.states,","))]" for w in ws),", ")
    prepared, current = layout(w.window for group in scene.groups for w in group), layout(recipe.windows)
    detail = prepared == current ? "the window layouts agree, so window settings, priors, bounds, detection, transport, " *
                                   "interpolation or source bindings differ" :
                                   "prepared windows $prepared; this recipe has $current"
    throw(ArgumentError("sounding $(scene.sounding_id) was prepared with a different model ($detail). " *
                        "Prepare the scene with this recipe, or use `retrieve(prepare_retrieval(recipe, input))`"))
end

"""
    PreparedRetrieval(recipe, scenes, backend=CPU())

Prepared scenes bound to the recipe that prepared them and the backend they
were prepared for, the primary input of [`retrieve`](@ref). `scenes` is one
[`SpectralScene`](@ref) or a collection in acquisition order; the constructor
checks that they were prepared with `recipe`.
"""
struct PreparedRetrieval{R<:Recipe,S<:Union{SpectralScene,AbstractVector{<:SpectralScene}},B<:Union{CPU,NVIDIA}}
    recipe::R
    scenes::S
    backend::B
    function PreparedRetrieval(recipe::R,scenes::S,backend::B=CPU()) where
            {R<:Recipe,S<:Union{SpectralScene,AbstractVector{<:SpectralScene}},B<:Union{CPU,NVIDIA}}
        check_prepared_with(recipe,scenes)
        return new{R,S,B}(recipe,scenes,backend)
    end
end
"""
    prepare_retrieval(recipe, input; kwargs...)

[`prepare`](@ref) `input` (an in-memory window dictionary, a scene file or a
native OCO input) with `recipe` and bind the scenes to it in a
[`PreparedRetrieval`](@ref), which keeps `backend` for `retrieve`. Other
`kwargs` go to `prepare`.
"""
prepare_retrieval(recipe::Recipe,input;backend=CPU(),kwargs...) =
    PreparedRetrieval(recipe,prepare(recipe,input;backend,kwargs...),backend)

"""
    retrieve(prepared::PreparedRetrieval; algorithm, acceptance, backend)

Fit prepared scenes with the recipe that prepared them, on the backend they
were prepared for unless `backend` is given. `algorithm` and `acceptance`
default to the recipe's and may be replaced at retrieval; the windows, states
and priors stay those of the prepared scenes. A replacement `acceptance` is
used as given: `ConvergedOnly()` has no reduced-χ² ceiling, so wrap it in
[`ReducedChi2Ceiling`](@ref) to keep one. With walking priors the acceptance
policy also decides which fits seed the next prior. One scene
returns its window-group results as `retrieve(recipe, scene)` does; a
collection returns one entry per scene as `retrieve_batch` does.
"""
function retrieve(prepared::PreparedRetrieval;algorithm=prepared.recipe.algorithm,acceptance::FitAcceptance=prepared.recipe.acceptance,
                  backend=prepared.backend)
    recipe = with_fields(prepared.recipe;algorithm=check_algorithm(algorithm),acceptance)
    return retrieve_prepared(recipe,prepared.scenes,backend)
end

"""
Fit independent window groups. Shared state IDs form a joint MAP problem.
The scenes must have been prepared with `recipe` (see
[`check_prepared_with`](@ref IMAPDOAS.check_prepared_with)).
Walking priors carry from scene to scene in the order given, starting from an
empty history: every footprint's first walking fit uses its recipe prior. Use
`retrieve_batch(run, scenes)` to continue a run's `continue_from` checkpoint.
First guesses are not carried ([`PreviousFootprintMedian`](@ref) states start
at their recipe value; `retrieve_batch(run, scenes)` and `run_retrieval`
carry them).
"""
function retrieve_batch(recipe::Recipe,scenes;backend=CPU())
    check_prepared_with(recipe,scenes)
    return retrieve_prepared(recipe,scenes,backend)
end
function retrieve_prepared(recipe,scenes::AbstractVector,backend)
    history = batch_walk_history(scenes,backend)
    map_scene_results(scene -> retrieve_scene(recipe,scene,backend,history),scenes)
end

"""
Retrieve all window groups of one prepared scene. Every state starts at its
recipe value: a [`PreviousFootprintMedian`](@ref) first guess needs the
footprint's earlier batches and is carried only by `run`. The scene must have
been prepared with `recipe`; [`prepare_retrieval`](@ref) binds the two.
"""
function retrieve(recipe::Recipe,scene::SpectralScene;backend=CPU())
    check_prepared_with(recipe,scene)
    return retrieve_prepared(recipe,scene,backend)
end
function retrieve_prepared(recipe,scene::SpectralScene,backend)
    isempty(scene.groups) && return retrieve_scene(recipe,scene,backend,walk_history(Float64))
    T = eltype(first(first(scene.groups)).y)
    # Public scenes can combine independently prepared groups of different precisions.
    history = all(g -> eltype(first(g).y) === T,scene.groups) ? walk_history(T) : walk_history()
    return retrieve_scene(recipe,scene,backend,history)
end
