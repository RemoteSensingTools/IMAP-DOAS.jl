# `prepare`: read prepared scene files or native OCO inputs into `SpectralScene`s,
# sounding by sounding.

"""
Read spectra and resolve their base priors. `retrieve_batch` applies sequence updates in acquisition
order. A dataset that `recipe` cannot read is an error, unless one of the recipes `shared_with` reads it.
"""
function prepare(recipe::Recipe,path::AbstractString; precision=Float64, backend=CPU(), spectroscopy=recipe.spectroscopy,
                 fire_sounding_ids=Set{Int64}(), shared_with=())
    sources = prepare_sources(recipe, spectroscopy, backend; shared_with)
    function from_node(node)
        id = Int64(quantity(node,"sounding_id",0))
        flagged = fire_marker(node) || id in fire_sounding_ids
        read_sounding(node,recipe,precision,Int(quantity(node,"frame",0)),Int(quantity(node,"footprint",0)),
                      sources;sounding_id=id,is_fire=flagged)
    end
    isfile(path) || throw(ArgumentError("the scene file $path does not exist"))
    h5open(path,"r") do f
        if haskey(f,"soundings")
            scenes = with_subgroup(f,"soundings") do soundings
                map(sort!(collect(keys(soundings)))) do key
                    reading_file(() -> with_subgroup(from_node,soundings,key),"$path, sounding $key")
                end
            end
            if any(s -> s.sequence isa PreviousAccepted,recipe.states)
                sort!(scenes; by=s -> (s.frame,s.footprint))
            end
            return scenes
        end
        [reading_file(() -> from_node(f),path)]
    end
end

unmeasured(f,stage) = f()
function visit_native_scenes end

# With `chunk = (; size, fit)`, prepared scenes are fitted `size` at a time by
# `fit(scenes)`, which returns their results in order; `f` receives each
# `(scene, results)` in acquisition order. Otherwise `worker(footprint)` fits each scene.
function visit_scenes(f, r::Run, path::AbstractString; worker=_ -> identity,measure=unmeasured,
                      check_selection=no_selection_check,chunk=nothing)
    scenes = measure(() -> prepare(r.recipe,path;precision=r.precision,backend=r.backend,fire_sounding_ids=r.fire_sounding_ids),:prepare_scene)
    if isnothing(chunk)
        foreach(f ∘ worker(0),scenes)
    else
        stream_chunks(push -> foreach(push,scenes),f,chunk)
    end
end

no_selection_check(ids,frames,footprints) = nothing

function visit_scenes(f, r, input::OCOInput; worker=_ -> identity,measure=unmeasured,
                      check_selection=no_selection_check,cache_instrument_response=false,chunk=nothing)
    applicable(visit_native_scenes,f,r,input) ||
        throw(ArgumentError("load InstrumentOperator to read native OCO L1B and Met"))
    visit_native_scenes(f,r,input;worker,measure,check_selection,cache_instrument_response,chunk)
end

# A run continuing a checkpoint checks its L1B selection as `run_retrieval` does.
function prepare(r::Run)
    check_input_files(r)
    return prepare_input(r,r.scene;check_selection=sequence_selection_check(r))
end
prepare_input(r,path::AbstractString;check_selection=no_selection_check) =
    prepare(r.recipe,path;precision=r.precision,backend=r.backend,fire_sounding_ids=r.fire_sounding_ids)
function prepare_input(r,input::OCOInput;check_selection=no_selection_check)
    prepared = SpectralScene[]
    visit_scenes(s -> push!(prepared,s),r,input;check_selection)
    # Deferred effective O₂ slabs are checked once all scenes are prepared, one
    # batch of soundings at a time.
    scenes = SpectralScene[]
    for part in Iterators.partition(prepared,r.sounding_batch_size)
        append!(scenes,screen_deferred_scenes(part,r.backend))
    end
    # Ready and rejected soundings can have different window layouts. Keep their
    # observed types so retrieving the collection specializes on those layouts.
    isempty(scenes) && return scenes
    variants = typeof.(unique(typeof,scenes))
    return collect(Union{variants...},scenes)::Vector{<:SpectralScene}
end

"""
    prepare(recipe, input::OCOInput; shared_with=(), options...)

Prepare selected native OCO spectra for inspection or paired-model studies.
`options` are those of the keyword constructor `Run(model; …)` that apply to
preparation, such as `precision`, `backend` and `fire_sounding_ids`. The input
may also name windows and gases of the recipes `shared_with`.
"""
function prepare(r::Recipe,input::OCOInput;shared_with=(),options...)
    check_input_names((r,shared_with...),input)
    # A run, so that the reader finds every option it asks for, with the run's default. Nothing is written.
    run = Run(r;scene=own_input(r,input),output=UNWRITTEN_PRODUCT,options...)
    check_input_files(run)
    return prepare_input(run,run.scene)
end
"""Output of the run `prepare(recipe, ::OCOInput)` builds; a preparation writes no product."""
const UNWRITTEN_PRODUCT = "unwritten.nc"
