# `run_retrieval`: prepare, fit and write a run, footprint by footprint, with walking
# priors carried in acquisition order and the sequence checkpoint of a continued run.

"""
    validate(run)

Check everything `run_retrieval(run)` would refuse now, without fitting and
without leaving a file: the input files, the output path (taken, not writable
or in use by another run), the product the run declares, and the preparation of
every selected sounding. Returns `run`.
"""
function validate(r::Run)
    check_run(r)
    check_product(r.product,r)
    ids = Int64[]
    visit_scenes(scene -> push!(ids,scene.sounding_id),r,r.scene;check_selection=sequence_selection_check(r))
    matched_fires(r.fire_sounding_ids,ids)
    return r
end

"""What a run must satisfy before any output exists: its input files, a new output path and a usable `oco.continue_from`."""
function check_run(r::Run)
    r.output in (input_paths(r.scene)...,r.recipe_path) && throw(ArgumentError("output overlaps an input: $(r.output)"))
    ispath(r.output) && throw(ArgumentError("output already exists: $(r.output)"))
    check_input_files(r)
    checkpoint_enabled(r)
    return nothing
end

"""
    check_product(output, run)

Refuse a run whose product cannot be declared or written, as `with_product`
would. A new `ProductOutput` type adds a method if its options can contradict
a recipe or an input.
"""
check_product(::ProductOutput,r) = nothing
function check_product(o::ColumnarOutput,r)
    describe_product(r,o)
    return check_output(r.output;companion=spectra_table_path)
end

# The quick K I screen fits the line in the detector residual, so a reflected-sun window must hold it.
function check_screen(screen::PotassiumResidualScreen,recipe)
    center = screen.parameters.center_nm
    screened(w) = screens_path(w.path) && screens_instrument(w.instrument) && first(w.range_nm) <= center <= last(w.range_nm)
    any(screened,recipe.windows) ||
        throw(ArgumentError("detect_potassium_emission needs a reflected-sun window that contains the K I line at $center nm; " *
                            "the windows are $(join(("$(w.id) $(w.range_nm) nm" for w in recipe.windows),", "))"))
    return screen
end

"""
    matched_fires(fire_sounding_ids, sounding_ids) -> count

Number of the run's soundings its fire list names. One list can serve many
orbits, so a list that names none of them is a warning, not an error.
"""
function matched_fires(fire_ids,ids)
    count_matched = count(in(fire_ids),ids)
    iszero(count_matched) && !isempty(fire_ids) &&
        @warn "none of the $(length(fire_ids)) fire.sounding_ids is among the $(length(ids)) soundings of this run; check the list if this orbit should have fires"
    return count_matched
end
"""
    run_retrieval(run; measure)

Write the run's product (`run.product`) atomically with its science provenance. For profiling,
supply a thread-safe `measure(f, stage)` callback that calls and returns
`f()`. Native input, scene preparation, retrieval and writing are timed at
the same boundaries used by the streaming runner.
"""
run_retrieval(r::Run; measure=unmeasured) = write_retrieval(r,true;measure)

# The sequence state a run starts from, shared by `run_retrieval` and the
# in-memory `retrieve_batch(run, scenes)`: with walking states, the
# `oco.continue_from` checkpoint (or a fresh one) and its SHA-256; otherwise none.
sequence_checkpoint(r::Run,metadata) = checkpoint_enabled(r) ? read_sequence_checkpoint(r,metadata) : (nothing,nothing)
function sequence_checkpoint(r::Run)
    checkpoint_enabled(r) || return nothing, nothing
    # Run metadata hashes every input file; only a predecessor needs it.
    isnothing(r.scene.continue_from) && return NativeSequenceCheckpoint(r.precision,r.fire_sounding_ids), nothing
    metadata = Dict{String,Any}()
    record_run_metadata!(metadata,r)
    return read_sequence_checkpoint(r,metadata)
end
# One footprint's walking-prior history and carried first guesses.
footprint_sequence(r::Run,checkpoint,fp) = footprint_history(r,checkpoint,fp), first_guess_memory(r.recipe)
footprint_history(r::Run,::Nothing,fp) = walk_history(r.precision)
footprint_history(r::Run,checkpoint::NativeSequenceCheckpoint,fp) = checkpoint_history!(checkpoint,fp)

# The L1B selection check of a continued run: frames after the processed ones,
# matching sounding IDs and unchanged fire flags (`check_sequence_selection!`).
function sequence_selection_check(r::Run)
    checkpoint_enabled(r) && !isnothing(r.scene.continue_from) || return no_selection_check
    checkpoint, _ = sequence_checkpoint(r)
    return (ids,frames,footprints) -> check_sequence_selection!(checkpoint,r,ids,frames,footprints)
end

check_continued_frame(::Nothing,scene,last_frame) = nothing
function check_continued_frame(checkpoint::NativeSequenceCheckpoint,scene,last_frame)
    intervals = get(checkpoint.coverage,scene.footprint,UnitRange{Int}[])
    isempty(intervals) || scene.frame > last(last(intervals)) ||
        throw(ArgumentError("oco.continue_from frames must start after processed frame $(last(last(intervals))) for footprint $(scene.footprint)"))
    scene.frame > last_frame ||
        throw(ArgumentError("walking priors need each footprint's scenes in acquisition order; frame $(scene.frame) " *
                            "follows frame $last_frame on footprint $(scene.footprint)"))
    return nothing
end

"""
    retrieve_batch(run::Run, scenes=prepare(run); backend=run.backend)

Fit scenes prepared from `run` in memory with the sequence state of
[`run_retrieval`](@ref): each footprint's walking priors continue from the
run's `oco.continue_from` checkpoint when it names one, and carried first
guesses ([`PreviousFootprintMedian`](@ref)) accumulate per footprint in the
order given. `prepare(run)` applies the run's L1B selection check against the
checkpoint (later frames, matching sounding IDs, unchanged fire flags), and
each footprint's scenes must follow its processed frames in acquisition
order. Scenes are fitted one at a time, as `run_retrieval` does with
`sounding_batch_size = 1`; a chunked run instead carries the first guess as a
median per chunk. Nothing is written. `retrieve_batch(run.recipe, scenes)`
instead starts every history empty.
"""
function retrieve_batch(r::Run,scenes=prepare(r);backend=r.backend)
    check_prepared_with(r.recipe,scenes)
    checkpoint, _ = sequence_checkpoint(r)
    sequences = Dict{Int,typeof(footprint_sequence(r,nothing,0))}()
    last_frames = Dict{Int,Int}()
    return map_scene_results(scenes) do scene
        check_continued_frame(checkpoint,scene,get(last_frames,scene.footprint,typemin(Int)))
        last_frames[scene.footprint] = scene.frame
        history, first_guess = get!(() -> footprint_sequence(r,checkpoint,scene.footprint),sequences,scene.footprint)
        results = retrieve_scene(r.recipe,scene,backend,history;first_guess)
        remember_first_guess!(first_guess,r.recipe,(results,))
        return results
    end
end

# Native OCO preparation can keep one detector response per footprint and window.
native_scene_options(scene::OCOInput,cache_instrument_response) = (;cache_instrument_response)
native_scene_options(scene,cache_instrument_response) = (;)

function write_retrieval(r::Run,cache_instrument_response::Bool; measure=unmeasured)
    check_run(r)
    with_product(r.product,r) do f
            measure(() -> record_product_metadata!(f,r), :provenance)
            checkpoint, predecessor = sequence_checkpoint(r,product_attributes(f))
            if !isnothing(predecessor)
                product_attributes(f)["sequence_continued_from"] = r.scene.continue_from
                product_attributes(f)["sequence_predecessor_sha256"] = predecessor
            end
            check_selection = isnothing(checkpoint) ? no_selection_check :
                (ids,frames,footprints) -> check_sequence_selection!(checkpoint,r,ids,frames,footprints)
            # Carried first guesses live in this run only; each footprint's
            # soundings are fitted in acquisition order by one task.
            function worker(fp)
                history, first_guess = footprint_sequence(r,checkpoint,fp)
                return function (scene)
                    results = measure(() -> retrieve_scene(r.recipe,scene,r.backend,history;first_guess),:retrieval)
                    remember_first_guess!(first_guess,r.recipe,(results,))
                    return (scene,results)
                end
            end
            ids = Int64[]
            prior_sources = Dict{String,UInt32}()
            scene_options = native_scene_options(r.scene,cache_instrument_response)
            batch = effective_sounding_batch_size(r)
            # Device copies of read-only footprint responses serve the chunks of
            # this run only. One entry exists per cached footprint and window.
            responses = Base.Lockable(IdDict{Any,Any}())
            # Every device response operator built for this run's soundings.
            tally = ConvolutionTally()
            # Run-level attributes known only after the soundings are fitted.
            late_attributes = Dict{String,Any}()
            # Chunk fits report their own stages; an outer timer would count them twice.
            # With carried first guesses one fitting task fits the chunks in order
            # (`chunk_fitters`), so it alone uses this memory.
            chunk_first_guess = first_guess_memory(r.recipe)
            # Deferred effective O₂ slabs are checked per chunk, before it is fitted.
            chunk = batch == 1 ? nothing : (; size=batch, fitters=chunk_fitters(chunk_first_guess),
                screen=scenes -> measure(() -> screen_deferred_scenes(scenes,r.backend),:batch_screen),
                staging=() -> chunk_staging(r.backend),
                fit=(scenes,staging=nothing) -> retrieve_chunk(r.recipe,scenes,r.backend;responses,measure,batch_size=batch,
                                                               precision=r.precision,first_guess=chunk_first_guess,staging))
            screen = r.emission_screen
            cache_of_screen = screen_cache(screen)
            try
                Base.ScopedValues.with(CONVOLUTION_TALLY => tally) do
                    visit_scenes(r,r.scene;worker,measure,check_selection,chunk,scene_options...) do (scene,results)
                        push!(ids,scene.sounding_id)
                        i = length(ids)
                        # Derived products are evaluated once here and read by every product writer.
                        potassium = timed_screen_product(measure,screen,scene,results,r.recipe.acceptance,cache_of_screen)
                        measure(() -> write_sounding!(f,i,scene,results;prior_sources,recipe=r.recipe,
                                                      products=sounding_products(r.recipe,scene,results,potassium)),:write_sounding)
                        isnothing(checkpoint) || checkpoint_frame!(checkpoint,scene.frame,scene.footprint)
                    end
                end
                merge!(late_attributes,detector_convolution_counts(r.backend,tally))
                fires = matched_fires(r.fire_sounding_ids,ids)
                isempty(r.fire_sounding_ids) || (late_attributes["fire_sounding_ids_matched"] = fires)
            finally
                @lock responses empty!(responses[])
            end
            finish_product!(f,r.recipe,ids,prior_sources,checkpoint,late_attributes)
    end
    r.output
end
