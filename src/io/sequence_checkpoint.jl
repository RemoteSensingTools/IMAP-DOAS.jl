# The sequence checkpoint of a native run: walking-prior history saved in the product
# so a later run can continue (`continue_from`).

# Native histories are independent across footprints. Keep the actual selected
# frame intervals so catalog changes in unprocessed gaps can be admitted.
struct NativeSequenceCheckpoint{T<:AbstractFloat}
    coverage::Dict{Int,Vector{UnitRange{Int}}}
    histories::Dict{Int,Dict{Tuple{String,Int},WalkRecord{T}}}
    fire_ids::Set{Int64}
end

NativeSequenceCheckpoint(::Type{T}, fire_ids) where T =
    NativeSequenceCheckpoint{T}(Dict(),Dict(),copy(fire_ids))

function checkpoint_history!(checkpoint::NativeSequenceCheckpoint{T}, fp) where T
    get!(() -> walk_history(T),checkpoint.histories,fp)
end

function checkpoint_frame!(checkpoint, frame, fp)
    intervals = get!(() -> UnitRange{Int}[],checkpoint.coverage,fp)
    if !isempty(intervals) && last(last(intervals))+1 == frame
        intervals[end] = first(last(intervals)):frame
    else
        push!(intervals,frame:frame)
    end
    return nothing
end

has_walking_states(recipe) = any(s -> s.sequence isa PreviousAccepted,recipe.states)

function checkpoint_enabled(run)
    run.scene isa OCOInput || return false
    enabled = has_walking_states(run.recipe) && !isnothing(run.recipe.snapshot)
    isnothing(run.scene.continue_from) || enabled ||
        throw(ArgumentError("oco.continue_from requires a native recipe with previous_accepted states and a recorded recipe"))
    return enabled
end

metadata_value(a,key) = read(a[key])
metadata_value(a::AbstractDict,key) = a[key]

function checkpoint_oco_settings(metadata)
    settings = TOML.parse(metadata_value(metadata,"oco_settings_toml"))
    pop!(settings,"frames",nothing)
    pop!(settings,"footprints",nothing)
    pop!(settings,"gas_vmr",nothing)
    return settings
end

function checkpoint_fixed_inputs(metadata)
    inputs = TOML.parse(metadata_value(metadata,"native_fixed_inputs_toml"))
    # A content-addressed physical profile can be relocated.
    for input in values(inputs["gas_vmr"])
        setting = input["setting"]
        setting isa AbstractDict || continue
        provenance = get(setting,"provenance",nothing)
        if provenance isa AbstractDict && haskey(provenance,"sha256")
            pop!(provenance,"path",nothing)
            pop!(input,"origin",nothing)
        end
    end
    return inputs
end

function checkpoint_bindings(metadata)
    haskey(metadata,"instrument_operator_source_sha256") ||
        throw(ArgumentError("load InstrumentOperator to continue native OCO L1B and Met"))
    fields = ["l1b_sha256", "met_sha256", "recipe_sha256", "precision", "solar_source",
              "software_source_hash_scheme", "imapdoas_source_sha256", "optimal_estimation_source_sha256",
              "atmospheric_absorption_source_sha256", "instrument_operator_source_sha256"]
    append!(fields,[k for k in keys(metadata) if startswith(k,"spectroscopy_") && endswith(k,"_sha256")])
    append!(fields,[k for k in ("solar_file_sha256","solar_band_sha256") if haskey(metadata,k)])
    result = Dict{String,Any}(k => metadata_value(metadata,k) for k in fields)
    result["oco_settings"] = checkpoint_oco_settings(metadata)
    result["native_fixed_inputs"] = checkpoint_fixed_inputs(metadata)
    return result
end

checkpoint_toml(table) = sprint(io -> TOML.print(io,table;sorted=true))

"""
Version of the native sequence checkpoint. Version 2 stores warm starts in the
fitted coordinates (see `fitted_origin`), as the walking history holds them;
version 1 stored the reported coordinates and is still read.
"""
const SEQUENCE_CHECKPOINT_VERSION = 2
"""Warm starts of a version-1 checkpoint, in the reported coordinates."""
struct ReportedWarmStarts end
"""Warm starts of a version-2 checkpoint, in the fitted coordinates."""
struct FittedWarmStarts end
# Coordinates of the stored warm starts, by checkpoint version.
const CHECKPOINT_WARM_COORDINATES = (ReportedWarmStarts(), FittedWarmStarts())
# A stored warm start in the fitted coordinate of a state of `kind`, in Float64.
fitted_warm(::ReportedWarmStarts, kind, value) = Float64(value) - fitted_origin(kind)
fitted_warm(::FittedWarmStarts, kind, value) = Float64(value)

checkpoint_footprints(checkpoint) =
    map(sort!(collect(keys(checkpoint.coverage)))) do fp
        history = get(checkpoint.histories,fp,nothing)
        records = Dict{String,Any}()
        if !isnothing(history)
            for ((id,_),record) in history
                entry = Dict{String,Any}("last_fit_frame"=>record.frame,"sounding_id"=>record.sounding_id,"is_fire"=>record.is_fire)
                posterior = record.posterior
                entry["accepted"] = !isnothing(posterior)
                if !isnothing(posterior)
                    # Widen the stored float exactly for TOML round-trip.
                    entry["shift_sigma_pm"] = Float64(posterior.sigma)
                    entry["warm"] = Dict(id=>Float64(value) for (id,value) in posterior.warm)
                end
                records[id] = entry
            end
        end
        Dict{String,Any}("footprint"=>fp, "processed_frames"=>[[first(r),last(r)] for r in checkpoint.coverage[fp]], "walking_states"=>records)
    end

function checkpoint_contents(checkpoint, metadata)
    return Dict{String,Any}("version"=>SEQUENCE_CHECKPOINT_VERSION, "bindings"=>checkpoint_bindings(metadata),
                            "fire_sounding_ids"=>sort!(collect(checkpoint.fire_ids)),
                            "footprints"=>checkpoint_footprints(checkpoint))
end

function write_sequence_checkpoint(file::File, checkpoint::NativeSequenceCheckpoint)
    payload = checkpoint_toml(checkpoint_contents(checkpoint,attributes(file)))
    file["sequence_checkpoint/toml"] = payload
    attributes(file)["sequence_checkpoint_sha256"] = bytes2hex(sha256(payload))
    return nothing
end

function read_sequence_checkpoint(run, metadata)
    path = run.scene.continue_from
    isnothing(path) && return NativeSequenceCheckpoint(run.precision,run.fire_sounding_ids), nothing
    ispath(path) || throw(ArgumentError("oco.continue_from file does not exist: $path"))
    text, recorded = stored_checkpoint(run.product,path)
    digest = bytes2hex(sha256(text))
    digest == recorded || throw(ArgumentError("native sequence checkpoint SHA-256 mismatch: $path"))
    data = TOML.parse(text)
    version = get(data,"version",nothing)
    version isa Int && version in eachindex(CHECKPOINT_WARM_COORDINATES) ||
        throw(ArgumentError("unsupported native sequence checkpoint version"))
    expected = checkpoint_bindings(metadata)
    actual = data["bindings"]
    for field in union(keys(expected),keys(actual))
        isequal(get(expected,field,nothing),get(actual,field,nothing)) ||
            throw(ArgumentError("oco.continue_from differs in $field: $path"))
    end
    return decode_sequence_checkpoint(run,data), digest
end

"""
    stored_checkpoint(output, path) -> (toml, sha256)

The native sequence checkpoint of the finished product `path` and its recorded
SHA-256: the global attributes `sequence_checkpoint_toml` and
`sequence_checkpoint_sha256` of a columnar product, read in the run's own
product format.
"""
function stored_checkpoint(o::ColumnarOutput,path)
    attributes = RetrievalIO.read_attributes(o.format,path)
    haskey(attributes,"sequence_checkpoint_toml") && haskey(attributes,"sequence_checkpoint_sha256") ||
        throw(ArgumentError("oco.continue_from has no native sequence checkpoint: $path"))
    return attributes["sequence_checkpoint_toml"], attributes["sequence_checkpoint_sha256"]
end
function stored_checkpoint(::SoundingGroupsHDF5,path)
    return h5open(path,"r") do old
        haskey(old,"sequence_checkpoint/toml") && haskey(attributes(old),"sequence_checkpoint_sha256") ||
            throw(ArgumentError("oco.continue_from has no native sequence checkpoint: $path"))
        haskey(old,"soundings") && haskey(old,"prior_audit/sounding_ids") ||
            throw(ArgumentError("oco.continue_from needs a completed native result: $path"))
        return read(old["sequence_checkpoint/toml"]), read(attributes(old)["sequence_checkpoint_sha256"])
    end
end

function decode_sequence_checkpoint(run, data)
    T = run.precision
    checkpoint = NativeSequenceCheckpoint(T,Set(Int64.(data["fire_sounding_ids"])))
    walking = Set(s.id for s in run.recipe.states if s.sequence isa PreviousAccepted)
    kinds = Dict(s.id => s.kind for s in run.recipe.states)
    coordinates = CHECKPOINT_WARM_COORDINATES[data["version"]]
    for seen in data["footprints"]
        fp = seen["footprint"]
        fp isa Int && fp > 0 && !haskey(checkpoint.coverage,fp) ||
            throw(ArgumentError("invalid footprint in native sequence checkpoint"))
        intervals = UnitRange{Int}[]
        for (lo,hi) in seen["processed_frames"]
            0 < lo <= hi && (isempty(intervals) || last(last(intervals))+1 < lo) ||
                throw(ArgumentError("invalid processed frame intervals in native sequence checkpoint"))
            push!(intervals,lo:hi)
        end
        isempty(intervals) && throw(ArgumentError("empty footprint in native sequence checkpoint"))
        checkpoint.coverage[fp] = intervals
        history = checkpoint_history!(checkpoint,fp)
        for (id,entry) in seen["walking_states"]
            frame, sid, is_fire = entry["last_fit_frame"],entry["sounding_id"],entry["is_fire"]
            id in walking && any(r -> frame in r,intervals) ||
                throw(ArgumentError("invalid walking state or frame in native sequence checkpoint"))
            posterior = if entry["accepted"]
                sigma = T(entry["shift_sigma_pm"])
                stored = entry["warm"]
                isfinite(sigma) && sigma >= 0 && haskey(stored,id) && all(in(keys(kinds)),keys(stored)) ||
                    throw(ArgumentError("invalid shift posterior in native sequence checkpoint"))
                warm = Dict{String,T}(k=>T(fitted_warm(coordinates,kinds[k],v)) for (k,v) in stored)
                all(isfinite,values(warm)) ||
                    throw(ArgumentError("invalid shift posterior in native sequence checkpoint"))
                WalkPosterior(warm,sigma)
            else
                nothing
            end
            history[id,fp] = WalkRecord{T}(frame,sid,is_fire,posterior)
        end
    end
    return checkpoint
end

function check_sequence_selection!(checkpoint, run, ids, frames, footprints)
    issorted(frames) && allunique(frames) ||
        throw(ArgumentError("native walking frames must be distinct and in acquisition order"))
    for (fp,intervals) in checkpoint.coverage
        fp in axes(ids,1) && last(last(intervals)) in axes(ids,2) ||
            throw(ArgumentError("native sequence checkpoint coverage outside L1B"))
        if fp in footprints && first(frames) <= last(last(intervals))
            throw(ArgumentError("oco.continue_from frames must start after processed frame $(last(last(intervals))) for footprint $fp"))
        end
        for record in values(checkpoint.histories[fp])
            ids[fp,record.frame] == record.sounding_id ||
                throw(ArgumentError("native sequence checkpoint sounding ID does not match L1B"))
        end
    end
    changed_fire = symdiff(checkpoint.fire_ids,run.fire_sounding_ids)
    if !isempty(changed_fire)
        for (fp,intervals) in checkpoint.coverage, interval in intervals, frame in interval
            ids[fp,frame] in changed_fire &&
                throw(ArgumentError("oco.continue_from changes the fire flag of processed footprint $fp, frame $frame"))
        end
    end
    empty!(checkpoint.fire_ids)
    union!(checkpoint.fire_ids,run.fire_sounding_ids)
    return nothing
end
