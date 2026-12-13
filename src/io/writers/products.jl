# Product sinks behind one interface, called by `write_retrieval`:
#
#   with_product(f, output, run)        open, call f(sink), move into place
#   product_attributes(sink)            run-level attributes
#   record_product_metadata!(sink, run) run-level metadata (provenance, conventions, continuum windows);
#                                       by default the run metadata in `product_attributes(sink)`
#   write_sounding!(sink, i, scene, results; prior_sources, recipe, products)
#   finish_product!(sink, recipe, ids, prior_sources, checkpoint, late_attributes)
#                                       `late_attributes` are run-level attributes known only after the fits
#
# A new output is a new `ProductOutput` type with these methods.

record_product_metadata!(sink, r) = record_run_metadata!(product_attributes(sink), r)

#### Today's HDF5 product, unchanged

function with_product(f, ::SoundingGroupsHDF5, r)
    mkpath(dirname(r.output))
    tmp, handle = mktemp(dirname(r.output))
    close(handle)
    try
        h5open(f, tmp, "w")
        mv(tmp, r.output)
    finally
        isfile(tmp) && rm(tmp)
    end
    return r.output
end
product_attributes(f::File) = attributes(f)
record_product_metadata!(f::File, r) = write_run_metadata(f, r)
function write_sounding!(f::File, i, scene, results; prior_sources, recipe,
                        products=sounding_products(recipe, scene, results))
    parent = create_group(f, "soundings/$i")
    try
        write_sounding(parent, scene, results; prior_sources, recipe, products)
    finally
        close(parent)
    end
end
function finish_product!(f::File, recipe, ids, prior_sources, checkpoint, late_attributes=Dict{String,Any}())
    write_prior_index(f, recipe, ids, prior_sources)
    for (key, value) in late_attributes
        attributes(f)[key] = value
    end
    isnothing(checkpoint) || write_sequence_checkpoint(f, checkpoint)
    return nothing
end

#### Columnar products

mutable struct ColumnarSink{O<:ColumnarOutput,W<:RetrievalIO.ProductWriter,A<:Assembler,L}
    const output::O
    const description::ProductDescription
    const final_path::String
    const path::String
    const spectra_path::String
    const nrows::Int
    const rows_per_batch::Int
    const attributes::Dict{String,Any}
    const assembler::A
    const l1b::L                   # the input's L1B fields (`read_l1b`), or nothing
    background::Union{Nothing,RetrievalIO.BackgroundWriter{W,PendingRows,A}}
    pending::Union{Nothing,PendingRows}
    finished::Bool
end
function ColumnarSink(o::ColumnarOutput, d::ProductDescription, final_path, path, nrows, l1b=nothing)
    s = d.main.schema
    row_bytes = sum(v -> RetrievalIO.row_bytes(s, v), s.variables)
    rows = clamp(fld(COLUMNAR_BATCH_MAX_BYTES, row_bytes), 1, o.batch_rows)
    assembler = Assembler(d, o.spectra, o.violations, BatchOutcomes())
    return ColumnarSink{typeof(o),RetrievalIO.writer_type(o.format),typeof(assembler),typeof(l1b)}(o, d, final_path, path,
        spectra_table_path(path), nrows, rows, Dict{String,Any}(), assembler, l1b, nothing, nothing, false)
end
outcomes(s::ColumnarSink) = s.assembler.outcomes

"""Path of the spectra table next to a main product path (`orbit.nc` -> `orbit.spectra.nc`)."""
spectra_table_path(path::AbstractString) = (p = splitext(path); string(p[1], ".", SPECTRA_FILE_TAG, p[2]))
temporary_product_path(path) = joinpath(dirname(path), string(".", basename(path), ".partial-", getpid(), "-", time_ns()))
companion_paths(s::ColumnarSink) = ((s.spectra_path, spectra_table_path(s.final_path)),)

function with_product(f, o::ColumnarOutput, r)
    mkpath(dirname(r.output))
    description = describe_product(r, o)
    sink = ColumnarSink(o, description, r.output, temporary_product_path(r.output), expected_soundings(r, r.scene), read_l1b(r))
    for (_, final) in companion_paths(sink)
        ispath(final) && throw(ArgumentError("output already exists: $final"))
    end
    try
        f(sink)
        move_into_place!(sink)
    finally
        discard_partial!(sink)
    end
    x = outcomes(sink).violations
    violation_count(x) == 0 || throw(ProductSchemaViolation(r.output, x.counts))
    return r.output
end

# Companions first, the main product last: a main product in place always has its companions.
function move_into_place!(s::ColumnarSink)
    s.finished || throw(ArgumentError("columnar product $(s.final_path) was not finished (finish_product!)"))
    moved = String[]
    try
        for (partial, final) in companion_paths(s)
            ispath(partial) || continue
            mv(partial, final)
            push!(moved, final)
        end
        mv(s.path, s.final_path)
    catch
        foreach(p -> rm(p; force=true, recursive=true), moved)
        rethrow()
    end
end
function discard_partial!(s::ColumnarSink)
    isnothing(s.background) || RetrievalIO.abandon(s.background)
    s.background = nothing
    for p in (s.path, first.(companion_paths(s))...)
        ispath(p) && rm(p; recursive=true)
    end
end

product_attributes(s::ColumnarSink) = s.attributes
"""Run metadata of a columnar product: the run attributes and the continuum windows (`CONTINUUM_WINDOWS_ATTRIBUTE`)."""
function record_product_metadata!(s::ColumnarSink, r)
    record_run_metadata!(s.attributes, r)
    s.attributes[CONTINUUM_WINDOWS_ATTRIBUTE] = continuum_windows_toml(r.recipe)
    return s
end

"""
Per-window continuum metadata as TOML, one table per window: the keys and
values `write_continuum_windows` writes under `continuum_windows/<window>` of
the HDF5 product (`sif_shape_offset_nm` and `sif_shape_values` for a recipe
table).
"""
function continuum_windows_toml(recipe)
    windows = Dict{String,Any}()
    for w in recipe.windows
        t = Dict{String,Any}("basis" => basis_name(w.polynomial.basis), "degree" => w.degree,
            "fit_space" => fit_space_name(w.fit_space), "placement" => placement_name(w.continuum),
            "emission" => emission_name(w.emission), "range_nm" => collect(Float64, w.range_nm),
            "center_nm" => window_center_nm(w), "half_width_nm" => window_half_width_nm(w),
            "coordinate" => continuum_coordinate_description(w.polynomial.basis),
            "frame" => continuum_frame(w.continuum, w.polynomial.basis),
            "sif_shape" => sif_shape_kind(w.emission, w.sif_shape), "sif_reference_nm" => Float64(w.reference_nm))
        recipe_sif_shape!(t, w.emission, w.sif_shape, w.range_nm)
        windows[w.id] = t
    end
    return sprint(io -> TOML.print(io, windows; sorted=true))
end
recipe_sif_shape!(t, plane, shape, range_nm) = t
function recipe_sif_shape!(t, plane::Union{ApparentSIF,SurfaceSIF}, shape::TabulatedShape, range_nm)
    t["sif_shape_offset_nm"] = collect(Float64, shape.wavelength_nm .- interval_center_nm(range_nm))
    t["sif_shape_values"] = collect(Float64, shape.values)
    return t
end

"""Global attributes of the columnar product: the run's provenance (local paths as file names) and the product's own."""
function product_global_attributes(s::ColumnarSink)
    attrs = Dict{String,Any}(k => public_value(k, v) for (k, v) in s.attributes if columnar_attribute(k))
    merge!(attrs, Dict{String,Any}(
        "Conventions" => COLUMNAR_CONVENTIONS,
        "title" => "IMAP-DOAS retrieval product",
        "product_version" => COLUMNAR_PRODUCT_VERSION,
        "schema_version" => COLUMNAR_SCHEMA_VERSION,
        "schema_sha256" => s.description.schema_sha256,
        FIT_GROUPS_ATTRIBUTE => String[g.name for g in s.description.groups],
        "date_created" => Dates.format(Dates.now(Dates.UTC), COLUMNAR_DATE_FORMAT),
        "product_layout" => "columnar: one row per acquisition slot along '$COLUMNAR_ROW_DIMENSION'; fit-group variables " *
            "'<group>$(COLUMNAR_NAME_SEPARATOR)<field>' hold the HDF5 group <group>/1 (columnar products hold one spectrum " *
            "per scene, so the fit index is always 1); the hdf5_path attribute names the HDF5 dataset",
        "index_convention" => "stored indices (sounding_row, window_pixel_start) are 0-based (C/NumPy); frame, footprint, " *
            "detector_pixel, reference_pixel and native_band are the 1-based numbers of the L1B",
        "matrix_convention" => "per-row matrices are stored so that C/NumPy order reads [sounding, i, j] = M[i, j]: " *
            "averaging_kernel A[i,j] = d x_hat_i / d x_j over the dimensions (<group>__states, <group>__states_true); covariance is a packed " *
            "lower triangle in NumPy tril_indices order (the HDF5 product's matrix_storage_order does not apply here)",
        "product_format" => string(nameof(typeof(s.output.format)))))
    merge!(attrs, spectra_attributes(s.output.spectra), l1b_attributes(s.l1b))
    return attrs
end
public_value(key, v) = key in LOCAL_PATH_ATTRIBUTES ? local_names(v) : v
# Run attributes that describe the HDF5 product's own layout.
columnar_attribute(key) = !(key in HDF5_LAYOUT_ATTRIBUTES)
local_names(v::AbstractString) = basename(v)
local_names(v::AbstractVector{<:AbstractString}) = basename.(v)
local_names(v) = v

spectra_attributes(::NoSpectra) = Dict{String,Any}("spectra_policy" => "none")
spectra_attributes(::AllSpectra) = Dict{String,Any}("spectra_policy" => "all (in the main product)")
spectra_attributes(p::SampledSpectra) = Dict{String,Any}("spectra_policy" => "sampled",
    "spectra_every_nth_frame" => p.every_nth_frame, "spectra_footprint_stagger_frames" => spectra_stagger(p),
    "spectra_chi2_threshold" => p.chi2_threshold, "spectra_triggered_cap" => p.triggered_cap,
    "spectra_systematic_sampling" => "every spectra_every_nth_frame-th L1B frame of each footprint, footprints staggered by " *
        "spectra_footprint_stagger_frames; where the scene has no L1B frame (frame 0), the rows whose SplitMix64 hash of " *
        "(hash of the product row xor footprint) is a multiple of spectra_every_nth_frame",
    "spectra_selection_hash" => "splitmix64 of the sounding ID (of the product row where the ID is 0); the triggered " *
        "spectra kept are those with the smallest hashes")

"""Open the writer once the run metadata is known (the first sounding, or the end of an empty run)."""
function start_writer!(s::ColumnarSink)
    isnothing(s.background) || return s
    schema = with_attributes(s.description.main.schema, product_global_attributes(s))
    writer = RetrievalIO.create(s.output.format, s.path, schema, s.nrows)
    s.background = RetrievalIO.BackgroundWriter(writer; tasks=s.output.writer_tasks, item=PendingRows, assemble=s.assembler,
                                                capacity=s.output.writer_tasks * COLUMNAR_QUEUED_BATCHES_PER_TASK)
    return s
end
with_attributes(s::RetrievalIO.ProductSchema, attrs) =
    RetrievalIO.ProductSchema(s.row_dimension, s.dimensions, s.variables; statics=s.statics, attributes=attrs)

"""
Queue one sounding: its record, its prior-audit codes (assigned here, in
delivery order) and its derived products. Rows are assembled and written by
the writer tasks, a batch at a time.
"""
function write_sounding!(s::ColumnarSink, i, scene, results; prior_sources, recipe,
                         products=sounding_products(recipe, scene, results))
    start_writer!(s)
    1 <= i <= s.nrows || throw(ArgumentError("sounding $i outside the $(s.nrows) product rows"))
    p = pending_rows!(s, i)
    start = length(p.codes)
    register_codes!(p.codes, prior_sources, results)
    push!(p.soundings, PendingSounding(sounding_record(scene, s.l1b), window_records(scene), results, products, start))
    isfull(p) && flush_pending!(s)
    return nothing
end

# Rows arrive in order (`i` counts delivered soundings), so a batch covers consecutive rows.
function pending_rows!(s::ColumnarSink, i)
    p = s.pending
    if isnothing(p)
        p = PendingRows(i, min(i + s.rows_per_batch - 1, s.nrows))
        s.pending = p
    end
    i == next_row(p) || throw(ArgumentError("columnar rows must arrive in order: got $i, expected $(next_row(p))"))
    return p
end
function flush_pending!(s::ColumnarSink)
    p = s.pending
    isnothing(p) && return s
    s.pending = nothing
    isempty(p.soundings) || put!(s.background, p)
    return s
end

"""Attributes on the soundings behind schema violations: their number, and for `ViolationSoundings` the
0-based rows and sounding IDs of the first `VIOLATION_SOUNDINGS_CAP` of them (rerun them with the HDF5 product)."""
violation_sounding_attributes(::CountViolations, o::BatchOutcomes) = Dict{String,Any}("schema_violation_rows" => o.violation_rows[])
function violation_sounding_attributes(::ViolationSoundings, o::BatchOutcomes)
    kept = sort(o.violation_soundings; by=first)
    return Dict{String,Any}("schema_violation_rows" => o.violation_rows[],
        "schema_violation_row_index" => Int64[r - 1 for (r, _) in kept],
        "schema_violation_sounding_id" => Int64[id for (_, id) in kept],
        "schema_violation_soundings_cap" => VIOLATION_SOUNDINGS_CAP)
end

#### Sampled spectra

spectra_stagger(p::SampledSpectra) = max(1, fld(p.every_nth_frame, SPECTRA_FOOTPRINT_STAGGER_DIVISOR))

"""
    spectra_selection_hash(sounding_id) -> UInt64

SplitMix64 finalizer of the sounding ID: a fixed, version-independent hash
that orders triggered spectra for the capped subsample.
"""
function spectra_selection_hash(id::Integer)
    z = reinterpret(UInt64, Int64(id)) + SPLITMIX64_INCREMENT
    z = (z ⊻ (z >> 30)) * SPLITMIX64_MULTIPLIERS[1]
    z = (z ⊻ (z >> 27)) * SPLITMIX64_MULTIPLIERS[2]
    return z ⊻ (z >> 31)
end

"""
Whether a row belongs to the systematic sample: every `every_nth_frame`-th
L1B frame of each footprint, footprints staggered; where the scene has no L1B
frame (frame 0, scene files), rows whose hash of (row, footprint) is a
multiple of `every_nth_frame`, a deterministic 1/N sample without a period
that could alias with interleaved footprints.
"""
systematic_sample(p::SampledSpectra, scene, row) = iszero(scene.frame) ?
    mod(row_sampling_hash(row, scene.footprint), p.every_nth_frame) == 0 :
    mod(scene.frame + (scene.footprint - 1) * spectra_stagger(p), p.every_nth_frame) == 0
"""Hash of a product row and footprint for the systematic sample of scenes without L1B frames."""
row_sampling_hash(row, footprint) = spectra_selection_hash(reinterpret(Int64, spectra_selection_hash(row) ⊻ UInt64(footprint)))
"""The value hashed for the triggered subsample: the sounding ID, or the product row where the scene has none (0)."""
selection_key(scene, row) = iszero(scene.sounding_id) ? Int64(row) : scene.sounding_id

function selection_reason(p::SampledSpectra, scene, results, row)
    bits = SPECTRA_SELECTION_BITS
    reason = 0x00
    systematic_sample(p, scene, row) && (reason |= bits.systematic)
    any_result(r -> !isempty(r.fits) && !first(r.fits).accepted, results) && (reason |= bits.not_accepted)
    any_result(r -> !isempty(r.fits) && first(r.fits).chi2 > p.chi2_threshold, results) && (reason |= bits.chi2)
    special_mode(scene.l1b) && (reason |= bits.special_mode)
    return reason
end
always_kept(reason) = reason & (SPECTRA_SELECTION_BITS.systematic | SPECTRA_SELECTION_BITS.special_mode) != 0

# The `cap` triggered spectra with the smallest (hash, row): independent of arrival order.
keep_triggered!(kept, cap, entry) = keep_smallest!(kept, cap, entry, e -> (e[1], e[2]))
"""Keep the `cap` entries with the smallest `key` (unique keys): the result does not depend on arrival order."""
function keep_smallest!(kept, cap, entry, key)
    cap == 0 && return kept
    length(kept) < cap && return push!(kept, entry)
    k = argmax(j -> key(kept[j]), eachindex(kept))
    key(entry) < key(kept[k]) && (kept[k] = entry)
    return kept
end

#### Finishing

function finish_product!(s::ColumnarSink, recipe, ids, prior_sources, checkpoint, late_attributes=Dict{String,Any}())
    late = merge(late_attributes, Dict{String,Any}("prior_audit_version" => COLUMNAR_PRIOR_AUDIT_VERSION,
        "prior_audit_sources" => sort!(collect(keys(prior_sources)); by=k -> prior_sources[k]),
        "prior_audit_rules_toml" => sprint(io -> TOML.print(io, Dict(st.id => prior_rule(st) for st in recipe.states); sorted=true))))
    merge!(late, checkpoint_attributes(checkpoint, s.attributes))
    finish_columns!(s, late)
end

# The native sequence checkpoint as attributes (TOML text and its SHA-256), which
# a continued run reads back (`oco.continue_from`, `stored_checkpoint`).
checkpoint_attributes(::Nothing, metadata) = Dict{String,Any}()
function checkpoint_attributes(c::NativeSequenceCheckpoint, metadata)
    payload = checkpoint_toml(checkpoint_contents(c, metadata))
    return Dict{String,Any}("sequence_checkpoint_toml" => payload, "sequence_checkpoint_sha256" => bytes2hex(sha256(payload)))
end

"""Write the open batch, the spectra table and the late attributes, then finalise."""
function finish_columns!(s::ColumnarSink, late::Dict{String,Any})
    start_writer!(s)
    flush_pending!(s)
    writer = close(s.background)
    s.background = nothing
    x = outcomes(s).violations
    try
        spectra_rows = write_spectra!(s, s.output.spectra)
        n = violation_count(x)
        merge!(late, Dict{String,Any}("rows_written" => RetrievalIO.rows_written(writer), "spectra_rows" => spectra_rows,
            "schema_violation_count" => n, "product_qa" => n == 0 ? "passed" : "failed: schema violations"))
        spectra_rows > 0 && (late["spectra_file"] = basename(spectra_table_path(s.final_path)))
        if n > 0
            late["schema_violations"] = violation_report(x)
            merge!(late, violation_sounding_attributes(s.output.violations, outcomes(s)))
            @error "$n values did not fit the declared columnar product; its QA fails" columns = x.counts
        end
        RetrievalIO.write_attributes!(writer, late)
        RetrievalIO.finalize!(writer)
        s.finished = true
    catch
        RetrievalIO.abort!(writer)
        rethrow()
    end
    return nothing
end

write_spectra!(s, ::Union{NoSpectra,AllSpectra}) = 0
function write_spectra!(s, ::SampledSpectra)
    sample = outcomes(s).spectra
    kept = sort!(vcat(sample.systematic, [i => b for (_, i, b) in sample.triggered]); by=first)
    isempty(kept) && return 0
    t = s.description.spectra
    attrs = merge(product_global_attributes(s), Dict{String,Any}("main_product_file" => basename(s.final_path),
        "spectra_triggered_candidates" => outcomes(s).triggered_candidates[],
        "main_schema_sha256" => s.description.schema_sha256, "schema_sha256" => RetrievalIO.schema_fingerprint(t.schema)))
    w = RetrievalIO.create(s.output.format, s.spectra_path, with_attributes(t.schema, attrs), length(kept))
    try
        for part in Iterators.partition(eachindex(kept), s.rows_per_batch)
            columns = [reduce(vcat, (last(kept[r]).columns[k] for r in part)) for k in eachindex(t.schema.variables)]
            RetrievalIO.write_rows!(w, RetrievalIO.RowBatch(collect(part), columns))
        end
        RetrievalIO.finalize!(w)
    catch
        RetrievalIO.abort!(w)
        rethrow()
    end
    return length(kept)
end

#### Row counts known before the run

"""Number of acquisition slots a run delivers, in delivery order."""
function expected_soundings(r, path::AbstractString)
    h5open(path, "r") do f
        haskey(f, "soundings") ? length(keys(f["soundings"]::Group)) : 1
    end
end
function expected_soundings(r, input::OCOInput)
    if isnothing(input.frames) || isnothing(input.footprints)
        grid = h5open(f -> size(f[OCO_L1B_SOUNDING_ID_PATH]::Dataset), input.l1b, "r")
        footprints = something(input.footprints, 1:grid[1])
        frames = something(input.frames, 1:grid[2])
        return length(frames) * length(footprints)
    end
    return length(input.frames) * length(input.footprints)
end
