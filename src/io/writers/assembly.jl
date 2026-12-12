# Row assembly of the columnar product.
#
# The calling task (`write_sounding!`) keeps a light record of each delivered
# sounding (`PendingSounding`), assigns its prior-audit codes in delivery
# order and queues each full batch of rows (`PendingRows`). The writer tasks
# assemble a batch into row buffers (`Assembler`) and write it. Delivered
# soundings are not modified afterwards (each fit owns its arrays), so a
# batch can be assembled on any task; what a batch adds to the product
# besides its rows (violations, sampled spectra) is merged in an order-free
# way, so the product does not depend on the number of writer tasks.

#### Records of a delivered sounding

"""The sounding-level fields of a scene that the product holds, and its location in the input's L1B fields (`read_l1b`)."""
sounding_record(scene, l1b=nothing) = (; scene.sounding_id, scene.frame, scene.footprint, scene.quality_flag, scene.status,
                                       scene.is_fire, l1b=l1b_location(l1b, scene))

"""
What the columnar writer reads of a prepared window: its identity, detector
metadata and references to its per-detector arrays. The window's optics
(cross sections, layer profiles) are not referenced, so pending batches hold
little memory.
"""
window_record(w) = (; id=w.window.id, pixel=w.pixel, flag=w.flag, y=w.y, noise=w.noise, spike=w.spike, channels=length(w.detector_offset_nm),
    native_band=w.native_band, radiance_scale=w.radiance_scale, surface_pressure_hpa=w.surface_pressure_hpa,
    h2o_anchor_kg_m2=w.h2o_anchor_kg_m2, surface_emission=!isnothing(w.surface_optical_depth), effective=effective_reflector(w),
    detector_factor=detector_sample_factor(w.window.polynomial.basis), detector_ids=w.detector_ids, ref_nm=detector_wavelengths(Float64(w.center_nm), w.detector_offset_nm),
    scene_sif_shape=scene_sif_shape(w.window.emission, w.window.sif_shape, w))
# Whether the HDF5 product stores a scene SIF shape for this window (`write_fit_sif_shape`).
scene_sif_shape(plane, shape, w) = SCENE_SIF_SHAPE_NONE
scene_sif_shape(::Union{ApparentSIF,SurfaceSIF}, ::Nothing, w) = all(isone, w.emission_shape) ? SCENE_SIF_SHAPE_NONE : SCENE_SIF_SHAPE_TABULATED
# The detector wavelengths `ref + d` as the HDF5 product computes them, without holding the prepared window.
detector_wavelengths(ref, d) = lazymap(x -> ref + Float64(x), d)

"""The window records of one fit group, held by reference so that they pass a function barrier without a copy."""
mutable struct WindowSet{T}
    const records::T
end
window_groups(groups::PreparedWindowGroups) = groups.windows
window_groups(groups::Tuple) = groups
window_records(scene) = map(group -> WindowSet(map(window_record, group)), window_groups(scene.groups))

"""One delivered sounding waiting for its batch: its records, fit results and derived products."""
struct PendingSounding{S,W,R,P}
    scene::S
    windows::W
    results::R
    products::P
    code_start::Int                # prior-audit codes of this sounding start after this many codes of the batch
end

"""Consecutive product rows `first:last` and the soundings delivered for them so far."""
struct PendingRows
    first::Int
    last::Int
    soundings::Vector{Any}         # PendingSounding of each row, in row order
    codes::Vector{UInt32}          # prior-audit codes, sounding after sounding (`register_codes!`)
end
PendingRows(first, last) = PendingRows(first, last, sizehint!(Any[], last - first + 1), UInt32[])
next_row(p::PendingRows) = p.first + length(p.soundings)
isfull(p::PendingRows) = next_row(p) > p.last

"""Prior-audit labels of one trace row, in `PRIOR_SOURCE_FIELDS` order."""
prior_source_labels(t) = map(f -> getproperty(t, f), PRIOR_SOURCE_FIELDS)

"""
Assign the prior-audit codes of a sounding in the order `write_prior_trace`
assigns them (every fit, row by row), so that a columnar product and the
HDF5 product of the same run share their codes; keep the codes of each
group's first fit (the one columnar products hold). The codes are assigned
also when the prior trace is omitted: they make the run attribute
`prior_audit_sources`, shared with the HDF5 product.
"""
function register_codes!(codes, sources, results)
    for result in results
        register_group_codes!(codes, sources, result.fits)
    end
    return codes
end
function register_group_codes!(codes, sources, fits)
    for (j, fit) in pairs(fits), t in fit.prior_trace, label in prior_source_labels(t)
        code = get!(() -> UInt32(length(sources) + 1), sources, label)
        j == firstindex(fits) && push!(codes, code)
    end
    return codes
end

#### Assembly on the writer tasks

"""Spectra kept for the spectra table: the systematic sample, and the capped triggered sample."""
struct SpectraSample
    systematic::Vector{Pair{Int,RetrievalIO.RowBatch}}
    triggered::Vector{Tuple{UInt64,Int,RetrievalIO.RowBatch}}
end
SpectraSample() = SpectraSample(Pair{Int,RetrievalIO.RowBatch}[], Tuple{UInt64,Int,RetrievalIO.RowBatch}[])

"""What the batches add to the product besides their rows, merged under `lock`."""
struct BatchOutcomes
    lock::ReentrantLock
    violations::Violations
    spectra::SpectraSample
    triggered_candidates::Base.RefValue{Int}     # rows the triggered sample chose from (inclusion probability = kept / this)
    violation_rows::Base.RefValue{Int}           # rows with at least one schema violation
    violation_soundings::Vector{Pair{Int,Int64}} # row => sounding ID, the smallest rows (`ViolationSoundings` only)
end
BatchOutcomes() = BatchOutcomes(ReentrantLock(), Violations(), SpectraSample(), Ref(0), Ref(0), Pair{Int,Int64}[])

"""
Turns a `PendingRows` batch into the `RetrievalIO.RowBatch` of the main table
(the writer tasks' `assemble`). Mutable only so that it crosses the per-row
function barrier by reference: as an immutable struct the whole declared
description (stored inline) would be copied to the heap for every row.
"""
mutable struct Assembler{D<:ProductDescription,P<:SpectraPolicy,V<:ViolationRecord}
    const description::D
    const spectra::P
    const violations::V              # what is kept of the soundings behind violations
    const outcomes::BatchOutcomes
    const main_names::Set{String}    # variables of the main table (spectra-table violations of these are counted there)
end
Assembler(d::ProductDescription, spectra, violations, outcomes) =
    Assembler(d, spectra, violations, outcomes, Set(v.name for v in d.main.schema.variables))
(a::Assembler)(p::PendingRows) = assemble(a, p)

"""Index buffers reused by every row of one batch."""
struct RowWorkspace
    groups::Vector{GroupWorkspace}   # per declared group
    matches::Vector{Int}             # declared group of each fit group of the row (0: none)
    code_starts::Vector{Int}         # first prior-audit code of each fit group of the row
end
RowWorkspace(d::ProductDescription) = RowWorkspace([GroupWorkspace() for _ in d.groups], Int[], Int[])

"""
Where one row goes and what its fill reads besides the sounding: passed by
reference through the per-row and per-group function barriers, so that
crossing them allocates nothing.
"""
mutable struct FillContext{D<:ProductDescription}
    const description::D
    const workspace::RowWorkspace
    const violations::Violations
    const codes::Vector{UInt32}
    const batch::RetrievalIO.RowBatch
    const schema::RetrievalIO.ProductSchema
    j::Int                         # row of the batch
    row::Int                       # product row
    group::Int                     # declared group being filled
    code_offset::Int               # its first prior-audit code
end
FillContext(d::ProductDescription, w, x, codes, b, schema) = FillContext(d, w, x, codes, b, schema, 0, 0, 0, 0)

function assemble(a::Assembler, p::PendingRows)
    t = a.description.main
    b = RetrievalIO.RowBatch(t.schema, p.first:next_row(p)-1)
    c = FillContext(a.description, RowWorkspace(a.description), Violations(), p.codes, b, t.schema)
    for (j, s) in enumerate(p.soundings)
        c.j, c.row = j, p.first + j - 1
        assemble_row!(a, c, s)
    end
    lock(() -> merge_violations!(a.outcomes.violations, c.violations), a.outcomes.lock)
    return b
end

# One dynamic dispatch per row (the sounding's types), then per fit group (`fill_group!`).
function assemble_row!(a::Assembler, c::FillContext, s::PendingSounding)
    seen = violation_count(c.violations)
    match_groups!(c.workspace, a.description, s, c.violations, c.row)
    sv = SoundingView(s.scene, s.results, s.products)
    fill_row!(c, a.description.main, sv, s)
    keep_spectra!(a, a.spectra, c, sv, s)
    violation_count(c.violations) > seen && keep_violation_row!(a.violations, a.outcomes, c.row, s.scene.sounding_id)
    return nothing
end
"""Count a row with violations; `ViolationSoundings` also keeps its sounding ID (the `VIOLATION_SOUNDINGS_CAP` smallest rows)."""
keep_violation_row!(::CountViolations, o::BatchOutcomes, row, id) = lock(() -> (o.violation_rows[] += 1), o.lock)
function keep_violation_row!(::ViolationSoundings, o::BatchOutcomes, row, id)
    lock(o.lock) do
        o.violation_rows[] += 1
        keep_smallest!(o.violation_soundings, VIOLATION_SOUNDINGS_CAP, row => Int64(id), first)
    end
    return nothing
end

"""
The declared group of each fit group of a sounding and where its prior-audit
codes start. A fit group the description does not declare, or more than one
spectrum per scene, is a violation (recorded once per row).
"""
function match_groups!(w::RowWorkspace, d::ProductDescription, s::PendingSounding, x::Violations, row)
    resize!(w.matches, length(s.results))
    resize!(w.code_starts, length(s.results))
    offset = s.code_start
    for (k, result) in enumerate(s.results)
        w.code_starts[k] = offset
        w.matches[k] = match_group(d, result.windows, length(result.fits), x, row)
        isempty(result.fits) || (offset += length(PRIOR_SOURCE_FIELDS) * length(first(result.fits).prior_trace))
    end
    return w
end
function match_group(d::ProductDescription, windows, nfits, x::Violations, row)
    i = findfirst(g -> g.windows == windows, d.groups)
    if isnothing(i)
        name = join(windows, FIT_GROUP_SEPARATOR)
        violation!(x, string(name, COLUMNAR_NAME_SEPARATOR, "fit_present"), row, "fit group $name is not declared")
        return 0
    end
    nfits <= 1 || violation!(x, group_column(d.groups[i], "fit_present"), row,
        "$nfits spectra in one scene; columnar products hold one per scene (the first is written)")
    return nfits == 0 ? 0 : i
end

"""Fill row `c.j` of `c.batch` (a batch of table `t`) from one sounding."""
function fill_row!(c::FillContext, t::TableDescription, sv::SoundingView, s::PendingSounding)
    store_slots!(c.batch, c.schema, c.j, t.sounding.slots, sv, nothing, c.violations, c.row)
    for (k, result) in enumerate(s.results)
        i = c.workspace.matches[k]
        i == 0 && continue
        c.group, c.code_offset = i, c.workspace.code_starts[k]
        fill_group!(c, t.groups[i], result.fits, s.windows[k])
    end
    return c
end

# Function barrier: everything below is specialised on the fit, its windows and the group's columns.
function fill_group!(c::FillContext, slots::Slots, fits, windows::WindowSet)
    isempty(slots.slots) && return nothing
    g = c.description.groups[c.group]
    v = fit_view!(c.workspace.groups[c.group], g, first(fits), windows.records, c.codes, c.code_offset)
    store_slots!(c.batch, c.schema, c.j, slots.slots, v, g, c.violations, c.row)
    return nothing
end

#### Sampled spectra

keep_spectra!(a::Assembler, ::Union{NoSpectra,AllSpectra}, c, sv, s) = nothing
function keep_spectra!(a::Assembler, p::SampledSpectra, c::FillContext, sv, s)
    any(!iszero, c.workspace.matches) || return nothing
    row = c.row
    reason = selection_reason(p, s.scene, s.results, row)
    reason == 0 && return nothing
    t = a.description.spectra
    b = RetrievalIO.RowBatch(t.schema, [row])
    # Values copied from the main table that do not fit are counted there, once.
    x = Violations()
    fill_row!(FillContext(c.description, c.workspace, x, c.codes, b, t.schema, 1, row, 0, 0), t, sv, s)
    merge_violations!(c.violations, x; skip=a.main_names)
    RetrievalIO.set_row!(b, t.schema, SPECTRA_ROW_INDEX_VARIABLE, 1, Int32(row - 1))
    RetrievalIO.set_row!(b, t.schema, SPECTRA_SELECTION_VARIABLE, 1, reason)
    kept = a.outcomes.spectra
    lock(a.outcomes.lock) do
        if always_kept(reason)
            push!(kept.systematic, row => b)
        else
            a.outcomes.triggered_candidates[] += 1
            keep_triggered!(kept.triggered, p.triggered_cap, (spectra_selection_hash(selection_key(s.scene, row)), row, b))
        end
    end
    return nothing
end
