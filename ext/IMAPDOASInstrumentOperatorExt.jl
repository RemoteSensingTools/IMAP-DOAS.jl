# Package extension loaded with InstrumentOperator: measured OCO instrument line shapes
# and the native OCO L1B/Met reader (oco/reader.jl, oco/windows.jl) behind `prepare(recipe, ::OCOInput)`.

module IMAPDOASInstrumentOperatorExt

import IMAPDOAS as I
import InstrumentOperator as IO
using SparseArrays: SparseMatrixCSC, nzrange, nonzeros, rowvals, sparse

const INSTRUMENT_OPERATOR_SOURCE_SHA256 = I.software_source_sha256(IO)

function I.write_instrument_software_provenance!(attributes)
    attributes["instrument_operator_version"] = string(pkgversion(IO))
    attributes["instrument_operator_source_sha256"] = INSTRUMENT_OPERATOR_SOURCE_SHA256
    return nothing
end

function I.response_matrix(op::IO.CompactVariableKernelInstrument)
    rows,cols = Int[],Int[]
    weights = eltype(op.weights)[]
    for i in eachindex(op.ν_out), k in 1:op.lengths[i]
        push!(rows,i)
        push!(cols,op.first_indices[i]+k-1)
        push!(weights,op.weights[k,i])
    end
    sparse(rows,cols,weights,length(op.ν_out),length(op.ν_in))
end
function I.response_matrix(wavelength_nm,detector_nm,g)
    op = IO.prepare_compact_ils(wavelength_nm,detector_nm,
        Float64.(I.sample(g,"ils_response")),Float64.(I.sample(g,"ils_delta_nm")))
    I.response_matrix(op)
end

# The measured ILS weights can be dotted with a contiguous wavelength
# interval for each detector. Preserve irregular and very uneven sparse grids.
function I.backend_response(::I.CPU,::I.MeasuredResponse,R::SparseMatrixCSC{T},λ::Vector{T},d::Vector{T}) where {T<:Union{Float32,Float64}}
    size(R) == (length(d),length(λ)) || throw(DimensionMismatch("measured ILS must be detector × fine wavelength"))
    rows = copy(transpose(R))
    counts = diff(rows.colptr)
    (isempty(counts) || any(iszero,counts)) && return R
    longest = maximum(counts)
    longest*length(d) <= 2*length(nonzeros(rows)) || return R
    indices = rowvals(rows)
    starts = indices[rows.colptr[1:end-1]]
    for i in eachindex(d)
        span = nzrange(rows,i)
        all(k -> indices[k] == starts[i]+k-first(span),span) || return R
    end
    weights = if all(==(longest),counts)
        reshape(nonzeros(rows),longest,length(d))
    else
        padded = Matrix{T}(undef,longest,length(d))
        for i in eachindex(d)
            copyto!(padded,1+(i-1)*longest,nonzeros(rows),rows.colptr[i],counts[i])
        end
        padded
    end
    return IO.CompactVariableKernelInstrument(weights,starts,counts,λ,d)
end

I.convolve_response!(out,op::IO.CompactVariableKernelInstrument,spectra) =
    IO.conv_spectra!(out,op,op.ν_in,spectra)

# An editable sparse response can use either convolution implementation after
# each edit. Keep that choice within one concrete design field.
const CompactCPUResponse{T,J} = IO.CompactVariableKernelInstrument{T,J,Matrix{T},Vector{J},Vector{T}}

struct EditableMeasuredResponse{T,J}
    operator::Union{SparseMatrixCSC{T,J},CompactCPUResponse{T,J}}
end

function I.design_response(backend::I.CPU,instrument::I.MeasuredResponse,
        R::SparseMatrixCSC{T,J},λ::Vector{T},d::Vector{T}) where {T<:Union{Float32,Float64},J}
    EditableMeasuredResponse{T,J}(I.backend_response(backend,instrument,R,λ,d))
end

@inline I.convolve_response!(out,response::EditableMeasuredResponse,spectra) =
    I.convolve_response!(out,response.operator,spectra)

include("oco/reader.jl")
include("oco/windows.jl")
include("oco/blocks.jl")

# L1B SoundingGeometry/sounding_qual_flag uses zero-based positions. Only these
# unambiguous radiance-calibration, maximum-signal and wrapping bits are local
# to a single band. Global, engineering and unrecognized flags reject the sounding.
const RADIANCE_QUALITY_BITS = ntuple(3) do band
    (UInt64(1) << (15+band)) | (UInt64(1) << (28+band)) | (UInt64(1) << (31+band))
end
function native_quality_ok(selected_bands, flag::UInt64, documented_bits::UInt64)
    iszero(flag & ~documented_bits) || return false
    return all(b -> iszero(flag & RADIANCE_QUALITY_BITS[b]),selected_bands)
end

# The queue owns every outstanding task. A whole-orbit @sync would retain each
# completed task and its spectrum until the very last sounding.
function deliver_in_order(deliver, start_job, slots, workers)
    pending = sizehint!(Task[],workers)
    function deliver_oldest!()
        result = fetch(first(pending))   # keep a waiting task owned during interruption
        popfirst!(pending)
        deliver(result)
    end
    try
        for slot in slots
            length(pending) == workers && deliver_oldest!()
            push!(pending,start_job(slot))
        end
        while !isempty(pending)
            deliver_oldest!()
        end
    finally
        # An input, fit or writer failure still joins every running worker.
        isempty(pending) || Base.waitall(pending;failfast=false,throw=false)
    end
    return nothing
end

"""
    shares_responses(backend, chunk) -> Bool

Whether a run's soundings share one read-only response per footprint and
window: always on the CPU, which prepares the operator once; on CUDA only
when soundings are fitted in chunks (`chunk` is not `nothing`), which share
one device copy. CUDA soundings fitted one at a time upload their own.
"""
shares_responses(::I.ComputeBackend,chunk) = true
shares_responses(::I.NVIDIA,::Nothing) = false

"""
    default_preparation_workers(backend, chunk, threads)

Scene-preparation tasks when the input does not set `oco.workers`: every
thread on the CPU; on CUDA without chunks one, because each worker also fits
its own scene; with chunks, workers only prepare scenes, within the bounded
default `NVIDIA_PREPARATION_WORKERS`.
"""
default_preparation_workers(::I.ComputeBackend,chunk,threads) = threads
default_preparation_workers(::I.NVIDIA,::Nothing,threads) = 1
default_preparation_workers(::I.NVIDIA,chunk,threads) = I.NVIDIA_PREPARATION_WORKERS

"""
    preparation_slots(layer_optics, sources, workers)

Prepared sources for each of `workers` scene-preparation tasks. Batched layer
sums accumulate ABSCO table corners in scratch memory that only one task may
use at a time, so each worker receives its own `AA.AbscoCornerWorkspace`.
Other optical-depth methods share `sources` unchanged. A new layer-optics
method that needs scratch per worker adds a method here.
"""
preparation_slots(layer_optics,sources,workers) = fill(sources,workers)
preparation_slots(::I.BatchedLayerOptics,sources,workers) =
    [(; sources...,corner_workspace=I.AA.AbscoCornerWorkspace()) for _ in 1:workers]

function I.visit_native_scenes(f, run, input::I.OCOInput; worker=_ -> identity,measure=I.unmeasured,
        check_selection=I.no_selection_check, cache_instrument_response=false, chunk=nothing,
        reads::NativeReads=BlockReads())
    recipe = run.recipe
    recipe.solar isa Union{I.ToonSolar,I.TabulatedSolar,I.SolarBands,I.SolarSplineBands} ||
        throw(ArgumentError("native OCO requires a Toon or tabulated solar source, or a saved solar spline"))
    for w in recipe.windows
        w.path isa I.ReflectedSun || throw(ArgumentError("native OCO requires reflected_sun"))
        states = I.window_states(recipe,w)
        input.atmosphere isa I.ArchivedOCOAtmosphere && any(s -> s.kind isa I.ReflectorPressure,states) &&
            throw(ArgumentError("oco_v42_4 atmosphere is incompatible with a fitted reflecting boundary"))
        for gas in native_absorbers(w,states)
            provider = get(recipe.spectroscopy,gas,nothing)
            provider isa Union{I.HitranLines,I.AbscoTable,I.InterpolatedTable} ||
                throw(ArgumentError("native OCO gas $gas requires file-backed spectroscopy"))
            I.native_gas_input(input.gas_vmr,I.GasVMR(gas))
            isotope = I.isotope_for_id(gas)
            if !isnothing(isotope)
                parent = I.gas_id(isotope.gas)
                I.native_gas_input(input.gas_vmr,I.GasVMR(parent))
            end
        end
    end
    with_oco(input) do orbit
        frames = isnothing(input.frames) ? axes(orbit.ids,2) : input.frames
        footprints = isnothing(input.footprints) ? axes(orbit.ids,1) : input.footprints
        all(in(axes(orbit.ids,2)),frames) || throw(ArgumentError("oco.frames outside L1B"))
        all(in(axes(orbit.ids,1)),footprints) || throw(ArgumentError("oco.footprints outside L1B"))
        check_selection(orbit.ids,frames,footprints)
        native = native_transport(recipe.radiative_transfer)
        layer_optics = I.native_layer_optics(run)
        sources = measure(() -> I.prepare_sources(recipe,recipe.spectroscopy,run.backend;measure,native,layer_optics,
                                                  run.precision,run.float32_table_nodes),
            :load_sources)
        # Chunked fits share one device copy of each footprint response.
        reuse_response = cache_instrument_response && native && shares_responses(run.backend,chunk)
        cache = native_detector_cache(run.precision,Val(reuse_response))
        metadata = map(w -> native_window_metadata(recipe,input,w;typed_gas_maps=true),recipe.windows)
        check_native_coverage(recipe,input,orbit,frames,footprints,cache,sources,metadata,run.precision;
                              cache_instrument_response=reuse_response,measure,run.backend)
        # Block reads need the detector pixels each band's windows read.
        pixels() = native_window_pixels(recipe,input,orbit,frames,footprints,cache,run.precision;
                                        cache_instrument_response=reuse_response,measure,run.backend)
        with_native_reads(reads,orbit,frames,footprints,pixels) do source
            selected_bands = Dict{Int,Vector{Int}}()
            function read_inputs(fp,frame)
                block = source(frame)
                id, flag = block.ids[fp,frame], native_quality(block,fp,frame)
                is_fire = id in run.fire_sounding_ids
                try
                    id > 0 || throw(I.InvalidSounding(:missing_id))
                    if !iszero(flag)
                        iszero(flag & ~block.documented_radiance_bits) || throw(I.InvalidSounding(:l1_quality))
                        bands = get!(selected_bands,fp) do
                            cal(b) = native_calibration(block,b,fp)
                            unique([native_band_number(w,cal,native_bands(block)) for w in recipe.windows])
                        end
                        native_quality_ok(bands,flag,block.documented_radiance_bits) || throw(I.InvalidSounding(:l1_quality))
                    end
                    obs = native_coordinates(block,fp,frame)
                    windows = native_windows(recipe,input,block,obs,cache,metadata;
                        precision=run.precision,cache_instrument_response=reuse_response,measure,
                        run.backend)
                    (;windows,frame,fp,id,flag,is_fire)
                catch err
                    err isa I.InvalidSounding || rethrow()
                    I.SpectralScene((),frame,fp,id,flag,err.reason,is_fire)
                end
            end
            function prepare_record(r, prep_sources=sources)
                r isa I.SpectralScene && return r
                try
                    return I.read_sounding_windows(r.windows,recipe,run.precision,r.frame,r.fp,prep_sources;
                                           sounding_id=r.id,quality_flag=r.flag,is_fire=r.is_fire)
                catch err
                    err isa I.InvalidSounding || rethrow()
                    return I.SpectralScene((),r.frame,r.fp,r.id,r.flag,err.reason,r.is_fire)
                end
            end
            # Without chunks, each footprint's worker owns its shift history and
            # carried first guess. With either, keep at most one outstanding job
            # per footprint. Chunks are fitted, and remembered, by one task.
            process = Dict(fp => worker(fp) for fp in footprints)
            threads = Threads.nthreads(:default)
            default_workers = default_preparation_workers(run.backend,chunk,threads)
            workers = min(threads, something(input.workers, default_workers))
            if isnothing(chunk) && I.sequential_footprints(recipe)
                allunique(footprints) || throw(ArgumentError("footprints must be distinct"))
                workers = min(workers,length(footprints))
            end
            read_record(fp,frame) = measure(() -> read_inputs(fp,frame),:native_input)
            prepare_timed(raw, prep_sources=sources) = measure(() -> prepare_record(raw,prep_sources),:prepare_scene)
            if !isnothing(chunk)
                # Workers only prepare scenes. Frames of one footprint are fitted
                # together; this task writes every result in acquisition order.
                # A queue slot is reused only after its prior task has delivered.
                # The returned scene owns its corner weights, independently of scratch.
                slots = preparation_slots(layer_optics,sources,workers)
                I.stream_chunks(f,chunk) do push
                    if workers == 1
                        for frame in frames, fp in footprints
                            push(prepare_timed(read_record(fp,frame),only(slots)))
                        end
                    else
                        function start_prepare((i,(fp,frame)))
                            raw = read_record(fp,frame)
                            prep_sources = slots[mod1(i,workers)]
                            return Threads.@spawn prepare_timed($raw,$prep_sources)
                        end
                        deliver_in_order(push,start_prepare,enumerate(Iterators.product(footprints,frames)),workers)
                    end
                end
            elseif workers == 1
                for frame in frames, fp in footprints
                    f(process[fp](prepare_timed(read_record(fp,frame))))
                end
            else
                # The caller reads NetCDF and writes completed fits in acquisition order.
                # A walking footprint's previous job leaves the queue before its next frame.
                function start_job((fp,frame))
                    raw, transform = read_record(fp,frame), process[fp]
                    return Threads.@spawn $transform(prepare_timed($raw))
                end
                deliver_in_order(f,start_job,Iterators.product(footprints,frames),workers)
            end
        end
    end
end

end
