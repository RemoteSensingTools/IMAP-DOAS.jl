# Block reads of the per-sounding native OCO fields: whole L1B chunks along the frame
# axis, read ahead into reused buffers on a background task; soundings are then sliced
# from memory and pass through the same arithmetic as the per-sounding reader.

"""
    SoundingReads()
    BlockReads()

How `visit_native_scenes` reads the per-sounding L1B and Met fields of a
selection. `SoundingReads` reads one hyperslab per sounding and field from
the files (the reference reader in reader.jl). `BlockReads`, the default,
reads every field for a block of frames at once: the frames of one HDF5
chunk of the L1B radiance, the footprints in use and, for spectra, only
the pixel chunks the windows need. A background task reads the next block
while the soundings of the current one are prepared. Both give the same
values, bit for bit.
"""
abstract type NativeReads end
struct SoundingReads <: NativeReads end
struct BlockReads <: NativeReads end

"""
In-memory values of one per-sounding file variable for the footprints
`footprints` and frames `frames`, indexed with the file's own indices:
leading axes (level or band) whole, then footprint and frame. `values` is a
reused buffer at least as long as `frames` along its last axis.
"""
struct FieldBlock{T,N}
    values::Array{T,N}
    footprints::UnitRange{Int}
    frames::UnitRange{Int}
end

Base.eltype(::FieldBlock{T}) where T = T
Base.ndims(::FieldBlock{T,N}) where {T,N} = N
@inline function Base.getindex(b::FieldBlock{T,N},I::Vararg{Union{Colon,Integer},N}) where {T,N}
    leading = Base.front(Base.front(I))
    footprint, frame = I[N-1], I[N]
    footprint in b.footprints && frame in b.frames || throw(BoundsError(b,I))
    return b.values[leading...,footprint-first(b.footprints)+1,frame-first(b.frames)+1]
end

"""
In-memory spectra of one per-sounding spectral variable (pixel × footprint ×
frame) for the chunk-aligned pixel ranges `ranges`, one reused buffer each.
Pixels outside the ranges are not read; `native_spectrum` returns them as NaN.
"""
struct SpectralBlock{T}
    pixels::Int
    ranges::Vector{UnitRange{Int}}
    values::Vector{Array{T,3}}
    footprints::UnitRange{Int}
    frames::UnitRange{Int}
end

function native_spectrum(b::SpectralBlock,footprint,frame)
    footprint in b.footprints && frame in b.frames || throw(BoundsError(b,(footprint,frame)))
    i, j = footprint-first(b.footprints)+1, frame-first(b.frames)+1
    spectrum = fill(NaN,b.pixels)
    for (range,values) in zip(b.ranges,b.values)
        for (k,pixel) in enumerate(range)
            spectrum[pixel] = Float64(coalesce(values[k,i,j],NaN))
        end
    end
    return spectrum
end

"""
    chunk_extent(variable, axis, default)

Extent of one HDF5/netCDF chunk of `variable` along `axis` (Julia order), or
`default` for contiguous storage.
"""
function chunk_extent(variable,axis,default)
    storage, sizes = IO.NCDatasets.chunking(variable)
    return storage == :chunked ? Int(sizes[axis]) : default
end

"""
Chunk-aligned ranges of the pixels `pixels` along an axis of `n` entries
stored in chunks of `extent`: whole chunks, adjacent chunks merged.
"""
function chunk_ranges(pixels,extent,n)
    chunks = sort!(unique((p-1) ÷ extent for p in pixels))
    ranges = UnitRange{Int}[]
    for c in chunks
        lo, hi = c*extent+1, min((c+1)*extent,n)
        if !isempty(ranges) && last(last(ranges))+1 == lo
            ranges[end] = first(ranges[end]):hi
        else
            push!(ranges,lo:hi)
        end
    end
    return ranges
end

"""
    native_block_plan(orbit, frames, footprints, extent)

L1B and Met frames of each block, in reading order. Consecutive selected
frames that fall in one chunk of `extent` frames form a block, which reads
their range; its Met range spans the Met frames those soundings match.
"""
function native_block_plan(orbit::NativeOCOOrbit,frames,footprints,extent)
    blocks = Tuple{UnitRange{Int},UnitRange{Int}}[]
    run = Int[]
    function close_run!()
        isempty(run) && return
        located = [orbit.met_location[fp,frame] for frame in run for fp in footprints]
        met = [Tuple(j)[2] for j in located if Tuple(j)[1] > 0]
        push!(blocks,(minimum(run):maximum(run),isempty(met) ? (1:0) : (minimum(met):maximum(met))))
        empty!(run)
    end
    for frame in frames
        !isempty(run) && (frame-1) ÷ extent != (first(run)-1) ÷ extent && close_run!()
        push!(run,frame)
    end
    close_run!()
    return blocks
end

function met_footprints(orbit::NativeOCOOrbit,frames,footprints)
    located = [Tuple(orbit.met_location[fp,frame])[1] for frame in frames for fp in footprints]
    filter!(>(0),located)
    return isempty(located) ? (1:0) : (minimum(located):maximum(located))
end

# Buffers of one block. Footprint ranges are fixed for the run, so the frames
# of a block are a contiguous leading part of each buffer.
field_buffer(::Nothing,footprints,frames) = nothing
field_buffer(variable,footprints,frames) =
    Array{eltype(variable)}(undef,size(variable)[1:end-2]...,length(footprints),frames)
spectral_buffers(variable,ranges,footprints,frames) =
    [Array{eltype(variable)}(undef,length(r),length(footprints),frames) for r in ranges]

fill_field(::Nothing,buffer,footprints,frames) = nothing
function fill_field(variable,buffer,footprints,frames)
    n = ndims(buffer)
    target = view(buffer,ntuple(_ -> Colon(),n-1)...,1:length(frames))
    isempty(frames) || isempty(footprints) ||
        IO.NCDatasets.load!(variable,target,ntuple(_ -> Colon(),n-2)...,footprints,frames)
    return FieldBlock(buffer,footprints,frames)
end
function fill_spectra(variable,ranges,buffers,footprints,frames)
    isempty(frames) && return SpectralBlock(size(variable,1),ranges,buffers,footprints,frames)
    for (range,buffer) in zip(ranges,buffers)
        IO.NCDatasets.load!(variable,view(buffer,:,:,1:length(frames)),range,footprints,frames)
    end
    return SpectralBlock(size(variable,1),ranges,buffers,footprints,frames)
end

"""
    NativeBlockLayout

What a block holds: the L1B and Met footprint ranges of the selection, the
largest block in frames, and for each band in use the chunk-aligned pixel
ranges of its radiance and spike EOF residual.
"""
struct NativeBlockLayout
    footprints::UnitRange{Int}
    met_footprints::UnitRange{Int}
    frames::Int
    met_frames::Int
    radiance_ranges::Dict{Int,Vector{UnitRange{Int}}}
    spike_ranges::Dict{Int,Vector{UnitRange{Int}}}
end

# One reused set of buffers for each field a sounding reads.
function block_buffers(orbit::NativeOCOOrbit,layout::NativeBlockLayout)
    v = orbit.variables
    fps, mfps = layout.footprints, layout.met_footprints
    geometry = map(x -> field_buffer(x,fps,layout.frames),v.geometry)
    meteo = map(x -> field_buffer(x,mfps,layout.met_frames),v.meteo)
    measurements = ntuple(length(v.measurements)) do band
        m = v.measurements[band]
        (isnothing(m) || !haskey(layout.radiance_ranges,band)) && return nothing
        spike = isnothing(m.spike) ? nothing : spectral_buffers(m.spike,layout.spike_ranges[band],fps,layout.frames)
        (; radiance=spectral_buffers(m.radiance,layout.radiance_ranges[band],fps,layout.frames),
           continuum=field_buffer(m.continuum,fps,layout.frames),spike)
    end
    return (; geometry, meteo, measurements)
end

fill_band(::Nothing,variables,band,layout,frames) = variables
fill_band(buffers,variables,band,layout,frames) =
    (; radiance=fill_spectra(variables.radiance,layout.radiance_ranges[band],buffers.radiance,layout.footprints,frames),
       continuum=fill_field(variables.continuum,buffers.continuum,layout.footprints,frames),
       spike=fill_spike(variables.spike,buffers.spike,layout,band,frames))
# An L1B without the spike EOF residual has no spike ranges.
fill_spike(::Nothing,buffers,layout,band,frames) = nothing
fill_spike(variable,buffers,layout,band,frames) =
    fill_spectra(variable,layout.spike_ranges[band],buffers,layout.footprints,frames)

"""
    block_orbit(orbit, layout, buffers, frames, met_frames)

`orbit` with its per-sounding variables replaced by one block read from the
files into `buffers`. Calibration, identifiers and the Met match stay shared,
so the reader functions of reader.jl apply unchanged.
"""
function block_orbit(orbit::NativeOCOOrbit,layout::NativeBlockLayout,buffers,frames,met_frames)
    v = orbit.variables
    geometry = map((x,b) -> fill_field(x,b,layout.footprints,frames),v.geometry,buffers.geometry)
    meteo = map((x,b) -> fill_field(x,b,layout.met_footprints,met_frames),v.meteo,buffers.meteo)
    measurements = ntuple(band -> fill_band(buffers.measurements[band],v.measurements[band],band,layout,frames),
                          length(v.measurements))
    variables = (; geometry, meteo, v.ils, v.noise, v.bands, measurements)
    return NativeOCOOrbit(variables,orbit.ids,orbit.quality,orbit.documented_radiance_bits,
                          orbit.met_location,orbit.calibration,orbit.humidity_field)
end

"""
    native_block_layout(orbit, frames, footprints, pixels)

The block layout of a selection. `pixels[band]` lists the detector pixels the
windows read in each band. Blocks follow the frame chunks of the first band's
radiance (`NATIVE_CONTIGUOUS_BLOCK_FRAMES` frames when it is not chunked).
"""
function native_block_layout(orbit::NativeOCOOrbit,frames,footprints,pixels)
    bands = sort!(collect(keys(pixels)))
    radiance = orbit.variables.measurements[first(bands)].radiance
    extent = chunk_extent(radiance,ndims(radiance),I.NATIVE_CONTIGUOUS_BLOCK_FRAMES)
    plan = native_block_plan(orbit,frames,footprints,extent)
    radiance_ranges, spike_ranges = Dict{Int,Vector{UnitRange{Int}}}(), Dict{Int,Vector{UnitRange{Int}}}()
    for band in bands
        m = orbit.variables.measurements[band]
        span(variable) = chunk_ranges(pixels[band],chunk_extent(variable,1,size(variable,1)),size(variable,1))
        radiance_ranges[band] = span(m.radiance)
        isnothing(m.spike) || (spike_ranges[band] = span(m.spike))
    end
    layout = NativeBlockLayout(minimum(footprints):maximum(footprints),met_footprints(orbit,frames,footprints),
        maximum(b -> length(first(b)),plan),maximum(b -> length(last(b)),plan),radiance_ranges,spike_ranges)
    return layout, plan
end

"""
    with_native_reads(f, reads, orbit, frames, footprints, pixels)

Call `f(source)`, where `source(frame)` returns an orbit whose variables
serve the soundings of `frame`. Frames must be requested in the selection's
order. `SoundingReads` returns `orbit` itself. `BlockReads` reads block after
block on a background task into two reused sets of buffers: while the
caller prepares the soundings of one block, the next is read. `pixels()`
returns the detector pixels of each band that the blocks must hold
(`native_window_pixels`); only `BlockReads` calls it.

The reader task needs no lock of its own: NCDatasets holds one lock around
every netCDF-C call, which serializes its reads with the other tasks' reads
and with the netCDF-4 product writer (RetrievalIO takes the same lock), and
the libhdf5 below netCDF-C, which HDF5.jl shares, is a thread-safe build that
locks every call (test/native_blocks.jl checks both).
"""
with_native_reads(f,::SoundingReads,orbit,frames,footprints,pixels) = f(frame -> orbit)

function with_native_reads(f,::BlockReads,orbit::NativeOCOOrbit,frames,footprints,pixels)
    isempty(frames) && return f(frame -> orbit)
    # Without a footprint to read (no accepted spacecraft velocity) no sounding reads a spectrum.
    read_pixels = pixels()
    isempty(read_pixels) && return f(frame -> orbit)
    layout, plan = native_block_layout(orbit,frames,footprints,read_pixels)
    sets = [block_buffers(orbit,layout) for _ in 1:I.NATIVE_BLOCK_BUFFERS]
    BufferSet = eltype(sets)
    BlockView = typeof(block_orbit(orbit,layout,first(sets),1:0,1:0))
    free = Channel{BufferSet}(length(sets))
    foreach(s -> put!(free,s),sets)
    ready = Channel{Tuple{BlockView,BufferSet,UnitRange{Int}}}(1)
    reader = Threads.@spawn for (block_frames,met_frames) in $plan
        buffers = take!($free)
        put!($ready,(block_orbit($orbit,$layout,buffers,block_frames,met_frames),buffers,block_frames))
    end
    bind(ready,reader)
    current = Ref{Union{Nothing,Tuple{BlockView,BufferSet,UnitRange{Int}}}}(nothing)
    function source(frame)
        block = current[]
        if isnothing(block) || !(frame in block[3])
            isnothing(block) || put!(free,block[2])
            block = current[] = take!(ready)
            frame in block[3] || throw(ArgumentError("native frames must be read in the selection's order"))
        end
        return block[1]
    end
    try
        return f(source)
    finally
        close(free)
        close(ready)
        Base.waitall([reader];failfast=false,throw=false)
    end
end

"""
    native_window_pixels(recipe, input, orbit, frames, footprints, cache, precision; kwargs...)

Detector pixels each band's windows read, over the selected footprints, from
the detectors `native_windows` uses (the cache is filled as it would be).
A footprint without an accepted spacecraft velocity in `frames` is skipped,
as in `check_native_coverage`: its soundings fail before any radiance is read.
"""
function native_window_pixels(recipe,input,orbit,frames,footprints,cache,precision;cache_instrument_response,measure,backend)
    pixels = Dict{Int,Vector{Int}}()
    velocity = orbit.variables.geometry.spacecraft_velocity
    for fp in footprints
        isnothing(native_doppler_bounds(velocity,fp,frames)) && continue
        for window in recipe.windows
            detector = get!(cache,(fp,window.id)) do
                native_detector(window,input,b->native_calibration(orbit,b,fp),native_bands(orbit),fp,precision;
                                cache_instrument_response,measure,backend)
            end
            append!(get!(() -> Int[],pixels,detector.number),detector.pixels)
        end
    end
    foreach(p -> unique!(sort!(p)),values(pixels))
    return pixels
end
