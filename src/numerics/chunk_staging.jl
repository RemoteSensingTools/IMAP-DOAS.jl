# Reusable host batches of one chunk-fitting task (`ChunkStaging`): the padded per-sounding
# columns and spectral stencils of a stacked design, refilled chunk after chunk and copied to
# the device in one transfer per array.

"""
    StagedVector(backend, T)

A host vector reused from batch to batch and a backend vector at least as long
as the batches uploaded so far. `stage_columns` and `staged_stencils` write a
batch into the host vector's leading part (`leading_array`); `upload!` copies
that part in one transfer and returns a backend array of the batch's shape
that shares the backend vector. Both vectors grow when a batch needs more.
"""
mutable struct StagedVector{T,D<:AbstractVector{T}}
    const host::Vector{T}
    device::D
end
StagedVector(backend::ComputeBackend,host::Vector{T}) where T = StagedVector(host,to_backend(backend,T[]))
StagedVector(backend::ComputeBackend,::Type{T}) where T = StagedVector(backend,T[])

"""The leading `prod(dims)` elements of `v` as an array of `dims`, growing `v` when it is shorter."""
function leading_array(v::Vector,dims::Dims)
    n = prod(dims)
    length(v) < n && resize!(v,n)
    return reshape(view(v,1:n),dims)
end

"""A batch written by `leading_array`: a leading part of a host vector, reshaped."""
const LeadingBatch{T,N} = Base.ReshapedArray{T,N,SubArray{T,1,Vector{T},Tuple{UnitRange{Int}},true}}

"""
    upload!(staged::StagedVector, batch::LeadingBatch)

Copy `batch`, the leading part of `staged.host` written for this batch, to the
backend in one transfer of `length(batch)` elements and return it there with
the same shape. The returned array shares `staged.device` and is valid until
the next upload. When the backend vector must grow, the old one is freed: one
design reads a staged vector at a time, and the previous design has returned
its results before the next one is built.

Backend contract: the copy is ordered on the calling task's stream before any
later kernel that reads it, and the host vector may be rewritten as soon as
`copyto!` returns. CUDA.jl meets both: each task has its own stream, and a copy
from pageable host memory returns once the driver has taken the source. Pinned
host memory would make that copy asynchronous, and reusing the host vector
would then need a synchronization first.
"""
function upload!(staged::StagedVector{T},batch::LeadingBatch{T}) where T
    leading = parent(batch)
    parent(leading) === staged.host && first(only(parentindices(leading))) == 1 ||
        throw(ArgumentError("the batch is not the leading part of this staged vector"))
    n = length(batch)
    if length(staged.device) < n
        free_device!(staged.device)
        staged.device = similar(staged.device,length(staged.host))
    end
    copyto!(staged.device,1,staged.host,1,n)
    return reshape(view(staged.device,1:n),size(batch))
end

"""Free the backend vector of a staged vector; the next upload allocates a new one."""
function release!(staged::StagedVector)
    free_device!(staged.device)
    staged.device = similar(staged.device,0)
    return nothing
end

"""
    stage_columns(staged, backend, T, columns)

`to_backend(backend, stack_columns(T, columns))`, value for value: the padded
columns are written into the reused host vector of `staged` (zeros below each
column) and uploaded in one copy. Without staging (`nothing`, the CPU, where
the stacked matrix is itself the design array) a new matrix is stacked.
"""
stage_columns(::Nothing,backend,::Type{T},columns) where T = to_backend(backend,stack_columns(T,columns))
function stage_columns(staged::StagedVector{T},backend,::Type{T},columns) where T
    batch = leading_array(staged.host,(maximum(length,columns),length(columns)))
    return upload!(staged,fill_columns!(batch,columns))
end

"""
    StencilUpload(backend, F)

The reused host storage (`AA.StencilBatchStorage`) of a batch of spectral
stencils, the ABSCO node indices (`Int32`) and interpolation weights (of
type `F`, the table's value type) that map the table's nodes onto each
sounding's absorption wavelength grid, and the backend vectors its batches
are uploaded to.
"""
struct StencilUpload{F<:AbstractFloat,L<:StagedVector{Int32},W<:StagedVector{F}}
    storage::AA.StencilBatchStorage{F}
    lower::L
    weights::W
end
function StencilUpload(backend::ComputeBackend,::Type{F}) where F<:AbstractFloat
    storage = AA.StencilBatchStorage{F}()
    return StencilUpload(storage,StagedVector(backend,storage.lower),StagedVector(backend,storage.weights))
end
release!(upload::StencilUpload) = (release!(upload.lower); release!(upload.weights))

"""
Adaptor that uploads each array of a stencil batch to the backend vector of
its staged storage. It takes each array whole, before `Adapt` would unwrap
the reshaped leading part of the host vector.
"""
struct StagedUpload{S<:StencilUpload}
    stencils::S
end
Adapt.adapt_structure(u::StagedUpload,x::LeadingBatch{Int32}) = upload!(u.stencils.lower,x)
Adapt.adapt_structure(u::StagedUpload{<:StencilUpload{F}},x::LeadingBatch{F}) where F<:AbstractFloat = upload!(u.stencils.weights,x)
# Any other array would stay on the host and fail only at the kernel launch.
Adapt.adapt_storage(::StagedUpload,x::AbstractArray) =
    throw(ArgumentError("a staged stencil batch must be the leading part of its staged storage, not a $(typeof(x))"))

"""
    StagedStencils(backend)

The stencil batches of one window's stacked designs: one `StencilUpload` for
each weight type, the value type of the window's tables, created at its first
batch.
"""
struct StagedStencils{B}
    backend::B
    uploads::Dict{DataType,StencilUpload}
end
StagedStencils(backend) = StagedStencils(backend,Dict{DataType,StencilUpload}())
release!(staged::StagedStencils) = foreach(release!,values(staged.uploads))

"""The weight type of a vector of single-grid spectral stencils."""
stencil_weight_type(::AbstractVector{<:AA.LinearSpectralStencil{F}}) where F = F
stencil_weight_type(::AbstractVector{<:AA.CatmullRomSpectralStencil{F}}) where F = F

stencil_upload!(staged::StagedStencils,::Type{F}) where F =
    get!(() -> StencilUpload(staged.backend,F),staged.uploads,F)::StencilUpload{F}

"""
    staged_stencils(staged, device, stencils, rows)

`Adapt.adapt(device, AA.batch_stencils(stencils, rows))`, value for value,
built in the reused storage of `staged` for the stencils' weight type and
uploaded in one copy per array. The returned stencil shares the staged
backend vectors, so it is not freed. Without staging (`nothing`) a new batch
is built and moved.
"""
staged_stencils(::Nothing,device,stencils,rows) = Adapt.adapt(device,AA.batch_stencils(stencils,rows))
staged_stencils(staged::StagedStencils,device,stencils,rows) =
    upload_stencils(stencil_upload!(staged,stencil_weight_type(stencils)),stencils,rows)
upload_stencils(upload::StencilUpload,stencils,rows) =
    Adapt.adapt(StagedUpload(upload),AA.batch_stencils!(upload.storage,stencils,rows))

"""Free a stencil batch moved by `staged_stencils` without staging; a staged batch stays."""
release_stencils(::Nothing,stencil) = Adapt.adapt(FreeDeviceArrays(),stencil)
release_stencils(::StagedStencils,stencil) = nothing

"""Adaptor that frees every device array of a structure, such as a spectral stencil, through `Adapt`."""
struct FreeDeviceArrays end
Adapt.adapt_storage(::FreeDeviceArrays,x::AbstractArray) = (KA.unsafe_free!(x); x)

"""
    WindowStaging(backend, T)

The staged vectors of one window's stacked designs in working precision `T`:
its padded absorption and solar wavelength grids, solar spectrum, reflector
pressure edges and spectral stencils. `NO_STAGING` holds `nothing` in every
field: each array of the design is then stacked anew.
"""
struct WindowStaging{V,S}
    absorption_wavelength_nm::V
    solar_wavelength_nm::V
    solar::V
    reflector_edges_hpa::V
    stencils::S
end
WindowStaging(backend,::Type{T}) where T =
    WindowStaging(StagedVector(backend,T),StagedVector(backend,T),StagedVector(backend,T),StagedVector(backend,T),
                  StagedStencils(backend))
const NO_STAGING = WindowStaging(nothing,nothing,nothing,nothing,nothing)
release!(w::WindowStaging) = foreach(release!,(w.absorption_wavelength_nm,w.solar_wavelength_nm,w.solar,
                                               w.reflector_edges_hpa,w.stencils))

"""
    ChunkStaging(backend)

The reused host batches of one chunk-fitting task, one set per window and
working precision (`WindowStaging`). Each fitting task creates its own
(`chunk_staging`) and fits one stacked design at a time, so a batch is
rewritten only after the solve that read it has returned its results. The
task frees the backend vectors when it ends (`release!`).
"""
struct ChunkStaging{B}
    backend::B
    windows::Dict{Tuple{String,DataType},WindowStaging}
end
ChunkStaging(backend) = ChunkStaging(backend,Dict{Tuple{String,DataType},WindowStaging}())
release!(staging::ChunkStaging) = foreach(release!,values(staging.windows))
release!(::Nothing) = nothing

"""
    chunk_staging(backend)

A fitting task's `ChunkStaging` on a device backend; `nothing` on the CPU,
where the stacked host arrays are the design's own arrays.
"""
chunk_staging(backend::ComputeBackend) = ChunkStaging(backend)
chunk_staging(::CPU) = nothing

"""The staged vectors of window `id` in precision `T`, created at its first stacked design; `NO_STAGING` without staging."""
window_staging(::Nothing,id,::Type{T}) where T = NO_STAGING
window_staging(staging::ChunkStaging,id,::Type{T}) where T =
    get!(() -> WindowStaging(staging.backend,T),staging.windows,(id,T))
