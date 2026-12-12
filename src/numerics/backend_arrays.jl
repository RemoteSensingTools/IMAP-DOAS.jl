# Host and device arrays: `to_backend` (host array → backend array), `model_backend`
# (the KernelAbstractions backend of an array) and the per-sounding indexing of stacked inputs.

"""
    to_backend(backend, a)

The host array `a` on the arrays of `backend`: `a` itself on the CPU, a device
copy on CUDA (defined by the CUDA extension, `ext/IMAPDOASCUDAExt.jl`).
"""
to_backend(::CPU, a) = a
function to_backend(::NVIDIA, a)
    throw(ArgumentError("load CUDA in the active Julia environment to select backend=cuda"))
end

"""
    model_backend(array)

The KernelAbstractions backend that launches kernels on `array`: `KA.CPU()`
for host arrays; the CUDA extension adds its device arrays.
"""
model_backend(::Array) = KA.CPU()
model_backend(x::Union{SubArray,Base.ReshapedArray}) = model_backend(parent(x))

# A design either shares one atmosphere across its sounding columns or stacks
# independently prepared soundings. Stacked inputs carry the sounding as their
# last axis. Their padded spectral grids record the length used by each sounding.
@inline at_sounding(x::AbstractVector,i,b) = x[i]
@inline at_sounding(x::AbstractMatrix,i,b) = x[i,b]
@inline at_sounding(x::AbstractMatrix,i,j,b) = x[i,j]
@inline at_sounding(x::AbstractArray{<:Any,3},i,j,b) = x[i,j,b]
@inline sounding_grid(grid::AbstractVector,::Nothing,b) = grid
@inline sounding_grid(grid::AbstractMatrix,lengths,b) = @inbounds view(grid,1:lengths[b],b)
