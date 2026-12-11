module IMAPDOASCUDAExt

using CUDA: CUDA, CuArray
using IMAPDOAS: IMAPDOAS, NVIDIA, FootprintConvolution
using SparseArrays: SparseMatrixCSC, nzrange, nonzeros, rowvals

@static if isdefined(CUDA, :cuSPARSE)
    using CUDA.cuSPARSE: CuSparseMatrixCSR
else
    using CUDA.CUSPARSE: CuSparseMatrixCSR
end

IMAPDOAS.model_backend(a::CuArray) = IMAPDOAS.KA.get_backend(a)

IMAPDOAS.to_backend(::NVIDIA, a::AbstractArray) = CuArray(a)
IMAPDOAS.to_backend(::NVIDIA, a::CuArray) = a
IMAPDOAS.to_backend(::NVIDIA, a::SparseMatrixCSC{T}) where {T} = CuSparseMatrixCSR{T}(a)

include("footprint_response.jl")

end
