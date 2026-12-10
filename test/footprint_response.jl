using SparseArrays: sparse, SparseMatrixCSC
using CUDA: CuArray
using Test, IMAPDOAS
import CUDA

@testset "measured footprint convolution on CUDA" begin
    ext = Base.get_extension(IMAPDOAS, :IMAPDOASCUDAExt)
    # Two unequal contiguous supports and one empty row; the first stored weight is zero.
    R = sparse([1,1,1,2,2], [2,3,4,1,2], Float32[0,0.25,0.75,0.6,0.4], 3, 5)
    function prepare(R, backend=NVIDIA(footprint_convolution=true))
        cached = IMAPDOAS.CachedNativeResponse(R,R)
        IMAPDOAS.backend_response(backend, nothing, cached, axes(R,2), axes(R,1))
    end
    op = prepare(R)
    @test op isa ext.FootprintResponse
    @test prepare(R, NVIDIA()) isa ext.CuSparseMatrixCSR
    @test prepare(Float64.(R)) isa ext.CuSparseMatrixCSR
    @test prepare(sparse([1,1], [1,3], Float32[0.5,0.5], 1,3)) isa ext.CuSparseMatrixCSR
    x = reshape(Float32.(1:60)./19f0,5,12)
    x[2,1] = NaN32        # explicit zero times NaN participates
    x[5,2] = NaN32        # outside every row's support
    spectra = CuArray(x)
    result = CUDA.zeros(Float32,3,12)
    IMAPDOAS.convolve_response!(result,op,spectra)
    full = Array(result)
    reference = SparseMatrixCSC{Float64,Int}(R) * Float64.(x)
    @test isnan.(full) == isnan.(reference)
    finite = isfinite.(reference)
    @test full[finite] ≈ reference[finite] rtol=2eps(Float32)
    @test all(iszero,full[3,:])
    @test_throws DimensionMismatch IMAPDOAS.convolve_response!(CUDA.zeros(Float32,2,12),op,spectra)
    # A wide measured row spans multiple warp strides and has a partial final stride.
    wide = sparse(ones(Int,77), 3:79, Float32.(1:77)./3003f0, 1, 81)
    signed = reshape(sin.(Float32.(1:729)),81,9)
    integrated = CUDA.zeros(Float32,1,9)
    IMAPDOAS.convolve_response!(integrated,prepare(wide),CuArray(signed))
    @test maximum(abs.(Array(integrated) .- Float64.(wide)*Float64.(signed))) < eps(Float32)
    OE = IMAPDOAS.OE
    status = CuArray([OE.BatchActive, OE.BatchActive, OE.BatchConverged, OE.BatchActive])
    accepted = CuArray([false,true,false,false])
    fill!(result,-99f0)
    IMAPDOAS.convolve_response!(result,op,spectra,(;status,accepted),3)
    trial = Array(result)
    @test isequal(trial[:,[1:3;10:12]],full[:,[1:3;10:12]])
    @test all(==(-99f0),trial[:,4:9])
end
