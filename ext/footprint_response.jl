"""Packed detector rows of a single footprint's measured line shape, in fine-grid order."""
struct FootprintResponse{I,W}
    offsets::I
    first_sample::I
    weights::W
    nfine::Int
end

function IMAPDOAS.backend_response(backend::NVIDIA, instrument,
        response::IMAPDOAS.CachedNativeResponse{<:SparseMatrixCSC{Float32}}, λ, d)
    R = response.matrix
    size(R) == (length(d), length(λ)) || throw(DimensionMismatch("ILS must be detector × fine wavelength"))
    if !backend.footprint_convolution || length(d) > 65535 ||
            max(length(λ), length(nonzeros(R))) > typemax(Int32)-32
        return IMAPDOAS.to_backend(backend, R)
    end
    rows = copy(transpose(R))
    indices = rowvals(rows)
    starts = ones(Int32, length(d))
    for pixel in eachindex(starts)
        span = nzrange(rows, pixel)
        isempty(span) && continue
        starts[pixel] = indices[first(span)]
        all(k -> indices[k] == starts[pixel] + (k-first(span)), span) ||
            return IMAPDOAS.to_backend(backend, R)
    end
    return FootprintResponse(CuArray(Int32.(rows.colptr)), CuArray(starts),
                             CuArray(nonzeros(rows)), size(R,2))
end

IMAPDOAS.convolve_response!(out, R::FootprintResponse, spectra) =
    IMAPDOAS.convolve_response!(out, R, spectra, nothing, 1)

function IMAPDOAS.convolve_response!(out, R::FootprintResponse, spectra, trial, nsources)
    npixel = length(R.offsets)-1
    size(spectra,1) == R.nfine && size(out) == (npixel, size(spectra,2)) ||
        throw(DimensionMismatch("ILS and spectrum dimensions disagree"))
    isempty(out) && return out
    status, accepted = isnothing(trial) ? (nothing,nothing) : (trial.status,trial.accepted)
    if !isnothing(trial)
        nsources > 0 && length(status) == length(accepted) && nsources*length(status) == size(out,2) ||
            throw(DimensionMismatch("each sounding needs one group of source columns"))
    end
    CUDA.@cuda threads=(32,8) blocks=(cld(size(out,2),8),npixel) footprint_convolution_kernel!(
        out, R.offsets, R.first_sample, R.weights, spectra, status, accepted, Int32(nsources))
    return out
end

# One warp integrates one spectrum (or derivative) against one detector row.
# Eight warps in a block read the same weights for neighboring source columns.
function footprint_convolution_kernel!(out, offsets, first_sample, weights, spectra, status, accepted, nsources)
    pixel = CUDA.blockIdx().y
    source = (CUDA.blockIdx().x-Int32(1))*Int32(8) + CUDA.threadIdx().y
    source > size(out,2) && return
    if !isnothing(status)
        sounding = (source-Int32(1)) ÷ nsources + Int32(1)
        @inbounds (status[sounding] == IMAPDOAS.OE.BatchActive && !accepted[sounding]) || return
    end
    lane = CUDA.threadIdx().x-Int32(1)
    @inbounds begin
        lo = offsets[pixel]
        hi = offsets[pixel+Int32(1)]
        shift = first_sample[pixel]-lo
        integral = 0f0
        k = lo+lane
        while k < hi
            integral = muladd(weights[k], spectra[k+shift,source], integral)
            k += Int32(32)
        end
        for step in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
            integral += CUDA.shfl_down_sync(0xffffffff, integral, step)
        end
        lane == 0 && (out[pixel,source] = integral)
    end
    return
end
