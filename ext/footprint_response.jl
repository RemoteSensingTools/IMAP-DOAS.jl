# CUDA footprint quadrature: the detector convolution evaluated per footprint on the
# device (`NVIDIA(FootprintConvolution())`), an alternative to the sparse response matrix.

"""
    FootprintResponse(offsets, first_sample, weights, nfine)

Detector rows of one footprint's measured line shape, packed for the footprint
kernel. Pixel `p` integrates `weights[offsets[p]:offsets[p+1]-1]` against the
fine samples starting at `first_sample[p]`:

    y[p] = Σₖ weights[offsets[p]+k] · spectrum[first_sample[p]+k]

This is row `p` of the response matrix `R` (detector × fine wavelength, each
row of unit sum: InstrumentOperator normalizes the rows when it prepares the
compact ILS, and `NormalizedILS` only checks the sums here), stored without column indices
because the row covers one contiguous run of fine samples. `nfine` is the
length of the fine grid.
"""
struct FootprintResponse{I,W}
    offsets::I
    first_sample::I
    weights::W
    nfine::Int
end

IMAPDOAS.convolution_of(::FootprintResponse) = FootprintConvolution()

# First fine sample of each detector row of `rows` (the transposed response,
# one column per pixel), or `nothing` when a row has a gap in its support.
function contiguous_row_starts(rows::SparseMatrixCSC)
    indices = rowvals(rows)
    starts = ones(Int32, size(rows,2))
    for pixel in eachindex(starts)
        span = nzrange(rows, pixel)
        isempty(span) && continue
        starts[pixel] = indices[first(span)]
        all(k -> indices[k] == starts[pixel] + (k-first(span)), span) || return nothing
    end
    return starts
end

footprint_response(backend, R, rows, ::Nothing) = IMAPDOAS.to_backend(backend, R)
footprint_response(backend, R, rows, starts::Vector{Int32}) =
    FootprintResponse(CuArray(Int32.(rows.colptr)), CuArray(starts), CuArray(nonzeros(rows)), size(R,2))

"""
    backend_response(::NVIDIA{FootprintConvolution}, instrument, response, λ, d)

Device operator of a cached native Float32 response for the footprint kernel.
The kernel needs every detector row to cover one contiguous run of fine
samples and the launch grid to hold one row per pixel. A response outside
those limits is uploaded as a cuSPARSE matrix instead: the same operator with
a different summation order. Other precisions and responses select the sparse
product by dispatch (the generic `backend_response`).
"""
function IMAPDOAS.backend_response(backend::NVIDIA{FootprintConvolution}, instrument,
        response::IMAPDOAS.CachedNativeResponse{<:SparseMatrixCSC{Float32}}, λ, d)
    R = response.matrix
    size(R) == (length(d), length(λ)) || throw(DimensionMismatch("ILS must be detector × fine wavelength"))
    if length(d) > IMAPDOAS.CUDA_MAX_GRID_ROWS || max(length(λ), length(nonzeros(R))) > IMAPDOAS.FOOTPRINT_MAX_INDEX
        return IMAPDOAS.to_backend(backend, R)
    end
    rows = copy(transpose(R))
    return footprint_response(backend, R, rows, contiguous_row_starts(rows))
end

# Line-search trial of the batched solver: the per-sounding status and
# acceptance arrays that let the kernel skip settled soundings, or no trial.
trial_soundings(::Nothing, nsources, ncolumns) = (nothing, nothing)
function trial_soundings(trial, nsources, ncolumns)
    (; status, accepted) = trial
    nsources > 0 && length(status) == length(accepted) && nsources*length(status) == ncolumns ||
        throw(DimensionMismatch("each sounding needs one group of source columns"))
    return status, accepted
end

# Whether spectrum `source` is convolved. Without a trial every spectrum is.
# In a line search only soundings that are still active and whose trial step
# has not been accepted need a new model; each owns `nsources` adjacent columns.
@inline convolves(::Nothing, accepted, nsources, source) = true
@inline function convolves(status, accepted, nsources, source)
    sounding = (source-Int32(1)) ÷ nsources + Int32(1)
    return @inbounds status[sounding] == IMAPDOAS.OE.BatchActive && !accepted[sounding]
end

IMAPDOAS.convolve_response!(out, R::FootprintResponse, spectra) =
    IMAPDOAS.convolve_response!(out, R, spectra, nothing, 1)

"""
    convolve_response!(out, R::FootprintResponse, spectra, trial, nsources)

Integrate every column of `spectra` (fine sample × spectrum) over the detector
rows of `R` into `out` (pixel × spectrum), in Float32 on the device. `trial`
is `nothing` or the solver's line-search state with one status per sounding;
each sounding owns `nsources` adjacent columns, and columns of settled
soundings keep their previous values. The element types must agree, so a
Float64 spectrum cannot reach the Float32 kernel.
"""
function IMAPDOAS.convolve_response!(out::AbstractMatrix{Float32}, R::FootprintResponse{<:Any,<:AbstractVector{Float32}},
        spectra::AbstractMatrix{Float32}, trial, nsources)
    npixel = length(R.offsets)-1
    size(spectra,1) == R.nfine && size(out) == (npixel, size(spectra,2)) ||
        throw(DimensionMismatch("ILS and spectrum dimensions disagree"))
    isempty(out) && return out
    status, accepted = trial_soundings(trial, nsources, size(out,2))
    warps = Int(IMAPDOAS.FOOTPRINT_WARPS_PER_BLOCK)
    CUDA.@cuda threads=(Int(IMAPDOAS.CUDA_WARP_LANES),warps) blocks=(cld(size(out,2),warps),npixel) footprint_convolution_kernel!(
        out, R.offsets, R.first_sample, R.weights, spectra, status, accepted, Int32(nsources))
    return out
end

IMAPDOAS.convolve_response!(out, R::FootprintResponse, spectra, trial, nsources) =
    throw(ArgumentError("the footprint kernel integrates Float32 spectra into Float32 pixels; got " *
                        "$(eltype(spectra)) spectra, $(eltype(R.weights)) weights and $(eltype(out)) output"))

# One warp integrates one spectrum (or derivative) against one detector row:
# lane ℓ sums every `CUDA_WARP_LANES`-th product starting at weight ℓ, then the
# lanes are added pairwise by warp shuffles. `FOOTPRINT_WARPS_PER_BLOCK` warps
# in a block read the same weights for neighbouring spectra. Block y is the
# pixel; block x and thread y give the spectrum; thread x is the lane.
function footprint_convolution_kernel!(out, offsets, first_sample, weights, spectra, status, accepted, nsources)
    pixel = CUDA.blockIdx().y
    source = (CUDA.blockIdx().x-Int32(1))*IMAPDOAS.FOOTPRINT_WARPS_PER_BLOCK + CUDA.threadIdx().y
    source > size(out,2) && return
    convolves(status, accepted, nsources, source) || return
    lane = CUDA.threadIdx().x-Int32(1)
    @inbounds begin
        lo = offsets[pixel]
        hi = offsets[pixel+Int32(1)]
        shift = first_sample[pixel]-lo
        integral = zero(eltype(out))
        k = lo+lane
        while k < hi
            integral = muladd(weights[k], spectra[k+shift,source], integral)
            k += IMAPDOAS.CUDA_WARP_LANES
        end
        for step in IMAPDOAS.CUDA_WARP_REDUCTION_STEPS
            integral += CUDA.shfl_down_sync(IMAPDOAS.CUDA_FULL_WARP_MASK, integral, step)
        end
        lane == 0 && (out[pixel,source] = integral)
    end
    return
end
