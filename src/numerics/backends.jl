# Compute backends (`CPU`, `NVIDIA`) and the detector-convolution method on NVIDIA.

"""
    ComputeBackend

Where a run's forward model and solver execute: `CPU()` or `NVIDIA()`. A run
selects one with the run key `backend` (`BACKENDS` in
`src/io/recipe_labels.jl`). The methods a backend has, and which of them have
a default on `ComputeBackend`, are listed in AGENTS.md ("A new compute
backend").
"""
abstract type ComputeBackend end

"""Ordinary Julia array execution."""
struct CPU <: ComputeBackend end

"""
    DetectorConvolution

How a CUDA run integrates fine-grid spectra over each detector pixel's
instrument line shape, `y[pixel] = Σₖ R[pixel,k] · spectrum[k]`. The choices
apply the same operator `R` and differ only in the order of the Float32
summation, so their results agree to rounding.

Each run counts the device response operators it builds by the convolution
that integrates them (`detector_convolution_<name>_responses`, see
`ConvolutionTally`). To add a convolution:

1. define a subtype, give it a `convolution_name` (its label in product
   attributes) and add it to `DETECTOR_CONVOLUTIONS` and to `BACKENDS` in
   `src/io/recipe_labels.jl`;
2. add a `backend_response` method for `NVIDIA{<:YourConvolution}` that
   returns its device operator, a `convolve_response!` method for that
   operator, and a `convolution_of` method that labels the operator with the
   subtype (see `ext/footprint_response.jl`).
"""
abstract type DetectorConvolution end

"""
    SparseConvolution()

Multiply by the response as a cuSPARSE CSR matrix. It handles every response
(any precision, rows with gaps) and is the default (`backend = "cuda"`).
"""
struct SparseConvolution <: DetectorConvolution end

"""
    FootprintConvolution()

Integrate each pixel's tabulated line shape with a dedicated CUDA kernel
(`backend = "cuda_footprint"`). It needs a cached native Float32 response whose
rows each cover one contiguous run of fine samples. Native responses are
cached only when soundings are fitted in batches (`sounding_batch_size` > 1),
so a run with batch size 1 uses the sparse product throughout. So does a
recipe with walking priors, whose soundings are fitted one at a time whatever
`sounding_batch_size` says. Any other
response uses the sparse product instead, and the product attributes count
both (see `detector_convolution_counts`).
"""
struct FootprintConvolution <: DetectorConvolution end

"""
    NVIDIA(detector_convolution=SparseConvolution())

Run on CUDA. `detector_convolution` selects how fine-grid spectra are
integrated over the detector pixels (see [`DetectorConvolution`](@ref)).
"""
struct NVIDIA{C<:DetectorConvolution} <: ComputeBackend
    detector_convolution::C
end
NVIDIA() = NVIDIA(SparseConvolution())

"""Label of a detector convolution in product attributes."""
convolution_name(::SparseConvolution) = "cusparse"
convolution_name(::FootprintConvolution) = "footprint_kernel"

"""Every detector convolution. A run's product counts each, zero when unused."""
const DETECTOR_CONVOLUTIONS = (SparseConvolution(), FootprintConvolution())

"""
    convolution_of(operator) -> DetectorConvolution

The convolution that integrates a device response operator returned by
`backend_response`: a sparse matrix product unless the operator's type says
otherwise (the footprint kernel's packed operator, `ext/footprint_response.jl`).
"""
convolution_of(operator) = SparseConvolution()
