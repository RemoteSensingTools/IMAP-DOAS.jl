# Detector integration: the instrument response on the chosen backend and its
# application to fine-grid basis columns (`convolve_response!`).

backend_response(backend,w) = backend_response(backend,w.window.instrument,w.response,w.λ,w.detector_offset_nm)
backend_response(backend,instrument,R,λ,d) = to_backend(backend,R)
backend_response(::CPU,instrument,response::CachedNativeResponse,λ,d) = response.operator
backend_response(backend,instrument,response::CachedNativeResponse,λ,d) =
    backend_response(backend,instrument,response.matrix,λ,d)

# Every design of a run builds its response here, so the run counts what each one uses.
design_response(backend,w) = counted_response!(backend,design_response(backend,w.window.instrument,w.response,w.λ,w.detector_offset_nm))
design_response(backend,instrument,R,λ,d) = backend_response(backend,instrument,R,λ,d)

"""
    ConvolutionTally()

Number of device response operators built during one run, by the convolution
that integrates them (`convolution_of`, a `DetectorConvolution`); its label
(`convolution_name`) is applied only in `detector_convolution_counts`. `run_retrieval` sets one for its soundings
(`CONVOLUTION_TALLY`); every design built for them records its operator in
`design_response`, whether it serves a batched solve (one cached operator per
footprint and window, shared by all batches) or a sounding fitted on its own
(one operator per window and fit). Tasks started by the run inherit it.
"""
struct ConvolutionTally
    counts::Dict{DetectorConvolution,Int}
    lock::ReentrantLock
end
ConvolutionTally() = ConvolutionTally(Dict{DetectorConvolution,Int}(),ReentrantLock())

"""The tally of the running `run_retrieval`; `nothing` outside a run, where nothing is counted."""
const CONVOLUTION_TALLY = Base.ScopedValues.ScopedValue{Union{Nothing,ConvolutionTally}}(nothing)

counted_response!(backend,operator) = counted_response!(CONVOLUTION_TALLY[],backend,operator)
counted_response!(::Nothing,backend,operator) = operator
# Only device convolutions are counted; host runs (CPU) record nothing.
counted_response!(::ConvolutionTally,::ComputeBackend,operator) = operator
function counted_response!(tally::ConvolutionTally,::NVIDIA,operator)
    convolution = convolution_of(operator)
    @lock tally.lock tally.counts[convolution] = get(tally.counts,convolution,0) + 1
    return operator
end

"""
    convolve_response!(out, R, spectra[, trial, nsources])

Integrate fine-grid spectra over the instrument line shape:
`out[pixel,c] = Σₖ R[pixel,k] · spectra[k,c]`, with `R` the response operator
returned by `backend_response` (detector pixel × fine sample, rows of unit
sum, so `out` keeps the radiance units of `spectra`). An operator that can
skip the settled soundings of a line search adds the five-argument method.
"""
convolve_response!(out,R,spectra) = mul!(out,R,spectra)
convolve_response!(out,R,spectra,trial,nsources) = convolve_response!(out,R,spectra)
