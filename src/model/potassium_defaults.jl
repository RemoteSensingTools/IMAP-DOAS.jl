# Default K I detection settings read from parameters/potassium.toml, and the
# `PotassiumDetection` policy of a window.

const POTASSIUM_DEFAULTS_PATH = joinpath(@__DIR__, "..", "parameters", "potassium.toml")
include_dependency(POTASSIUM_DEFAULTS_PATH)
"""
Default parameters of the K I D1 diagnostics, `src/parameters/potassium.toml`:
the shared trial Lorentz half widths (`lorentz_hwhm_pm`, pm), the quick
residual screen (`quick`) and the fitted detection (`detection`).
"""
const POTASSIUM_DEFAULTS = parsefile(POTASSIUM_DEFAULTS_PATH)

"""
    PotassiumDetection(; lorentz_hwhm_pm, min_snr, min_core_pixels, core_sensitivity_fraction, clean_noise_ratio)

One-sided K I D1 screen of a recipe window across a bank of intrinsic Lorentz
half widths, before the line fit. Defaults come from
`src/parameters/potassium.toml`; a recipe overrides single keys in
`[windows.<id>.potassium.detection]`.

- `lorentz_hwhm_pm` (pm; 7.5, 15, 30, 45): trial intrinsic Lorentz half
  widths, the bank shared with the quick residual screen.
- `min_snr` (σ; 3.0): one-sided score a template needs for a candidate.
- `min_core_pixels` (pixels; 2, at least 2): clean line-core pixels required.
- `core_sensitivity_fraction` (fraction; 0.25): a channel above the convolved
  template's half maximum is line core only if its sensitivity (template
  divided by noise) is at least this fraction of the most sensitive core
  channel; the same rule as the quick screen's key of that name.
- `clean_noise_ratio` (multiple of the sounding's median noise; 10⁵): a core
  channel is clean only if its noise is below this multiple, which excludes
  channels whose noise the archive inflated 10⁶-fold for a spike.
"""
struct PotassiumDetection
    lorentz_hwhm_pm::Vector{Float64}
    min_snr::Float64
    min_core_pixels::Int
    core_sensitivity_fraction::Float64
    clean_noise_ratio::Float64
end

function potassium_detection(table, path)
    fields(table, ("lorentz_hwhm_pm","min_snr","min_core_pixels","core_sensitivity_fraction","clean_noise_ratio"), path)
    return PotassiumDetection(; (Symbol(k)=>v for (k,v) in table)...)
end

function PotassiumDetection(;lorentz_hwhm_pm=POTASSIUM_DEFAULTS["lorentz_hwhm_pm"],
                            min_snr=POTASSIUM_DEFAULTS["detection"]["min_snr"],
                            min_core_pixels=POTASSIUM_DEFAULTS["detection"]["min_core_pixels"],
                            core_sensitivity_fraction=POTASSIUM_DEFAULTS["detection"]["core_sensitivity_fraction"],
                            clean_noise_ratio=POTASSIUM_DEFAULTS["detection"]["clean_noise_ratio"])
    lorentz_hwhm_pm isa Union{Tuple,AbstractVector} || throw(ArgumentError("lorentz_hwhm_pm requires an array of widths"))
    widths = collect(lorentz_hwhm_pm)
    all(x -> x isa Real && !(x isa Bool),(widths...,min_snr,core_sensitivity_fraction,clean_noise_ratio)) &&
        min_core_pixels isa Int || throw(ArgumentError("invalid potassium detection settings"))
    return validate_detection(PotassiumDetection(sort!(Float64.(widths)),min_snr,min_core_pixels,
                                                 core_sensitivity_fraction,clean_noise_ratio))
end

function validate_detection(d::PotassiumDetection)
    widths = d.lorentz_hwhm_pm
    !isempty(widths) && allunique(widths) && all(x -> isfinite(x) && x >= 0,widths) ||
        throw(ArgumentError("lorentz_hwhm_pm requires distinct finite nonnegative values"))
    isfinite(d.min_snr) && d.min_snr > 0 || throw(ArgumentError("min_snr must be positive and finite"))
    d.min_core_pixels >= 2 || throw(ArgumentError("min_core_pixels must be at least two"))
    0 < d.core_sensitivity_fraction <= 1 || throw(ArgumentError("core_sensitivity_fraction must be in (0, 1]"))
    isfinite(d.clean_noise_ratio) && d.clean_noise_ratio > 1 ||
        throw(ArgumentError("clean_noise_ratio must be finite and greater than one"))
    return d
end
