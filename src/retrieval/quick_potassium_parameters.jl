# Parameters of the quick K I residual screen (`PotassiumScreenParameters`), read from
# parameters/potassium.toml and run-file overrides.

#### Parameters

"""
    PotassiumScreenParameters

Science parameters of the quick K I D1 residual screen. Defaults are read from
the `[quick]` table and the shared `lorentz_hwhm_pm` of
`src/parameters/potassium.toml`; a run TOML overrides single keys in
`[potassium_quick]`, and the product records the values used as
`potassium_quick_*` attributes.

Every threshold and support limit below is a nominal choice. None has been
calibrated on real data yet: neither the false-alarm rate nor the detection
efficiency of the screen has been measured on OCO-2 soundings.

Line and template
- `center_nm` (nm, vacuum; default 770.108): rest wavelength of the K I D1
  line. The companion D2 line at 766.7 nm lies among strong O₂ A-band lines.
- `gaussian_hwhm_nm` (nm; 0.002): Gaussian (Doppler) half width at half maximum
  of the Voigt template, for potassium near flame temperatures; far below the
  instrument resolution, so the result is insensitive to it.
- `lorentz_hwhm_pm` (pm; 7.5, 15, 30, 45): trial intrinsic Lorentz half
  widths, the bank shared with the fitted detection (`PotassiumDetection`);
  the templates convert them to nm. Fire lines are pressure-broadened and
  widened by optical thickness (self-absorption) by an unknown amount, so
  the screen tries each width that the fine grid resolves and keeps the best.

Detector support
- `half_window_nm` (nm; 0.22): half width of the detector interval fitted
  around the line center, more than ten OCO-2 pixels on each side: wide
  enough for a baseline, narrow enough for a straight one.
- `flank_fraction` (fraction of the half-window; 0.5): pixels farther than this
  from the center are flank pixels, which constrain the baseline.
- `min_flank_pixels` (pixels per side; 2): fewest usable flank pixels on each
  side for a baseline slope that is not an extrapolation.
- `min_detector_pixels` (pixels; 7): fewest detector pixels of a window for it
  to be screened: at least one more than `min_flank_pixels` on each side plus
  `min_core_pixels`, so the three fitted terms leave residual freedom. The
  constructor rejects a smaller value.
- `core_sensitivity_fraction` (fraction; 0.25): a pixel above the template's
  half maximum counts as line core if its sensitivity (template divided by
  noise) is at least this fraction of the most sensitive core pixel.
- `min_core_pixels` (pixels; 2): fewest usable core pixels. One pixel cannot
  distinguish a line from a detector spike.

Decision thresholds (signal-to-noise ratio of the fitted area)
- `min_snr` (σ; 5.0, nominal): a candidate needs at least this score. If the
  scores were Gaussian with unit variance, one template would exceed 5 σ with
  one-sided probability 2.87 × 10⁻⁷, and the best of the four trial widths
  at most 1.15 × 10⁻⁶ per sounding (less, because their scores are
  correlated). That is at most about 0.05 false candidates per granule
  (about 4.5 × 10⁴ soundings) and about 0.8 per day (about 6.6 × 10⁵
  soundings in 14.6 orbits), before the leave-one-out test. Real residuals
  are not Gaussian (solar and telluric model errors, detector artefacts), so
  these rates are an assumption.
- `min_leave_one_out_snr` (σ; 2.0, nominal): and at least this score after removing
  the pixel that contributes most, so one pixel never carries a detection.
- `weak_min_snr` (σ; 2.5), `weak_min_leave_one_out_snr` (σ; 1.5), both
  nominal: the same two tests for a weak candidate, reported separately for
  spatial follow-up. Under the same Gaussian assumption a single template
  exceeds 2.5 σ with probability 6.2 × 10⁻³, so weak candidates are expected
  in every granule without any emission.
"""
struct PotassiumScreenParameters
    center_nm::Float64
    gaussian_hwhm_nm::Float64
    lorentz_hwhm_pm::Vector{Float64}
    half_window_nm::Float64
    flank_fraction::Float64
    min_flank_pixels::Int
    min_detector_pixels::Int
    core_sensitivity_fraction::Float64
    min_core_pixels::Int
    min_snr::Float64
    min_leave_one_out_snr::Float64
    weak_min_snr::Float64
    weak_min_leave_one_out_snr::Float64
end

"""
    PotassiumScreenParameters(table, path="potassium_quick")

Validate a complete parameter table (TOML keys = field names). `path` names
the table in error messages.
"""
function PotassiumScreenParameters(table::AbstractDict, path="potassium_quick")
    fields(table, string.(fieldnames(PotassiumScreenParameters)), path)
    function positive(key)
        value = required(table, key, path)
        value isa Real && !(value isa Bool) && isfinite(value) && value > 0 ||
            throw(ArgumentError("$path.$key must be a positive finite number"))
        return Float64(value)
    end
    function pixel_count(key)
        value = required(table, key, path)
        value isa Integer && !(value isa Bool) && value >= 1 || throw(ArgumentError("$path.$key must be a positive integer"))
        return Int(value)
    end
    function fraction(key)
        value = positive(key)
        value <= 1 || throw(ArgumentError("$path.$key must be in (0, 1]"))
        return value
    end
    widths = required(table, "lorentz_hwhm_pm", path)
    widths isa AbstractVector && !isempty(widths) &&
        all(w -> w isa Real && !(w isa Bool) && isfinite(w) && w > 0, widths) && allunique(widths) ||
        throw(ArgumentError("$path.lorentz_hwhm_pm must list distinct positive half widths in pm"))
    parameters = PotassiumScreenParameters(positive("center_nm"), positive("gaussian_hwhm_nm"), Float64.(widths),
        positive("half_window_nm"), fraction("flank_fraction"), pixel_count("min_flank_pixels"),
        pixel_count("min_detector_pixels"), fraction("core_sensitivity_fraction"), pixel_count("min_core_pixels"),
        positive("min_snr"), positive("min_leave_one_out_snr"), positive("weak_min_snr"),
        positive("weak_min_leave_one_out_snr"))
    parameters.weak_min_snr <= parameters.min_snr &&
        parameters.weak_min_leave_one_out_snr <= parameters.min_leave_one_out_snr ||
        throw(ArgumentError("$path: weak thresholds must not exceed the candidate thresholds"))
    # Flank pixels on both sides of the line, the core pixels, and one pixel of residual freedom.
    supported = 2*parameters.min_flank_pixels + parameters.min_core_pixels + 1
    parameters.min_detector_pixels >= supported ||
        throw(ArgumentError("$path.min_detector_pixels must be at least $supported (2 min_flank_pixels + min_core_pixels + 1)"))
    return parameters
end

# Parameters compare and hash by value, so two runs with the same settings carry equal screens.
Base.:(==)(a::PotassiumScreenParameters,b::PotassiumScreenParameters) =
    all(name -> getfield(a,name) == getfield(b,name),fieldnames(PotassiumScreenParameters))
Base.hash(p::PotassiumScreenParameters,h::UInt) =
    foldl((h,name) -> hash(getfield(p,name),h),fieldnames(PotassiumScreenParameters);init=hash(PotassiumScreenParameters,h))

"""
The complete default table of the quick screen: `[quick]`, the shared Lorentz
half widths and the K I D1 rest wavelength `POTASSIUM_D1_VACUUM_NM` as `center_nm`.
"""
const POTASSIUM_SCREEN_DEFAULT_TABLE =
    merge(POTASSIUM_DEFAULTS["quick"], Dict("lorentz_hwhm_pm" => POTASSIUM_DEFAULTS["lorentz_hwhm_pm"],
                                            "center_nm" => POTASSIUM_D1_VACUUM_NM))

"""
    potassium_screen_parameters(overrides=Dict(), path="potassium_quick")

The default screen parameters with the keys of `overrides` replaced
(a run's `[potassium_quick]` table). Unknown keys and invalid values throw.
"""
potassium_screen_parameters(overrides::AbstractDict=Dict{String,Any}(), path="potassium_quick") =
    PotassiumScreenParameters(merge(POTASSIUM_SCREEN_DEFAULT_TABLE, overrides), path)

"""Default parameters of the quick screen (`src/parameters/potassium.toml`)."""
const DEFAULT_POTASSIUM_SCREEN_PARAMETERS = potassium_screen_parameters()

#### Whether a run screens its soundings

"""
    PotassiumResidualScreen(parameters=DEFAULT_POTASSIUM_SCREEN_PARAMETERS)

Screen every fitted sounding for K I D1 emission in its detector residuals
(run key `detect_potassium_emission = true`, parameters in `[potassium_quick]`).
"""
struct PotassiumResidualScreen <: EmissionScreen
    parameters::PotassiumScreenParameters
end
PotassiumResidualScreen() = PotassiumResidualScreen(DEFAULT_POTASSIUM_SCREEN_PARAMETERS)
Base.:(==)(a::PotassiumResidualScreen,b::PotassiumResidualScreen) = a.parameters == b.parameters
Base.hash(s::PotassiumResidualScreen,h::UInt) = hash(s.parameters,hash(PotassiumResidualScreen,h))
