# Quick screen of fitted residuals for terrestrial K I D1 emission (fires).
#
# After a sounding is fitted, the screen looks for a narrow emission line at
# 770.108 nm in the detector residual (measured minus modeled radiance) of a
# reflected-sun window. It fits the residual near the line with
#
#     residual(d) ≈ a + b·x(d) + A · profile(d)
#
# where `x` is the detector wavelength relative to the line center in units of
# the half-window, `a + b·x` a local straight baseline, and `profile` a
# unit-area Voigt line convolved with the instrument line shape. The fitted
# area `A` (fit radiance units × nm) and its formal uncertainty give a
# signal-to-noise ratio that is compared with thresholds. The science fit, its
# state and the scene's fire flag are never modified.
#
# One generic function per decision:
#   EmissionScreen             NoEmissionScreen / PotassiumResidualScreen: is the screen run?
#   PotassiumScreenStatus      four outcome types, labelled only by the product writers
#   screen_cache               per-run cache of the screen
#   quick_potassium_template   cached footprint template or exact template
#   quick_potassium_trial      interpolated or exact line profile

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
  probability 2.9 × 10⁻⁷, and the best of the four trial widths at most
  1.1 × 10⁻⁶ per sounding (less, because their scores are correlated). That
  is at most about 0.05 false candidates per daylit orbit (about 4.5 × 10⁴
  soundings) and about one per day (about 10⁶ soundings), before the
  leave-one-out test. Real residuals are not Gaussian (solar and telluric
  model errors, detector artefacts), so these rates are an assumption.
- `min_leave_one_out_snr` (σ; 2.0, nominal): and at least this score after removing
  the pixel that contributes most, so one pixel never carries a detection.
- `weak_min_snr` (σ; 2.5), `weak_min_leave_one_out_snr` (σ; 1.5), both
  nominal: the same two tests for a weak candidate, reported separately for
  spatial follow-up. Under the same Gaussian assumption a single template
  exceeds 2.5 σ with probability 6 × 10⁻³, so weak candidates are expected
  in every orbit without any emission.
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

"""The complete default table of the quick screen: `[quick]` and the shared Lorentz half widths."""
const POTASSIUM_SCREEN_DEFAULT_TABLE =
    merge(POTASSIUM_DEFAULTS["quick"], Dict("lorentz_hwhm_pm" => POTASSIUM_DEFAULTS["lorentz_hwhm_pm"]))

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

#### Outcomes

"""
    PotassiumScreenStatus

Outcome of the quick K I screen for one sounding. The product writers turn it
into a label (`status_label`) and an enumeration code; everything else
dispatches on the type.
"""
abstract type PotassiumScreenStatus end
"""The screen could not be evaluated: fit not usable, line outside the window, or too few usable pixels."""
struct PotassiumInsufficientData <: PotassiumScreenStatus end
"""Evaluated, and no emission above the weak thresholds (including absorption-like negative areas)."""
struct PotassiumNotDetected <: PotassiumScreenStatus end
"""Emission above the weak thresholds only."""
struct PotassiumWeakCandidate <: PotassiumScreenStatus end
"""Emission above the candidate thresholds."""
struct PotassiumCandidate <: PotassiumScreenStatus end

"""Statuses in the order of their product codes 0, 1, 2, 3."""
const POTASSIUM_SCREEN_STATUSES = (PotassiumInsufficientData(), PotassiumNotDetected(),
                                   PotassiumWeakCandidate(), PotassiumCandidate())

"""Product label of a screen status."""
status_label(::PotassiumInsufficientData) = "insufficient_data"
status_label(::PotassiumNotDetected) = "not_detected"
status_label(::PotassiumWeakCandidate) = "weak_candidate"
status_label(::PotassiumCandidate) = "candidate"

# Preference among the trial widths: a stronger class of evidence wins.
status_rank(::PotassiumInsufficientData) = 0
status_rank(::PotassiumNotDetected) = 1
status_rank(::PotassiumWeakCandidate) = 2
status_rank(::PotassiumCandidate) = 3

"""
    emission_flag(status) -> Bool or nothing

Value of the product flag `detect_potassium_emission`: true for a weak or
strong candidate, false for a screened nondetection, `nothing` (fill) when the
screen could not be evaluated.
"""
emission_flag(::PotassiumInsufficientData) = nothing
emission_flag(::PotassiumNotDetected) = false
emission_flag(::Union{PotassiumWeakCandidate,PotassiumCandidate}) = true

"""
    QuickPotassiumResult

Screen outcome of one sounding: `status`; the signed line `area` and its formal
uncertainty `area_sigma` (fit radiance units × nm); `snr = area / area_sigma`;
the number of usable line-core pixels `core_pixels`; and the intrinsic
Lorentz half width `lorentz_hwhm_pm` (pm) of the selected template, the
configured bank value. Values that were not evaluated are NaN.
"""
struct QuickPotassiumResult
    status::PotassiumScreenStatus
    area::Float64
    area_sigma::Float64
    snr::Float64
    core_pixels::Int
    lorentz_hwhm_pm::Float64
end

quick_potassium_insufficient(core_pixels=0) =
    QuickPotassiumResult(PotassiumInsufficientData(), NaN, NaN, NaN, core_pixels, NaN)

# Among trial widths prefer the stronger status, then emission over absorption,
# then the larger |snr| (or, when nothing was evaluated, the better core support).
function quick_potassium_preference(result::QuickPotassiumResult)
    rank = status_rank(result.status)
    return (rank, result.snr >= 0, rank == 0 ? result.core_pixels : abs(result.snr))
end

#### Detector template of one window

# The ready native ILS operator can be backend-specific. Its original response
# matrix is on the host and uses the same detector and fine-grid samples.
quick_potassium_response(R::AbstractMatrix) = R
quick_potassium_response(R::CachedNativeResponse) = R.matrix

"""
    QuickPotassiumTemplate(rows, wavelength, response, profiles)

The part of a window's instrument response the screen needs: detector `rows`
around the line, the fine `wavelength` samples (nm, relative to the window's
reference) those rows respond to, and the `response` block between them
(detector × fine, Float64 on the host). `profiles` is `nothing`, or a bank of
detector-convolved line profiles keyed by (center index, Lorentz half width)
that a footprint's soundings share.
"""
struct QuickPotassiumTemplate{R<:AbstractMatrix{Float64},P}
    rows::UnitRange{Int}
    wavelength::Vector{Float64}
    response::R
    profiles::P
end
const QuickPotassiumProfileBank = Dict{Tuple{Int,Float64},Vector{Float64}}
const BankedPotassiumTemplate = QuickPotassiumTemplate{<:AbstractMatrix{Float64},QuickPotassiumProfileBank}

"""One banked template per cached native response (footprint and window) of a run."""
const QuickPotassiumCache = IdDict{Any,BankedPotassiumTemplate}

"""The per-run cache of a screen: none without a screen."""
screen_cache(::NoEmissionScreen) = nothing
screen_cache(::PotassiumResidualScreen) = QuickPotassiumCache()

function quick_potassium_row_support(response::SparseMatrixCSC)
    columns = axes(response,2)
    has_weight(j) = response.colptr[j] < response.colptr[j+1]
    return findfirst(has_weight,columns), findlast(has_weight,columns)
end

function quick_potassium_row_support(response::AbstractMatrix)
    columns = axes(response,2)
    has_weight(j) = any(!iszero,view(response,:,j))
    return findfirst(has_weight,columns), findlast(has_weight,columns)
end

# Fine-grid columns from the first to the last column with any weight; none without weights.
support_columns(::Nothing,::Nothing) = 1:0
support_columns(first_column::Int,last_column::Int) = first_column:last_column

quick_potassium_host_matrix(response::SparseMatrixCSC) = SparseMatrixCSC{Float64,Int}(response)
quick_potassium_host_matrix(response::AbstractMatrix) = Matrix{Float64}(response)

function build_quick_potassium_template(w,center,radius,profiles)
    rows = searchsortedfirst(w.d,center-radius):searchsortedlast(w.d,center+radius)
    response = quick_potassium_response(w.R)[rows,:]
    cols = support_columns(quick_potassium_row_support(response)...)
    return QuickPotassiumTemplate(rows,Float64.(w.λ[cols]),quick_potassium_host_matrix(response[:,cols]),profiles)
end

"""
    quick_potassium_template(cache, w, R, center, parameters)

Template of window `w` for a line at detector wavelength `center` (nm relative
to `w.ref`). With a run cache and a cached native response `R`, soundings of
one footprint share a wider template built around the nominal line position,
with a profile bank, as long as their center stays within
`QUICK_POTASSIUM_CACHE_MARGIN_NM` of it. Every other case builds the exact
template for this sounding.
"""
quick_potassium_template(cache,w,R,center,parameters) =
    build_quick_potassium_template(w,center,parameters.half_window_nm,nothing)
function quick_potassium_template(cache::QuickPotassiumCache,w,R::CachedNativeResponse,center,parameters)
    nominal = parameters.center_nm-w.ref
    radius = parameters.half_window_nm
    margin = QUICK_POTASSIUM_CACHE_MARGIN_NM
    abs(center-nominal) <= margin || return build_quick_potassium_template(w,center,radius,nothing)
    return get!(() -> build_quick_potassium_template(w,nominal,radius+margin,QuickPotassiumProfileBank()),cache,R)
end

#### Which windows and pixels are screened

# The line is terrestrial emission in front of reflected sunlight; a direct-sun
# path does not view the surface.
screens_path(::ReflectedSun) = true
screens_path(path) = false
# The template needs the response matrix of a prepared or measured instrument.
screens_instrument(::Union{PreparedResponse,MeasuredResponse}) = true
screens_instrument(instrument) = false

function quick_potassium_covers(w,parameters=DEFAULT_POTASSIUM_SCREEN_PARAMETERS)
    nominal = parameters.center_nm-w.ref
    return screens_path(w.w.path) && screens_instrument(w.w.instrument) &&
           length(w.d) >= parameters.min_detector_pixels &&
           first(w.d) <= nominal <= last(w.d)
end

# Add one fitted wavelength state (pm) to the calibration polynomial (nm):
# a shift is its constant term, a calibration state the term of its order.
# Other states do not move the detector wavelengths.
add_calibration!(polynomial,kind,value_pm) = polynomial
function add_calibration!(polynomial,::Shift,value_pm)
    polynomial[1] += value_pm*NANOMETERS_PER_PICOMETER
    return polynomial
end
function add_calibration!(polynomial,kind::WavelengthCalibration,value_pm)
    kind.order >= length(polynomial) && append!(polynomial,zeros(kind.order+1-length(polynomial)))
    polynomial[kind.order+1] += value_pm*NANOMETERS_PER_PICOMETER
    return polynomial
end

"""
Fitted detector wavelength calibration of window `w` as polynomial
coefficients in nm: observed wavelength = λ + Σₙ cₙ (λ/half)ⁿ, with `half` the
half width of the fit window.
"""
function quick_potassium_calibration(w,fit)
    polynomial = zeros(Float64,1)
    for state in w.states
        i = findfirst(==(state.id),fit.names)
        isnothing(i) && continue
        add_calibration!(polynomial,state.kind,fit.product_state[i])
    end
    return polynomial
end

"""
    quick_potassium_center(target, calibration, half, lo, hi)

Uncalibrated detector wavelength λ (nm) whose calibrated wavelength
`λ + Σₙ cₙ (λ/half)ⁿ` equals `target`: closed form for a shift or a linear
calibration, bisection on `[lo, hi]` otherwise. NaN if there is none.
"""
function quick_potassium_center(target,calibration,half,lo,hi)
    length(calibration) == 1 && return target-calibration[1]
    if length(calibration) == 2
        slope = 1+calibration[2]/half
        return slope > 0 ? (target-calibration[1])/slope : NaN
    end
    observed(λ) = λ+evalpoly(λ/half,calibration)
    observed(lo) <= target <= observed(hi) || return NaN
    for _ in 1:QUICK_POTASSIUM_BISECTION_STEPS
        mid = (lo+hi)/2
        if observed(mid) < target
            lo = mid
        else
            hi = mid
        end
    end
    return (lo+hi)/2
end

# Spike screening of pixel `i`, spectrum `k`: usable and not triggered; always without screening.
spike_allows(::Nothing,i,k) = true
spike_allows(spike,i,k) = spike.usable[i,k] && !spike.triggered[i,k]

function quick_potassium_channel(w,fit,rows,i,k)
    row = rows[i]
    fit.mask[row] || return false
    isempty(w.flag) || iszero(w.flag[i]) || return false
    spike_allows(w.spike,i,k) || return false
    return valid_channel(fit.residual[row],w.noise[i,k])
end

#### Matched filter

const NO_POTASSIUM_MATCH = (;area=NaN,area_sigma=NaN,snr=NaN,strongest=0)

"""
    quick_potassium_match(x, y, line, weights, omitted=0)

Weighted least-squares fit of `y ≈ a + b·x + A·line` with weights
`w = 1/σ²` (σ the detector noise), solved for the line area `A`:

    A   = Σ w·l̃·ỹ / Σ w·l̃²
    σ_A = sqrt(s / Σ w·l̃²),   s = max(1, χ² / (n − 3))
    snr = A / σ_A

`l̃` and `ỹ` are the template and the residual after removing their own
weighted straight-line fits in `x`, `n` the number of pixels with nonzero
weight and `χ² = Σ w·ỹ² − A·Σ w·l̃·ỹ`. The variance is inflated when the
residual scatters more than the detector noise and never deflated.
`strongest` is the pixel with the largest positive contribution to `A`;
`omitted` leaves one pixel out. NaN results mean too few pixels.
"""
function quick_potassium_match(x,y,line,weights,omitted=0)
    sum_weight = sum_x = sum_y = sum_line = 0.0
    n = 0
    for i in eachindex(x)
        i == omitted && continue
        weight = weights[i]
        iszero(weight) && continue
        sum_weight += weight
        sum_x += weight*x[i]
        sum_y += weight*y[i]
        sum_line += weight*line[i]
        n += 1
    end
    n > QUICK_POTASSIUM_FITTED_TERMS || return NO_POTASSIUM_MATCH
    x̄,ȳ,line_mean = sum_x/sum_weight,sum_y/sum_weight,sum_line/sum_weight
    xx = xy = xl = 0.0
    for i in eachindex(x)
        i == omitted && continue
        weighted_x = weights[i]*(x[i]-x̄)
        xx += weighted_x*(x[i]-x̄)
        xy += weighted_x*(y[i]-ȳ)
        xl += weighted_x*(line[i]-line_mean)
    end
    xx > 0 || return NO_POTASSIUM_MATCH
    y_slope,line_slope = xy/xx,xl/xx
    yy = ll = ly = contribution = 0.0
    strongest = 0
    for i in eachindex(x)
        i == omitted && continue
        dy = y[i]-ȳ-y_slope*(x[i]-x̄)
        dl = line[i]-line_mean-line_slope*(x[i]-x̄)
        weight = weights[i]
        yy += weight*dy^2
        ll += weight*dl^2
        score = weight*dl*dy
        ly += score
        if score > contribution
            strongest,contribution = i,score
        end
    end
    ll > 0 || return NO_POTASSIUM_MATCH
    area = ly/ll
    variance_scale = max(QUICK_POTASSIUM_MIN_VARIANCE_SCALE,(yy-area*ly)/(n-QUICK_POTASSIUM_FITTED_TERMS))
    area_sigma = sqrt(variance_scale/ll)
    return (;area,area_sigma,snr=area/area_sigma,strongest)
end

# Unit-area Voigt line at the template's fine samples, integrated over each
# detector pixel's line shape: profile[d] = Σₖ R[d,k] · voigt(offset(λₖ)).
function quick_potassium_profile(template,offset,width,parameters)
    line = potassium_profile.(offset.(template.wavelength),parameters.gaussian_hwhm_nm,width)
    return template.response*line
end

# A native footprint reuses these detector-convolved profiles. Interpolate
# at the actual terrestrial center and use the nominal line width in the
# detector frame; the caller restricts this to near-unit Doppler factors.
function banked_potassium_profile(template,center,width,parameters)
    profiles = template.profiles
    coordinate = center/QUICK_POTASSIUM_BANK_STEP_NM
    index = floor(Int,coordinate)
    fraction = coordinate-index
    left = get!(profiles,(index,width)) do
        λ₀ = index*QUICK_POTASSIUM_BANK_STEP_NM
        quick_potassium_profile(template,λ -> λ-λ₀,width,parameters)
    end
    right = get!(profiles,(index+1,width)) do
        λ₀ = (index+1)*QUICK_POTASSIUM_BANK_STEP_NM
        quick_potassium_profile(template,λ -> λ-λ₀,width,parameters)
    end
    return @. muladd(fraction,right-left,left)
end

"""
Residuals `y`, weights `1/σ²` and normalized detector coordinate
`x = (d − center)/half_window` of the usable pixels within the half-window,
with the numbers of usable flank pixels on each side (`left`, `right`) and
the smallest weight a core pixel may have (`minimum_weight`). Unusable pixels
keep zero weight.
"""
function quick_potassium_data(template,w,fit,rows,k,center,parameters)
    x = (view(w.d,template.rows) .- center) ./ parameters.half_window_nm
    y = zeros(Float64,length(x))
    weights = zeros(Float64,length(x))
    left = right = 0
    flank_weight = 0.0
    for (j,i) in enumerate(template.rows)
        abs(x[j]) <= 1 && quick_potassium_channel(w,fit,rows,i,k) || continue
        y[j] = fit.residual[rows[i]]
        weights[j] = inv(Float64(w.noise[i,k]))^2
        if abs(x[j]) >= parameters.flank_fraction
            left += x[j] < 0
            right += x[j] > 0
            flank_weight += weights[j]
        end
    end
    minimum_weight = flank_weight/(left+right) * QUICK_POTASSIUM_MIN_RELATIVE_WEIGHT
    return (;x,y,weights,left,right,minimum_weight)
end

"""How a detector profile was obtained: evaluated for this sounding, or interpolated from the bank."""
struct ExactProfile end
struct InterpolatedProfile end
# An interpolated profile is not trusted within `tolerance` of a decision boundary.
@inline undecided(::ExactProfile,distance,tolerance) = false
@inline undecided(::InterpolatedProfile,distance,tolerance) = distance <= tolerance

"""
    quick_potassium_score(source, profile, data, width_pm, parameters) -> (result, retry)

Classify one trial width `width_pm` (pm), whose `profile` is given. Core pixels are those above the profile's half
maximum with enough sensitivity; too few give `PotassiumInsufficientData`.
Otherwise the matched-filter score `snr` and the same score without its
strongest pixel are compared with the candidate and weak thresholds. For an
`InterpolatedProfile`, `retry` is true when any quantity lies within the
bank's tolerance of a boundary; the caller then scores the exact profile.
"""
function quick_potassium_score(source,profile,data,width_pm,parameters)
    (;x,y,weights,minimum_weight) = data
    insufficient(core_pixels=0) = (quick_potassium_insufficient(core_pixels),false)
    retry = (quick_potassium_insufficient(),true)
    peak = maximum(profile;init=0.0)
    isfinite(peak) && peak > 0 || return insufficient()
    half_peak = peak/2
    profile_tolerance = QUICK_POTASSIUM_BANK_PROFILE_TOLERANCE
    any(p -> undecided(source,abs(p-half_peak),profile_tolerance*peak),profile) && return retry
    core_sensitivity = 0.0
    for j in eachindex(profile)
        if profile[j] >= half_peak
            core_sensitivity = max(core_sensitivity,profile[j]*sqrt(weights[j]))
        end
    end
    core_sensitivity > 0 || return insufficient()
    minimum_sensitivity = core_sensitivity*parameters.core_sensitivity_fraction
    core_pixels = 0
    for j in eachindex(profile)
        profile[j] >= half_peak && weights[j] >= minimum_weight || continue
        sensitivity = profile[j]*sqrt(weights[j])
        undecided(source,abs(sensitivity-minimum_sensitivity),profile_tolerance*core_sensitivity) && return retry
        core_pixels += sensitivity >= minimum_sensitivity
    end
    core_pixels >= parameters.min_core_pixels || return insufficient(core_pixels)
    match = quick_potassium_match(x,y,profile,weights)
    (;area,area_sigma,snr) = match
    isfinite(snr) && isfinite(area_sigma) && area_sigma > 0 || return insufficient(core_pixels)

    # Repeat the local statistic without its largest positive pixel
    # contribution. An isolated excursion carries no independent evidence.
    min_snr, weak_snr = parameters.min_snr, parameters.weak_min_snr
    snr_tolerance = QUICK_POTASSIUM_BANK_SNR_TOLERANCE
    undecided(source,min(abs(snr-min_snr),abs(snr-weak_snr)),snr_tolerance) && return retry
    corroboration = snr >= min(min_snr,weak_snr) ?
        quick_potassium_match(x,y,profile,weights,match.strongest).snr : NaN
    high_corroboration = parameters.min_leave_one_out_snr
    weak_corroboration = parameters.weak_min_leave_one_out_snr
    undecided(source,min(abs(corroboration-high_corroboration),abs(corroboration-weak_corroboration)),snr_tolerance) &&
        return retry
    strong = snr >= min_snr && corroboration >= high_corroboration
    weak = snr >= weak_snr && corroboration >= weak_corroboration
    status = strong ? PotassiumCandidate() : weak ? PotassiumWeakCandidate() : PotassiumNotDetected()
    return QuickPotassiumResult(status,area,area_sigma,snr,core_pixels,width_pm), false
end

"""
    quick_potassium_trial(template, data, offset, center, width_pm, parameters, near_unit_doppler)

Score one trial Lorentz half width `width_pm` (pm). A banked template first scores its
interpolated profile when the telluric Doppler factor is close to one
(`near_unit_doppler`) and falls back to the exact profile near a decision
boundary; other templates always evaluate the exact profile.
"""
function quick_potassium_trial(template,data,offset,center,width_pm,parameters,near_unit_doppler)
    width = width_pm*NANOMETERS_PER_PICOMETER
    profile = quick_potassium_profile(template,offset,width,parameters)
    return first(quick_potassium_score(ExactProfile(),profile,data,width_pm,parameters))
end
function quick_potassium_trial(template::BankedPotassiumTemplate,data,offset,center,width_pm,parameters,near_unit_doppler)
    width = width_pm*NANOMETERS_PER_PICOMETER
    if near_unit_doppler
        profile = banked_potassium_profile(template,center,width,parameters)
        result, retry = quick_potassium_score(InterpolatedProfile(),profile,data,width_pm,parameters)
        retry || return result
    end
    profile = quick_potassium_profile(template,offset,width,parameters)
    return first(quick_potassium_score(ExactProfile(),profile,data,width_pm,parameters))
end

"""
    detect_potassium_emission(w, fit, rows, k; parameters=DEFAULT_POTASSIUM_SCREEN_PARAMETERS,
                              cache=nothing, acceptance=DEFAULT_FIT_ACCEPTANCE) -> QuickPotassiumResult

Screen a completed fit for apparent K I emission at `parameters.center_nm`
(770.108 vacuum nm). `rows` select window `w` in the fit spectra and `k` is its
measurement column. Area is signed and in fit radiance units times nm. Use the
original detector noise and radiance residual, including for log-radiance
fits. This is a residual diagnostic with a bank of apparent line widths and a
local baseline, conditional on the completed fit. The fitted state and scene's
fire flag are unmodified.

The line is placed at its observed detector wavelength
`(center_nm − w.ref)·t − w.tel_offset[k]`, with `t = w.tel[k]` the telluric
Doppler factor, and moved by the fitted wavelength calibration. The template's
wavelength offset from the line in the terrestrial rest frame is
`(λ + calibration(λ) − center_observed)/t`.
"""
function detect_potassium_emission(w,fit,rows,k;parameters=DEFAULT_POTASSIUM_SCREEN_PARAMETERS,cache=nothing,
                                  acceptance=DEFAULT_FIT_ACCEPTANCE)
    # A strong unmodeled line can itself increase the science fit's chi-squared.
    accepted_fit(acceptance,fit.solver_status,fit.newton_decrement,nothing) &&
        quick_potassium_covers(w,parameters) && !haskey(fit.potassium_products,w.w.id) ||
        return quick_potassium_insufficient()
    calibration = quick_potassium_calibration(w,fit)
    half = (w.w.range_nm[2]-w.w.range_nm[1])/2
    telluric = Float64(w.tel[k])
    center_observed = (parameters.center_nm-w.ref)*telluric-w.tel_offset[k]
    offset(λ) = (λ+evalpoly(λ/half,calibration)-center_observed)/telluric
    center = quick_potassium_center(center_observed,calibration,half,Float64(first(w.d)),Float64(last(w.d)))
    first(w.d) <= center <= last(w.d) || return quick_potassium_insufficient()
    cell = clamp(searchsortedlast(w.λ,center),1,length(w.λ)-1)
    spacing = offset(w.λ[cell+1])-offset(w.λ[cell])
    w.λ[cell] <= center <= w.λ[cell+1] && spacing > 0 ||
        return quick_potassium_insufficient()
    template = quick_potassium_template(cache,w,w.R,center,parameters)
    isempty(template.wavelength) && return quick_potassium_insufficient()
    data = quick_potassium_data(template,w,fit,rows,k,center,parameters)
    data.left >= parameters.min_flank_pixels && data.right >= parameters.min_flank_pixels ||
        return quick_potassium_insufficient()
    # Banked profiles assume one constant shift and a unit Doppler factor.
    near_unit_doppler = length(calibration) == 1 && abs(telluric-1) <= QUICK_POTASSIUM_BANK_DOPPLER_LIMIT
    best = quick_potassium_insufficient()
    for width_pm in parameters.lorentz_hwhm_pm
        spacing <= width_pm*NANOMETERS_PER_PICOMETER || continue
        probe = quick_potassium_trial(template,data,offset,center,width_pm,parameters,near_unit_doppler)::QuickPotassiumResult
        quick_potassium_preference(probe) > quick_potassium_preference(best) && (best = probe)
    end
    return best
end
