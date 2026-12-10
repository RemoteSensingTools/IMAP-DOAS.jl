const QUICK_POTASSIUM_CENTER_NM = 770.108
const QUICK_POTASSIUM_GAUSSIAN_HWHM_NM = 0.002
const QUICK_POTASSIUM_LORENTZ_HWHM_NM = (0.0075,0.015,0.030,0.045)
const QUICK_POTASSIUM_MIN_SNR = 5.0
const QUICK_POTASSIUM_WEAK_MIN_SNR = 2.5
const QUICK_POTASSIUM_MIN_CORE_PIXELS = 2
const QUICK_POTASSIUM_MIN_LEAVE_ONE_OUT_SNR = 2.0
const QUICK_POTASSIUM_WEAK_MIN_LEAVE_ONE_OUT_SNR = 1.5
const QUICK_POTASSIUM_HALF_WINDOW_NM = 0.22
const QUICK_POTASSIUM_CACHE_MARGIN_NM = 0.08
const QUICK_POTASSIUM_BANK_STEP_NM = 0.0005
const QUICK_POTASSIUM_BANK_DOPPLER_LIMIT = 5e-5

const QuickPotassiumResult = @NamedTuple{status::Symbol,detected::Bool,area::Float64,
    area_sigma::Float64,snr::Float64,core_pixels::Int,lorentz_hwhm_nm::Float64}

quick_potassium_insufficient(core_pixels=0) =
    (;status=:insufficient_data,detected=false,area=NaN,area_sigma=NaN,snr=NaN,core_pixels,lorentz_hwhm_nm=NaN)

# The ready native ILS operator can be backend-specific. Its original response
# matrix is on the host and uses the same detector and fine-grid samples.
quick_potassium_response(R::AbstractMatrix) = R
quick_potassium_response(R::CachedNativeResponse) = R.matrix

struct QuickPotassiumTemplate
    rows::UnitRange{Int}
    wavelength::Vector{Float64}
    response::Union{Matrix{Float64},SparseMatrixCSC{Float64,Int}}
    profiles::Union{Nothing,Dict{Tuple{Int,Float64},Vector{Float64}}}
end

const QuickPotassiumCache = IdDict{Any,QuickPotassiumTemplate}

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

quick_potassium_host_matrix(response::SparseMatrixCSC) = SparseMatrixCSC{Float64,Int}(response)
quick_potassium_host_matrix(response::AbstractMatrix) = Matrix{Float64}(response)

function build_quick_potassium_template(w,center,radius;bank=false)
    rows = searchsortedfirst(w.d,center-radius):searchsortedlast(w.d,center+radius)
    response = quick_potassium_response(w.R)[rows,:]
    first_column,last_column = quick_potassium_row_support(response)
    cols = isnothing(first_column) ? (1:0) : (first_column:last_column)
    profiles = bank ? Dict{Tuple{Int,Float64},Vector{Float64}}() : nothing
    return QuickPotassiumTemplate(rows,Float64.(w.λ[cols]),quick_potassium_host_matrix(response[:,cols]),profiles)
end

function quick_potassium_template(cache,w,center)
    nominal = QUICK_POTASSIUM_CENTER_NM-w.ref
    radius = QUICK_POTASSIUM_HALF_WINDOW_NM
    margin = QUICK_POTASSIUM_CACHE_MARGIN_NM
    if cache isa QuickPotassiumCache && w.R isa CachedNativeResponse && abs(center-nominal) <= margin
        return get!(() -> build_quick_potassium_template(w,nominal,radius+margin;bank=true),cache,w.R)
    end
    return build_quick_potassium_template(w,center,radius)
end

function quick_potassium_covers(w)
    nominal = QUICK_POTASSIUM_CENTER_NM-w.ref
    return w.w.path isa ReflectedSun && w.w.instrument isa Union{PreparedResponse,MeasuredResponse} &&
           length(w.d) >= 7 &&
           first(w.d) <= nominal <= last(w.d)
end

function quick_potassium_calibration(w,fit)
    polynomial = zeros(Float64,1)
    for state in w.states
        kind = state.kind
        order = if kind isa Shift
            0
        elseif kind isa WavelengthCalibration
            kind.order
        else
            continue
        end
        i = findfirst(==(state.id),fit.names)
        isnothing(i) && continue
        if order >= length(polynomial)
            append!(polynomial,zeros(order+1-length(polynomial)))
        end
        polynomial[order+1] += fit.product_state[i]*NANOMETERS_PER_PICOMETER
    end
    return polynomial
end

function quick_potassium_center(target,calibration,half,lo,hi)
    length(calibration) == 1 && return target-calibration[1]
    if length(calibration) == 2
        slope = 1+calibration[2]/half
        return slope > 0 ? (target-calibration[1])/slope : NaN
    end
    observed(λ) = λ+evalpoly(λ/half,calibration)
    observed(lo) <= target <= observed(hi) || return NaN
    for _ in 1:32
        mid = (lo+hi)/2
        if observed(mid) < target
            lo = mid
        else
            hi = mid
        end
    end
    return (lo+hi)/2
end

function quick_potassium_channel(w,fit,rows,i,k)
    row = rows[i]
    fit.mask[row] || return false
    isempty(w.flag) || iszero(w.flag[i]) || return false
    if !isnothing(w.spike) && (!w.spike.usable[i,k] || w.spike.triggered[i,k])
        return false
    end
    return valid_channel(fit.residual[row],w.noise[i,k])
end

# Fit a local straight baseline and the line simultaneously. Project each of
# the line template and residual away from the two baseline columns before
# estimating the signed area. The noise floor is the supplied detector noise.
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
    n > 3 || return (;area=NaN,area_sigma=NaN,snr=NaN,strongest=0)
    x̄,ȳ,line_mean = sum_x/sum_weight,sum_y/sum_weight,sum_line/sum_weight
    xx = xy = xl = 0.0
    for i in eachindex(x)
        i == omitted && continue
        weighted_x = weights[i]*(x[i]-x̄)
        xx += weighted_x*(x[i]-x̄)
        xy += weighted_x*(y[i]-ȳ)
        xl += weighted_x*(line[i]-line_mean)
    end
    xx > 0 || return (;area=NaN,area_sigma=NaN,snr=NaN,strongest=0)
    y_slope,line_slope = xy/xx,xl/xx
    yy = ll = ly = contribution = 0.0
    strongest = 0
    for i in eachindex(x)
        i == omitted && continue
        dy = y[i]-ȳ-y_slope*(x[i]-x̄)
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
    ll > 0 || return (;area=NaN,area_sigma=NaN,snr=NaN,strongest=0)
    area = ly/ll
    variance_scale = max(1.0,(yy-area*ly)/(n-3))
    area_sigma = sqrt(variance_scale/ll)
    return (;area,area_sigma,snr=area/area_sigma,strongest)
end

function quick_potassium_profile(template,offset,width)
    line = potassium_profile.(offset.(template.wavelength),QUICK_POTASSIUM_GAUSSIAN_HWHM_NM,width)
    return template.response*line
end

# A native footprint reuses these detector-convolved profiles. Interpolate
# at the actual terrestrial center and use the nominal line width in the
# detector frame; the caller restricts this to near-unit Doppler factors.
function banked_potassium_profile(template,profiles,center,width)
    coordinate = center/QUICK_POTASSIUM_BANK_STEP_NM
    index = floor(Int,coordinate)
    fraction = coordinate-index
    left = get!(profiles,(index,width)) do
        λ₀ = index*QUICK_POTASSIUM_BANK_STEP_NM
        quick_potassium_profile(template,λ -> λ-λ₀,width)
    end
    right = get!(profiles,(index+1,width)) do
        λ₀ = (index+1)*QUICK_POTASSIUM_BANK_STEP_NM
        quick_potassium_profile(template,λ -> λ-λ₀,width)
    end
    return @. muladd(fraction,right-left,left)
end

function quick_potassium_data(template,w,fit,rows,k,center)
    x = (view(w.d,template.rows) .- center) ./ QUICK_POTASSIUM_HALF_WINDOW_NM
    y = zeros(Float64,length(x))
    weights = zeros(Float64,length(x))
    left = right = 0
    flank_weight = 0.0
    for (j,i) in enumerate(template.rows)
        abs(x[j]) <= 1 && quick_potassium_channel(w,fit,rows,i,k) || continue
        y[j] = fit.residual[rows[i]]
        weights[j] = inv(Float64(w.noise[i,k]))^2
        if abs(x[j]) >= 0.5
            left += x[j] < 0
            right += x[j] > 0
            flank_weight += weights[j]
        end
    end
    left >= 2 && right >= 2 || return nothing
    minimum_weight = flank_weight/(left+right) * 1e-10
    return (;x,y,weights,minimum_weight)
end

function quick_potassium_score(profile,data,width,min_snr;refine=false)
    (;x,y,weights,minimum_weight) = data
    peak = maximum(profile;init=0.0)
    isfinite(peak) && peak > 0 || return quick_potassium_insufficient()
    half_peak = peak/2
    # An approximate bank result close to a decision boundary is checked
    # with the exactly calibrated profile before committing its status.
    refine && any(p -> abs(p-half_peak) <= 0.0005*peak,profile) && return nothing
    core_sensitivity = 0.0
    for j in eachindex(profile)
        if profile[j] >= half_peak
            core_sensitivity = max(core_sensitivity,profile[j]*sqrt(weights[j]))
        end
    end
    core_sensitivity > 0 || return quick_potassium_insufficient()
    minimum_sensitivity = core_sensitivity/4
    core_pixels = 0
    for j in eachindex(profile)
        profile[j] >= half_peak && weights[j] >= minimum_weight || continue
        sensitivity = profile[j]*sqrt(weights[j])
        refine && abs(sensitivity-minimum_sensitivity) <= 0.0005*core_sensitivity && return nothing
        core_pixels += sensitivity >= minimum_sensitivity
    end
    core_pixels >= QUICK_POTASSIUM_MIN_CORE_PIXELS || return quick_potassium_insufficient(core_pixels)
    match = quick_potassium_match(x,y,profile,weights)
    (;area,area_sigma,snr) = match
    isfinite(snr) && isfinite(area_sigma) && area_sigma > 0 || return quick_potassium_insufficient(core_pixels)

    # Repeat the local statistic without its largest positive pixel
    # contribution. An isolated excursion carries no independent evidence.
    weak_snr = QUICK_POTASSIUM_WEAK_MIN_SNR
    refine && min(abs(snr-min_snr),abs(snr-weak_snr)) <= 0.01 && return nothing
    corroboration = snr >= min(min_snr,weak_snr) ?
        quick_potassium_match(x,y,profile,weights,match.strongest).snr : NaN
    high_corroboration = QUICK_POTASSIUM_MIN_LEAVE_ONE_OUT_SNR
    weak_corroboration = QUICK_POTASSIUM_WEAK_MIN_LEAVE_ONE_OUT_SNR
    refine && min(abs(corroboration-high_corroboration),abs(corroboration-weak_corroboration)) <= 0.01 && return nothing
    detected = snr >= min_snr && corroboration >= high_corroboration
    weak = snr >= weak_snr && corroboration >= weak_corroboration
    status = detected ? :candidate : weak ? :weak_candidate : :not_detected
    return (;status,detected,area,area_sigma,snr,core_pixels,lorentz_hwhm_nm=width)
end

function quick_potassium_trial(template,data,offset,center,width,min_snr,bank)
    if bank && !isnothing(template.profiles)
        profile = banked_potassium_profile(template,template.profiles,center,width)
        result = quick_potassium_score(profile,data,width,min_snr;refine=true)
        isnothing(result) || return result
    end
    profile = quick_potassium_profile(template,offset,width)
    return quick_potassium_score(profile,data,width,min_snr)::QuickPotassiumResult
end

function quick_potassium_preference(result)
    status = result.status
    tier = status === :candidate ? 3 : status === :weak_candidate ? 2 : status === :not_detected ? 1 : 0
    return (tier,result.snr>=0,tier == 0 ? result.core_pixels : abs(result.snr))
end

"""
    detect_potassium_emission(w, fit, rows, k; min_snr=5.0, cache=nothing, acceptance=DEFAULT_FIT_ACCEPTANCE)

Screen a completed fit for apparent K I emission at 770.108 vacuum nm. `rows`
select window `w` in the fit spectra and `k` is its measurement column. Area
is signed and in fit radiance units times nm. Use the original detector noise
and radiance residual, including for log-radiance fits. This is a residual
diagnostic with a bank of apparent line widths and a local baseline, conditional
on the completed fit. The fitted state and scene's fire flag are unmodified.
"""
function detect_potassium_emission(w,fit,rows,k;min_snr=QUICK_POTASSIUM_MIN_SNR,cache=nothing,
                                  acceptance=DEFAULT_FIT_ACCEPTANCE)
    # A strong unmodeled line can itself increase the science fit's chi-squared.
    accepted_fit(acceptance,fit.solver_status,fit.newton_decrement,nothing) &&
        quick_potassium_covers(w) && !haskey(fit.potassium_products,w.w.id) ||
        return quick_potassium_insufficient()
    calibration = quick_potassium_calibration(w,fit)
    half = (w.w.range_nm[2]-w.w.range_nm[1])/2
    telluric = Float64(w.tel[k])
    center_observed = (QUICK_POTASSIUM_CENTER_NM-w.ref)*telluric-w.tel_offset[k]
    offset(λ) = (λ+evalpoly(λ/half,calibration)-center_observed)/telluric
    center = quick_potassium_center(center_observed,calibration,half,Float64(first(w.d)),Float64(last(w.d)))
    first(w.d) <= center <= last(w.d) || return quick_potassium_insufficient()
    cell = clamp(searchsortedlast(w.λ,center),1,length(w.λ)-1)
    spacing = offset(w.λ[cell+1])-offset(w.λ[cell])
    w.λ[cell] <= center <= w.λ[cell+1] && spacing > 0 ||
        return quick_potassium_insufficient()
    template = quick_potassium_template(cache,w,center)
    isempty(template.wavelength) && return quick_potassium_insufficient()
    data = quick_potassium_data(template,w,fit,rows,k,center)
    isnothing(data) && return quick_potassium_insufficient()
    bank = length(calibration) == 1 && abs(telluric-1) <= QUICK_POTASSIUM_BANK_DOPPLER_LIMIT
    best = quick_potassium_insufficient()
    for width in QUICK_POTASSIUM_LORENTZ_HWHM_NM
        spacing <= width || continue
        probe = quick_potassium_trial(template,data,offset,center,width,min_snr,bank)
        quick_potassium_preference(probe) > quick_potassium_preference(best) && (best = probe)
    end
    return best
end
