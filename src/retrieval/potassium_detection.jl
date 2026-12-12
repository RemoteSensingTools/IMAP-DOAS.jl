# Fitted K I detection: the screening fits at fixed Lorentz widths that decide whether a
# sounding is a fire candidate (`potassium_screen`).

# The screening fit uses the ordinary SpikeEOF weights even if the final science
# recipe protects known emission channels. Keep all stronger independent exclusions.
function potassium_screen_noise(w)
    noise = copy(w.noise)
    for j in axes(noise,2), i in axes(noise,1)
        if (!isempty(w.flag) && !iszero(w.flag[i])) || (!isnothing(w.spike) && !w.spike.usable[i,j])
            noise[i,j] = Inf
        elseif !isnothing(w.spike) && w.spike.triggered[i,j]
            nominal = w.spike.nominal[i,j]
            noise[i,j] = isfinite(nominal) && nominal > 0 ?
                max(noise[i,j], nominal * ARCHIVE_SPIKE_EOF_NOISE_INFLATION) : Inf
        end
    end
    return noise
end

# Count physically distinct channels within the detector-convolved FWHM. A usable
# core channel must have at least `policy.core_sensitivity_fraction` of the largest
# core sensitivity (line response divided by noise). An effectively ignored pixel
# cannot corroborate K.
function potassium_core_support(w, profile, j, policy::PotassiumDetection)
    peak = maximum(profile)
    isfinite(peak) && peak > 0 || return (0, 0)
    core = findall(>=(peak/2), profile)
    triggered = isnothing(w.spike) ? falses(length(core)) : w.spike.triggered[core,j]
    good = [i for (k,i) in pairs(core) if !triggered[k] && valid_channel(w.y[i,j], w.noise[i,j])]
    isempty(good) && return (0, count(triggered))
    sensitivity = profile[good] ./ w.noise[good,j]
    # Also exclude legacy 10⁶-fold inflations when raw scores have not been saved
    # and every candidate core channel happens to carry that same large uncertainty.
    valid_noise = filter(s -> isfinite(s) && s > 0, view(w.noise,:,j))
    typical = partialsort!(valid_noise, cld(length(valid_noise),2))
    minimum_sensitivity = maximum(sensitivity) * oftype(first(sensitivity),policy.core_sensitivity_fraction)
    clean = count(k -> w.noise[good[k],j] < policy.clean_noise_ratio * typical &&
                       sensitivity[k] >= minimum_sensitivity, eachindex(good))
    return (clean, count(triggered))
end

const PotassiumScreenResult = @NamedTuple{status::Symbol,detected::Bool,score::Float64,
    seed_lorentz_hwhm_pm::Float64,clean_core_pixels::Int,triggered_core_pixels::Int,
    spike_available::Bool,template_count::Int}

# The CPU solver can return either batched or dense fit products at runtime.
# Specialize the per-sounding support loop on the actual fit vector.
@noinline function screen_fit_support!(nonlinear,scores,fits::F,linear_count,area_index) where F
    T = eltype(nonlinear)
    for j in axes(nonlinear,2)
        fit = fits[j]
        fit.accepted || continue
        state = fit.state::Vector{T}
        variance = fit.area_variance::T
        @views nonlinear[:,j] .= state[linear_count+1:end]
        area = state[area_index]
        sigma = sqrt(max(zero(area),variance))
        if isfinite(area) && isfinite(sigma) && sigma > 0
            scores[j] = Float64(area/sigma)
        end
    end
    return nothing
end

function screen_template(data, configured, policy, width_pm, scene, algorithm, backend; jacobian::NonlinearJacobian,
                         acceptance::FitAcceptance)
    reference_line = configured.potassium
    line = PotassiumLine(reference_line.center_nm, reference_line.gaussian_hwhm_nm,
                         pm_to_nm(width_pm), reference_line.plane)
    w = select_potassium_model(data, configured, ApparentSIF(), line, Val(false))
    check_line_sampling(line,w.center_nm .+ w.λ,w.center_nm .+ w.detector_offset_nm,w.telluric_doppler_factor,w.window,w.states,w.priors,eltype(w.λ))
    group = (w,)
    args = group_inputs(group, scene, nothing; acceptance, use_walk=false)
    # Evaluate the actual convolved K signature at each fitted shift and gas state.
    # Fall back to the prior state for the support diagnostic when a fit fails.
    nonlinear = copy(args.initial)
    scores = fill(NaN,size(nonlinear,2))
    # Detector offsets follow the line in the solver layout. The detector
    # basis ends at the convolved line and excludes those additive offsets.
    area_index = nlinear(w.window)
    fits = fit_group(group,args,algorithm,backend,LineScreenOutput(area_index);jacobian)
    linear_count = length(args.linear)
    screen_fit_support!(nonlinear,scores,fits,linear_count,area_index)
    design = window_design(w,String[s.id for s in args.states],backend,axes(nonlinear,2))
    profiles = Array(view(design(to_backend(backend,nonlinear)),:,area_index,:))
    results = Vector{PotassiumScreenResult}(undef,length(scores))
    for j in eachindex(scores)
        score = scores[j]
        clean, spikes = potassium_core_support(w, view(profiles,:,j), j, policy)
        status = if spikes > 0
            :spike_ambiguous
        elseif clean < policy.min_core_pixels
            :insufficient_support
        elseif !isfinite(score)
            :fit_failed
        elseif score >= policy.min_snr
            :candidate
        else
            :not_detected
        end
        results[j] = (;status, detected=status === :candidate, score, seed_lorentz_hwhm_pm=width_pm,
          clean_core_pixels=clean, triggered_core_pixels=spikes, spike_available=!isnothing(w.spike) && w.spike.available,
          template_count=length(policy.lorentz_hwhm_pm))
    end
    return results
end

"""
    potassium_screen(window_data, configured_window, policy, scene, algorithm, backend; jacobian, acceptance)

Test a signed terrestrial K area for each sounding at the configured fixed Lorentz
half-widths. Each fit includes a separate, flat apparent broadband emission term,
the reflected continuum and the window's gas and wavelength nuisance states. The
one-sided statistic is the best supported positive area divided by its joint
posterior standard deviation. The threshold is a screening criterion across the
tested templates, with no conversion to a multiple-testing false-alarm probability.

Only screen fits that the recipe's `acceptance` policy accepts contribute a score.
External fire classification is independent of this test. A sounding with an
ambiguous spike or insufficient support can still require a fire-conditional fit.
"""
function potassium_screen(window_data, configured, policy, scene, algorithm, backend; jacobian::NonlinearJacobian,
                          acceptance::FitAcceptance)
    T = eltype(window_data.emission_shape)
    data = (;window_data..., noise=potassium_screen_noise(window_data),
            emission_shape=ones(T,length(window_data.emission_shape)))
    trials = Vector{PotassiumScreenResult}[screen_template(data, configured, policy, width, scene, algorithm, backend; jacobian, acceptance)
              for width in policy.lorentz_hwhm_pm]
    return map(axes(data.y,2)) do j
        # A candidate requires a fully clean, independently qualifying template.
        # Preserve a core-spike warning if no clean template demonstrates emission.
        priority = (:fit_failed, :insufficient_support, :not_detected, :spike_ambiguous, :candidate)
        best = argmax(trials) do trial
            r = trial[j]
            (findfirst(==(r.status),priority), isfinite(r.score) ? r.score : -Inf)
        end
        best[j]
    end
end
