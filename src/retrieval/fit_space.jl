# The likelihood of a window's fit space (radiance or log radiance), detector radiance
# from the fitted model and the SIF product (`sif_product`, `sif_mw_m2_sr_nm`).
#
# Units: a scene's radiance is in fit units, physical radiance = fit value ×
# `radiance_scale_photons` (1 when the scene has none). The SIF `amplitude` and
# `sigma` below are in those fit units, at the window's `reference_nm` in
# radiance space and at the reported detector pixel in log radiance;
# `relative_amplitude` and `relative_sigma` are dimensionless (SIF over the
# continuum at the reference detector); `continuum` and `sigma_legacy` are in fit
# units; `reference_pixel` is a 1-based detector index.

# A log-radiance likelihood needs positive measured radiance; radiance space accepts signed values.
accepts_signed_radiance(::RadianceSpace) = true
accepts_signed_radiance(::LogRadianceSpace) = false
# The likelihood transforms detector samples after convolution. Its weights
# depend only on the measured radiance and stay fixed throughout the inversion.
fit_measurements(::RadianceSpace,y,noise) = (;y,noise)
function fit_measurements(::LogRadianceSpace,y,noise)
    positive = @. isfinite(y) && y > 0
    safe = ifelse.(positive,y,one(eltype(y)))
    return (; y=ifelse.(positive,log.(safe),eltype(y)(NaN)), noise=noise ./ safe)
end

# Keep radiance the public unit of modeled spectra, residuals and absolute SIF.
detector_radiance(::RadianceSpace, modeled) = modeled
detector_radiance(::LogRadianceSpace, modeled) = exp.(modeled)

function physical_fit(fit,group,k,noise)
    first_row = 1
    modeled = similar(fit.modeled)
    for w in group
        rows = first_row:first_row+length(w.detector_offset_nm)-1
        modeled[rows] .= detector_radiance(w.window.fit_space,view(fit.modeled,rows))
        first_row += length(rows)
    end
    measured = reduce(vcat,map(w -> view(w.y,:,k),group))
    residual = ifelse.(fit.mask,measured .- modeled,eltype(measured)(NaN))
    n = count(fit.mask)
    chi2_nminus1 = n > 1 ? sum(abs2,fit.residual[fit.mask]./noise[fit.mask]) / (n-1) : oftype(fit.chi2,NaN)
    return (;fit...,modeled,residual,fit_residual=fit.residual,fit_noise_sigma=noise,chi2_nminus1)
end

# Generated linear coefficients have flat priors. The log-continuum solver
# regularizes them with σ = ARCHIVE_LOG_CONTINUUM_LINEAR_SIGMA (the archive's
# variance 10³⁰); products report that prior as flat, σ = Inf.
reported_linear_prior_sigma(space) = Inf

# Scenes without a radiance scale carry physical radiance.
scene_radiance_scale(scale) = isfinite(scale) ? Float64(scale) : 1.0

"""
    sif_mw_m2_sr_nm(amplitude, radiance_scale_photons, reference_nm)

SIF in mW m⁻² sr⁻¹ nm⁻¹ from a product's `sif_amplitude` (fit radiance units),
the sounding's `radiance_scale_photons` and the window's `sif_reference_nm`:
`amplitude × radiance_scale_photons × h c / λ` with the W → mW and
µm⁻¹ → nm⁻¹ factors (`photon_to_mw_m2_sr_nm`). It holds where the scale
converts fit radiance to photons s⁻¹ m⁻² sr⁻¹ µm⁻¹, as for native OCO input;
the columnar product stores the per-window factor h c / λ as the table
`<group>__sif_to_mw_m2_sr_nm_per_photon_radiance`.

The result is in the polarization the scene radiance represents (OCO L1B: one
linear polarization; the total intensity of unpolarized SIF is twice this).
In a radiance-space window the amplitude is the SIF at `reference_nm` under
the window's SIF shape. In a log-radiance window it is the continuum times the
relative SIF at the reported detector pixel, and `reference_nm` only labels it
and sets the photon energy (heritage label convention).
"""
sif_mw_m2_sr_nm(amplitude, radiance_scale_photons, reference_nm) =
    amplitude * radiance_scale_photons * photon_to_mw_m2_sr_nm(reference_nm)

# A converged fit that the acceptance policy rejects (reduced-χ² ceiling) is
# `not_accepted`; other rejected fits report their solver status.
unaccepted_reason(status) = status == OE.BatchConverged ? :not_accepted : batch_status(status)

# `accepted` is the recipe's fit-acceptance decision (`accepted_fit`).
function sif_quality(w,status,accepted)
    requested = w.sif_requested
    fitted = !(w.window.emission isa NoEmission)
    usable = fitted && accepted
    reason = !requested ? :not_requested : !fitted ? :fire : usable ? :usable : unaccepted_reason(status)
    return (;window=w.window.id,requested,usable,reason)
end

function sif_product(::RadianceSpace,w,names,x,covariance,status,accepted)
    quality = sif_quality(w,status,accepted)
    missing_value = eltype(x)(NaN)
    i = findfirst(==(sif_term_name(w.window.id)),names)
    amplitude = quality.usable && !isnothing(i) ? x[i] : missing_value
    sigma = quality.usable && !isnothing(i) ? sqrt(max(0,covariance[i,i])) : missing_value
    return (;quality...,amplitude,sigma)
end

function sif_product(::LogRadianceSpace,w,names,x,covariance,status,accepted)
    quality = sif_quality(w,status,accepted)
    missing_value = eltype(x)(NaN)
    pixel = historical_reference_pixel(w)
    if !quality.usable
        return (;quality...,amplitude=missing_value,sigma=missing_value,relative_amplitude=missing_value,
                relative_sigma=missing_value,sigma_legacy=missing_value,continuum=missing_value,reference_pixel=pixel)
    end
    f = only(s for s in w.states if s.kind isa RelativeSIF)
    j = only(findall(==(f.id),names))
    # Evaluate the continuum at the reported detector. Even-order Legendre
    # and Chebyshev terms can contribute there, including to its uncertainty.
    mid = middle_index(w.detector_offset_nm)
    family = w.window.polynomial.basis
    half = eltype(w.detector_offset_nm)(window_half_width_nm(w.window))
    u = continuum_coordinate(family,w,mid,half)
    indices = [only(findall(==(continuum_term_name(w.window.id,k)),names)) for k in 0:w.window.degree]
    terms = [basis_value(family,k,u) for k in 0:w.window.degree]
    continuum = exp(dot(terms,view(x,indices)))
    relative_amplitude = x[j]
    amplitude = continuum*relative_amplitude
    # ∂F/∂cₖ = F φₖ and ∂F/∂f = continuum.
    gradient = [amplitude .* terms; continuum]
    active = [indices; j]
    variance = dot(gradient,view(covariance,active,active),gradient)
    relative_sigma = sqrt(max(0,covariance[j,j]))
    return (;quality...,amplitude,sigma=sqrt(max(0,variance)),relative_amplitude,relative_sigma,
            sigma_legacy=continuum*relative_sigma,continuum,reference_pixel=pixel)
end
