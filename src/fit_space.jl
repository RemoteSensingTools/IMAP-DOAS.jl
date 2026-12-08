# The likelihood transforms detector samples after convolution. Its weights
# depend only on the measured radiance and stay fixed throughout the inversion.
fit_space_name(::RadianceSpace) = "radiance"
fit_space_name(::LogRadianceSpace) = "log_radiance"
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
    units = copy(fit.units)
    modeled = similar(fit.modeled)
    for w in group
        rows = first_row:first_row+length(w.d)-1
        modeled[rows] .= detector_radiance(w.w.fit_space,view(fit.modeled,rows))
        if w.w.fit_space isa LogRadianceSpace
            for degree in 0:w.w.degree
                units[only(findall(==(w.w.id*".P$degree"),fit.names))] = "log_continuum_coefficient"
            end
        end
        first_row += length(rows)
    end
    measured = reduce(vcat,map(w -> view(w.y,:,k),group))
    residual = ifelse.(fit.mask,measured .- modeled,eltype(measured)(NaN))
    n = count(fit.mask)
    chi2_nminus1 = n > 1 ? sum(abs2,fit.residual[fit.mask]./noise[fit.mask]) / (n-1) : oftype(fit.chi2,NaN)
    return (;fit...,units,modeled,residual,fit_residual=fit.residual,fit_noise_sigma=noise,chi2_nminus1)
end

function sif_quality(w,status)
    requested = w.sif_requested
    fitted = !(w.w.emission isa NoEmission)
    usable = fitted && status === :converged
    reason = !requested ? :not_requested : !fitted ? :fire : usable ? :usable : status
    return (;window=w.w.id,requested,usable,reason)
end

function sif_product(::RadianceSpace,w,names,x,covariance,status)
    quality = sif_quality(w,status)
    missing_value = eltype(x)(NaN)
    i = findfirst(==(w.w.id * ".sif"),names)
    amplitude = quality.usable && !isnothing(i) ? x[i] : missing_value
    sigma = quality.usable && !isnothing(i) ? sqrt(max(0,covariance[i,i])) : missing_value
    return (;quality...,amplitude,sigma)
end

function sif_product(::LogRadianceSpace,w,names,x,covariance,status)
    quality = sif_quality(w,status)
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
    mid = length(w.d) ÷ 2 + 1
    family = w.w.polynomial.basis
    half = eltype(w.d)((w.w.range_nm[2]-w.w.range_nm[1])/2)
    u = continuum_coordinate(family,w,mid,half)
    indices = [only(findall(==(w.w.id*".P$k"),names)) for k in 0:w.w.degree]
    terms = [basis_value(family,k,u) for k in 0:w.w.degree]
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
