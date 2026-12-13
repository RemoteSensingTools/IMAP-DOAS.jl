using HDF5, Statistics
import IMAPDOAS
using IMAPDOAS: read_fit, photon_to_mw_m2_sr_nm   # photon radiance per µm to mW m⁻² sr⁻¹ nm⁻¹, h c / λ

# The retrieval product: CDF-5 with all spectra.
const FORMAT = IMAPDOAS.RetrievalIO.CDF5()

const SIF_757 = (; id="fluorescence_757nm", nominal_nm=757, archived=30:92, official=38:89)
const SIF_771 = (; id="fluorescence_771nm", nominal_nm=771, archived=780:833, official=780:833)
rms(values) = isempty(values) ? NaN : sqrt(mean(abs2,values))

function idp_pixels(idp, calibration, footprint, frame, band, pixels, measured, noise; strict=true)
    spectrum(a) = Float64.(view(a,:,footprint,frame))
    wavenumber = spectrum(idp.wavenumber)
    log_measured = spectrum(idp.measured)
    log_modeled = spectrum(idp.modeled)
    log_noise = spectrum(idp.noise)
    mismatch(reason) = strict ? error(reason) : nothing
    length(wavenumber) == length(band.official) || return mismatch("unexpected IDP spectral dimension")
    valid = @. isfinite(wavenumber) && wavenumber > 0 &&
               isfinite(log_measured) && log_measured > 0 &&
               isfinite(log_modeled) && log_modeled > 0 &&
               isfinite(log_noise) && log_noise > 0
    matched = Dict{Int,Int}()
    wavelength_match = true
    for j in findall(valid)
        λ = 1e7 / wavenumber[j]
        p = band.official[j]
        1 < p < length(calibration) || return mismatch("IDP detector mapped to band boundary")
        spacing = min(calibration[p]-calibration[p-1],calibration[p+1]-calibration[p])
        wavelength_match &= abs(calibration[p]-λ) < spacing/2
        matched[p] = j
    end
    isempty(matched) && return mismatch("no valid IDP samples in the declared detector interval $(band.official)")
    if !wavelength_match
        # Fitted wavelength shifts can exceed half a physical pixel. Confirm
        # the ordered sample IDs from the independent L1B and IDP measurements.
        comparison = [abs(exp(log_measured[matched[p]])-measured[i])/noise[i]
                      for (i,p) in pairs(pixels) if haskey(matched,p) &&
                      isfinite(measured[i]) && 0 < noise[i] < Inf]
        length(comparison) >= 4 && all(<=(0.003),comparison) ||
            return mismatch("IDP samples cannot be verified by wavelength or measured L1B radiance")
    end
    method = wavelength_match ? "calibration" : "measured_radiance"
    return (; matched, log_measured, log_modeled, method)
end

function comparison_inputs(l1b, archive, band)
    sounding_id = "SoundingGeometry/sounding_id"
    l1_ids, idp_ids = read(l1b,sounding_id), read(archive,sounding_id)
    samples = size(l1b["SoundingMeasurements/radiance_o2"],1)
    coeff = read(l1b,"InstrumentHeader/dispersion_coef_samp")
    calibration = [[1000*evalpoly(p, view(coeff,:,fp,1)) for p in 1:samples] for fp in axes(coeff,2)]
    data(name) = read(archive,"DOASFluorescence/$(name)_$(band.nominal_nm)nm_idp")
    uncertainty = read(archive,"DOASFluorescence/fluorescence_radiance_$(band.nominal_nm)nm_uncert_idp")
    flag = read(archive,"DOASFluorescence/fluorescence_$(band.nominal_nm)nm_processing_flag_idp")
    idp = (; flag,uncertainty,wavenumber=data("wavenumber"),measured=data("measured_log_radiance"),
           modeled=data("modeled_log_radiance"),noise=data("measured_log_radiance_uncert"),
           chi2=data("residual_reduced_chi2_fluorescence"),sif=data("fluorescence_radiance"))
    return (; l1_ids, idp_ids, calibration, idp)
end

# `fit` is the product's fit of `row` (`read_fit`), `column` reads a product
# variable and `product` is the `IMAPDOAS.ColumnarProduct`.
function score_sif(fit, row, column, product, inputs, band; spectra=true, strict=true)
    sid, frame, fp = column("sounding_id")[row], Int(column("frame")[row]), Int(column("footprint")[row])
    inputs.l1_ids[fp,frame] == sid == inputs.idp_ids[fp,frame] || error("sounding ID mismatch")
    calibration = inputs.calibration[fp]
    id = band.id
    # The band's fit group has the one window `id`: per-window values are its first entry.
    window_value(name) = column("$(id)__$name")[1,row]
    only(column("$(id)__fit_space")) == "log_radiance" || error("expected the historical log-radiance path")
    isnothing(fit.spectra) && error("the product keeps no spectra (product.spectra = \"all\")")
    pixels = Int.(IMAPDOAS.window_pixels(product,id,"detector_pixel",1,row))
    reference_pixel = Int(window_value("sif_reference_pixel"))
    pixels in (band.archived,band.official) ||
        error("expected the archived $(band.archived) or official $(band.official) detector interval")
    reference_pixel == pixels[length(pixels) ÷ 2 + 1] ||
        error("continuum reference does not match the chosen detector interval")
    wave = fit.spectra.detector_nm
    all(isapprox.(wave,calibration[pixels]; atol=1e-5, rtol=0)) || error("native detector map differs from L1B")
    unit_factor = photon_to_mw_m2_sr_nm(band.nominal_nm)
    scale = window_value("radiance_scale_photons")
    measured, modeled, noise = (scale .* getproperty(fit.spectra,k) for k in (:radiance,:modeled,:noise_sigma))
    mask = Bool.(fit.spectra.mask)
    idp = inputs.idp
    scalar(a) = Float64(a[fp,frame])
    flag = Int(idp.flag[fp,frame])
    idp_measured = fill(NaN,length(pixels))
    idp_modeled = fill(NaN,length(pixels))
    mapped = flag == 0 ? idp_pixels(idp,calibration,fp,frame,band,pixels,measured,noise;strict) : nothing
    idp_count = isnothing(mapped) ? 0 : length(mapped.matched)
    if !isnothing(mapped)
        for (i,pixel) in pairs(pixels)
            j = get(mapped.matched,pixel,0)
            j == 0 && continue
            idp_measured[i] = exp(mapped.log_measured[j])
            idp_modeled[i] = exp(mapped.log_modeled[j])
        end
    end
    good = mask .& isfinite.(modeled)
    common = good .& isfinite.(idp_modeled) .& (flag == 0)
    common_pixels = pixels[common]
    status = fit.status
    factor = photon_to_mw_m2_sr_nm.(wave)
    julia_residual = ifelse.(good, (measured.-modeled).*factor, NaN)
    idp_residual = ifelse.(common,(measured.-idp_modeled).*factor, NaN)
    names = fit.names
    state = fit.state
    coefficient(k) = state[only(findall(==("$id.P$k"),names))]
    archived_reference = band.archived[length(band.archived) ÷ 2 + 1]
    offset = archived_reference - reference_pixel
    sif = scale*unit_factor*window_value("sif_amplitude")
    sif_at_reference = sif*exp(coefficient(1)*offset + coefficient(2)*offset^2/1000)
    reference_product = NamedTuple{(Symbol("julia_sif_at_pixel_$(archived_reference)_mw"),)}((sif_at_reference,))
    example = (; sounding_id=sid, frame, footprint=fp, julia_status=status, idp_flag=flag,
        julia_pixels=count(mask), idp_pixels=idp_count, common_pixels=count(common),
        idp_detector_match=isnothing(mapped) ? "unavailable" : mapped.method,
        julia_reference_pixel=reference_pixel,
        common_first_pixel=isempty(common_pixels) ? 0 : first(common_pixels),
        common_last_pixel=isempty(common_pixels) ? 0 : last(common_pixels),
        julia_common_rms_mw=rms(julia_residual[common]), idp_common_rms_mw=rms(idp_residual[common]),
        julia_common_rms_sigma=rms((measured-modeled)[common]./noise[common]),
        idp_common_rms_sigma=rms((measured-idp_modeled)[common]./noise[common]),
        measured_difference_rms_sigma=rms((measured-idp_measured)[common]./noise[common]),
        julia_chi2=fit.chi2, julia_chi2_nminus1=column("$(id)__chi2_nminus1")[row],
        idp_chi2=flag == 0 ? scalar(idp.chi2) : NaN,
        julia_sif_mw=sif, reference_product...,
        julia_sif_sigma_mw=scale*unit_factor*window_value("sif_sigma"),
        julia_sif_sigma_legacy_mw=scale*unit_factor*window_value("sif_sigma_legacy"),
        idp_sif_mw=flag == 0 ? unit_factor*scalar(idp.sif) : NaN,
        idp_sif_sigma_mw=flag == 0 ? unit_factor*scalar(idp.uncertainty) : NaN)
    channels = spectra ? [(; sounding_id=sid, pixel=pixels[i], wavelength_nm=wave[i],
        used=Int(mask[i]), common=Int(common[i]), measured_mw=measured[i]*factor[i],
        modeled_mw=modeled[i]*factor[i], idp_modeled_mw=idp_modeled[i]*factor[i],
        noise_mw=good[i] ? noise[i]*factor[i] : NaN,
        julia_residual_mw=julia_residual[i], idp_residual_mw=idp_residual[i]) for i in eachindex(pixels)] : NamedTuple[]
    return example, channels
end

function write_rows(path,rows)
    open(path,"w") do io
        println(io,join(keys(first(rows)),','))
        for row in rows
            println(io,join(values(row),','))
        end
    end
end

function summarize_sif(examples, attempts, footprint)
    rows = isnothing(footprint) ? examples : filter(r -> r.footprint == footprint,examples)
    jobs = isnothing(footprint) ? attempts : filter(r -> r.footprint == footprint,attempts)
    paired = filter(rows) do r
        r.julia_status == "converged" && r.idp_flag == 0 && r.common_pixels > 0 &&
            all(isfinite,(r.julia_common_rms_sigma,r.idp_common_rms_sigma,r.julia_sif_mw,r.idp_sif_mw))
    end
    q(values,p) = isempty(values) ? NaN : quantile(values,p)
    julia_rms = [r.julia_common_rms_sigma for r in paired]
    idp_rms = [r.idp_common_rms_sigma for r in paired]
    Δsif = [r.julia_sif_mw-r.idp_sif_mw for r in paired]
    jχ = [r.julia_chi2 for r in paired]
    iχ = [r.idp_chi2 for r in paired]
    return (; footprint=isnothing(footprint) ? "all" : string(footprint), attempted=length(jobs),
        converged=count(r -> r.status == "converged",jobs), paired=length(paired),
        iteration_limit=count(r -> r.status == "iteration_limit",jobs),
        no_descent=count(r -> r.status == "no_descent",jobs),
        other_status=count(r -> !(r.status in ("converged","iteration_limit","no_descent")),jobs),
        idp_flag_zero=count(r -> r.idp_flag == 0,rows),
        julia_rms_noise_median=q(julia_rms,0.5), julia_rms_noise_p95=q(julia_rms,0.95),
        idp_rms_noise_median=q(idp_rms,0.5), idp_rms_noise_p95=q(idp_rms,0.95),
        paired_sif_difference_median_mw=q(Δsif,0.5), paired_sif_difference_p95_mw=q(Δsif,0.95),
        paired_abs_sif_difference_p95_mw=q(abs.(Δsif),0.95),
        julia_reduced_chi2_median=q(jχ,0.5),julia_reduced_chi2_p95=q(jχ,0.95),
        idp_reduced_chi2_median=q(iχ,0.5),idp_reduced_chi2_p95=q(iχ,0.95),
        julia_nminus1_chi2_median=q([r.julia_chi2_nminus1 for r in paired],0.5),
        paired_min_common_pixels=isempty(paired) ? 0 : minimum(r.common_pixels for r in paired),
        paired_max_common_pixels=isempty(paired) ? 0 : maximum(r.common_pixels for r in paired),
        idp_unmatched=count(r->r.idp_flag==0 && r.idp_pixels==0,rows),
        idp_matched_using_radiance=count(r->r.idp_detector_match=="measured_radiance",rows))
end

"""
Match a historical SIF fit by sounding ID and verify the IDP detector map.
The product records only the file name of its L1B, so `l1bfile` names the L1B
the product was retrieved from.
"""
function compare_sif(resultfile,l1bfile,idpfile,destination,band; spectra=true,strict=true)
    ispath(destination) && throw(ArgumentError("choose a new comparison directory"))
    recorded = IMAPDOAS.RetrievalIO.read_attributes(FORMAT,resultfile)["l1b"]
    basename(l1bfile) == recorded || throw(ArgumentError("the product was retrieved from $recorded, not $(basename(l1bfile))"))
    examples, channels, attempts = NamedTuple[], NamedTuple[], NamedTuple[]
    variables = Dict{String,Any}()
    column(name) = get!(() -> IMAPDOAS.RetrievalIO.read_variable(FORMAT,resultfile,name),variables,name)
    product = IMAPDOAS.ColumnarProduct(FORMAT,resultfile)
    rows = collect(eachindex(column("sounding_id")))
    fits = read_fit(FORMAT,resultfile,rows,band.id)
    h5open(l1bfile) do l1b
        h5open(idpfile) do idp
            inputs = comparison_inputs(l1b,idp,band)
            for row in rows
                fit = fits[row]
                if isnothing(fit)
                    # A sounding without this fit counts with its scene status.
                    push!(attempts,(; footprint=Int(column("footprint")[row]),
                                    status=IMAPDOAS.SCENE_STATUS_MEANINGS[column("status")[row]+1]))
                    continue
                end
                example, detector_rows = score_sif(fit,row,column,product,inputs,band;spectra,strict)
                push!(attempts,(; footprint=example.footprint,status=example.julia_status))
                push!(examples,example)
                append!(channels,detector_rows)
            end
        end
    end
    isempty(examples) && error("no historical $(band.nominal_nm) nm fits in the product")
    mkpath(destination)
    write_rows(joinpath(destination,"comparison.csv"),examples)
    spectra && write_rows(joinpath(destination,"spectra.csv"),channels)
    footprints = sort!(unique([r.footprint for r in attempts]))
    rows = [summarize_sif(examples,attempts,fp) for fp in [nothing;footprints]]
    write_rows(joinpath(destination,"summary.csv"),rows)
end

compare_757(resultfile,l1bfile,idpfile,destination; kwargs...) =
    compare_sif(resultfile,l1bfile,idpfile,destination,SIF_757;kwargs...)

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 4 || error("usage: compare_757.jl RESULT.nc L1B.h5 IDP.h5 NEW_DIRECTORY")
    compare_757(ARGS...)
end
