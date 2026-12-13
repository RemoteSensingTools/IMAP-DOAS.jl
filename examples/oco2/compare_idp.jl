# Score new and operational SIF spectra on the same detector pixels.
using HDF5, Statistics, IMAPDOAS

# The retrieval product: CDF-5 with all spectra (`evaluate_replay.jl` writes it).
const FORMAT = IMAPDOAS.RetrievalIO.CDF5()

"""Compare one retrieval window with matching operational IDP log-radiance samples."""
function score_idp(scene, fit, archive, calibration, frame, fp, window, label)
    group = archive["DOASFluorescence"]
    dataset(name) = group["$(name)_$(label)nm_idp"]
    native_vector(name) = Float64.(dataset(name)[:,fp,frame])
    scalar(name) = Float64(dataset(name)[fp,frame])
    flag = Int(group["fluorescence_$(label)nm_processing_flag_idp"][fp,frame])
    input = scene["windows/$window"]
    pixels = read(input["detector_pixel"])
    isnothing(fit.spectra) && error("the product keeps no spectra (product.spectra = \"all\")")
    x = fit.spectra.detector_nm
    x == read(input["detector_nm"]) || error("retrieval changed its detector grid")
    all(isapprox.(x,calibration[pixels];atol=1e-5,rtol=0)) || error("wrong L1B detector map")
    mask = Bool.(fit.spectra.mask)
    status = fit.status
    k = only(findall(==("$window.sif"),fit.names))
    sif = fit.state[k]
    scale = read(input["radiance_scale_photons"])
    new_chi = fit.chi2
    # SIF in mW m⁻² sr⁻¹ nm⁻¹ at the IDP label wavelength from native photon radiance.
    base = (; window=label, imap_status=status, idp_flag=flag, imap_pixels=count(mask),
              imap_chi2=new_chi, imap_sif_mw=IMAPDOAS.sif_mw_m2_sr_nm(sif,scale,label))
    empty_scores = (; idp_pixels=0, common_pixels=0, idp_chi2=NaN, imap_common_rms=NaN,
        idp_common_rms=NaN, obs_difference_rms_sigma=NaN, idp_chi_denom=NaN, idp_sif_mw=NaN)
    flag == 0 && status == "converged" || return merge(base,empty_scores)
    ν = native_vector("wavenumber")
    obs, model, σ = native_vector("measured_log_radiance"), native_vector("modeled_log_radiance"),
                    native_vector("measured_log_radiance_uncert")
    valid = isfinite.(ν) .& (ν .> 0) .& isfinite.(σ) .& (σ .> 0) .&
            (obs .> 0) .& (model .> 0) .& isfinite.(obs) .& isfinite.(model)
    # IDP stores fitted wavelengths. Map to nearest calibrated L1B centre, checking
    # the half-pixel tolerance and uniqueness before comparing detector samples.
    lookup = Dict{Int,Int}()
    for j in findall(valid)
        λ = 1e7 / ν[j]
        p = argmin(abs.(calibration .- λ))
        spacing = min(calibration[min(p+1,end)]-calibration[p],calibration[p]-calibration[max(p-1,1)])
        abs(calibration[p]-λ) < spacing/2 || error("ambiguous IDP detector at $λ nm")
        haskey(lookup,p) && error("multiple IDP samples at pixel $p")
        lookup[p] = j
    end
    Set(keys(lookup)) == Set(pixels) || error("archived and requested detector masks differ at $label nm")
    measured = read(input["radiance"])
    fitted = fit.spectra.modeled
    ni = findall(mask)
    ai = [lookup[pixels[i]] for i in ni]
    old = (obs .- model) ./ σ
    # Both models use the archived measurement and its log-radiance uncertainty here.
    new = (obs[ai] .- log.(scale .* fitted[ni])) ./ σ[ai]
    observed_diff = (obs[ai] .- log.(scale .* measured[ni])) ./ σ[ai]
    rms(v) = sqrt(mean(abs2,v))
    idp_chi = scalar("residual_reduced_chi2_fluorescence")
    scores = (; idp_pixels=count(valid), common_pixels=length(ni), idp_chi2=idp_chi,
        imap_common_rms=rms(new), idp_common_rms=rms(old[ai]), obs_difference_rms_sigma=rms(observed_diff),
        idp_chi_denom=sum(abs2,old[valid])/idp_chi, idp_sif_mw=scalar("fluorescence_radiance")*unit_factor)
    return merge(base,scores)
end

function compare_idp(scenefile, resultfile, l1file, idpfile, destination)
    ispath(destination) && error("choose a new output file")
    column(name) = IMAPDOAS.RetrievalIO.read_variable(FORMAT,resultfile,name)
    sids,frames,footprints = column("sounding_id"),column("frame"),column("footprint")
    fits = Dict(w=>read_fit(FORMAT,resultfile,collect(eachindex(sids)),w) for w in ("w758","w770"))
    h5open(scenefile) do scenes
        h5open(l1file) do l1
            h5open(idpfile) do archive
                ids = read(archive["SoundingGeometry/sounding_id"])
                raw_ids = read(l1["SoundingGeometry/sounding_id"])
                keys_by_id = Dict(read(attributes(f)["sounding_id"])=>k for k in keys(scenes["soundings"])
                                  for f in (scenes["soundings/$k"],))
                rows = NamedTuple[]
                for row in eachindex(sids)
                    sid,frame,fp = sids[row],Int(frames[row]),Int(footprints[row])
                    raw_ids[fp,frame] == sid == ids[fp,frame] || error("L1B / IDP identity mismatch")
                    scene = scenes["soundings/$(keys_by_id[sid])"]
                    coeff = l1["InstrumentHeader/dispersion_coef_samp"][:,fp,1]
                    calibration = [1000*evalpoly(p,coeff) for p in 1:size(l1["SoundingMeasurements/radiance_o2"],1)]
                    for (window,label) in (("w758",757),("w770",771))
                        fit = fits[window][row]
                        isnothing(fit) && error("sounding $sid has no $window fit")
                        score = score_idp(scene, fit, archive, calibration, frame, fp, window, label)
                        push!(rows,merge((;sounding_id=sid,frame,footprint=fp),score))
                    end
                end
                open(destination,"w") do io
                    println(io,join(keys(first(rows)),','))
                    for r in rows
                        println(io,join(values(r),','))
                    end
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==5 || error("usage: compare_idp.jl SCENE.h5 RESULT.nc L1B.h5 IDP.h5 NEW.csv")
    compare_idp(ARGS...)
end
