# Paired radiance-space experiment. Input spectra and units are in docs/red-window-study.md.
include("check_red_oxygen.jl")
using LinearAlgebra: rank

const RED_LINES = (772.03843, 772.24333, 772.36124) # HITRAN2024 vacuum nm
const RED_REFERENCE = 771.405                         # same continuum reference for both fits

function red_tables(water_file)
    λ = 770.2:0.0005:773.3 # margin for both sounding Doppler factors
    solar, oxygen, _ = red_spectroscopy(λ)
    water = readdlm(water_file, ',', Float64; skipstart=1)
    return (; solar=(λ,solar), oxygen=(λ,oxygen), water=(water[:,1],water[:,end]))
end

"""Convolve Doppler-shifted reflected sunlight and the oxygen and wavelength perturbations."""
function measured_basis(d, λ, tables, spacecraft, sun, airmass)
    c = 299792458.0
    ground = λ ./ (1 - spacecraft/c)
    sunlight = interp.(Ref(tables.solar[1]), Ref(tables.solar[2]), ground ./ (1 + sun/c))
    cross(table) = interp.(Ref(table[1]), Ref(table[2]), ground)
    # Reference vertical columns in molecules/cm². Fit an effective coefficient for the O₂ imprint.
    no_o2 = sunlight .* exp.((-6.69e22 * airmass) .* cross(tables.water))
    oxygen = no_o2 .* expm1.((-4.45e24 * airmass) .* cross(tables.oxygen))
    function derivative(v)
        slope = similar(v)
        slope[2:end-1] .= (v[3:end] .- v[1:end-2]) ./ (2step(λ))
        slope[1], slope[end] = slope[2], slope[end-1]
        return slope
    end
    B, D, shift, solar_shift = eachcol(d.response * hcat(no_o2, oxygen, derivative(no_o2 .+ oxygen),
                                                         derivative(no_o2)))
    x = d.wave .- RED_REFERENCE
    continuum = hcat(B, B .* x, B .* x.^2, ones(length(x)))
    return hcat(continuum,D,shift), hcat(continuum,solar_shift), d.wave ./ (1 - spacecraft/c)
end

"""Linearized, noise-weighted radiance fit with an apparent additive SIF and free O₂ imprint."""
function measured_fit(A, y, σ, selected)
    length(selected) >= 12 || return nothing
    W = A[selected,:] ./ σ[selected]
    rank(W) == size(W,2) || return nothing
    β = W \ (y[selected] ./ σ[selected])
    continuum = β[1] + β[4] # reflected continuum plus additive radiance at the shared reference
    continuum > 0 && β[1] > 0 || return nothing
    return (; β, continuum, sif=β[4]/continuum, oxygen=size(A,2) == 6 ? β[5]/β[1] : NaN)
end

"""Shoulder-corrected absorption on held-out pixels, as a fraction of the fitted continuum."""
function heldout_depth(wave, center, good, empirical, predicted)
    # Both flanks are required. Interpolate between their mean residuals to remove a local slope.
    idx(lo,hi) = findall(i -> good[i] && lo <= wave[i] - center <= hi, eachindex(wave))
    core, left, right = idx(-0.018,0.018), idx(-0.065,-0.038), idx(0.038,0.065)
    any(isempty,(core,left,right)) && return (NaN,NaN)
    avg(v,i) = sum(view(v,i))/length(i)
    a = (avg(wave,core)-avg(wave,left))/(avg(wave,right)-avg(wave,left))
    depth(v) = avg(v,core) - ((1-a)*avg(v,left) + a*avg(v,right))
    return depth(empirical), depth(predicted)
end

function measured_red(header_path, science_path, output, water, stride)
    stride >= 1 || throw(ArgumentError("frame stride must be positive"))
    if ispath(output) && any(input -> samefile(input, output), (header_path,science_path,water))
        throw(ArgumentError("choose a CSV output path distinct from the inputs"))
    end
    tables = red_tables(water)
    λ = 770.4:0.0005:773.10
    h5open(header_path) do h
        h5open(science_path) do obs
            source(key) = haskey(obs,key) ? obs[key] : h[key]
            radiance = obs["SoundingMeasurements/radiance_o2"]
            geo(name) = read(obs["SoundingGeometry/sounding_" * name])
            id, qual, sza, vza, vsc, vsun = geo.(("id","qual_flag","solar_zenith","zenith",
                                                   "relative_velocity","solar_relative_velocity"))
            if realpath(header_path) != realpath(science_path)
                refids = h["SoundingGeometry/sounding_id"][:,1]
                same_ids = any(col -> col == refids, eachcol(id))
                native_dispersion = "InstrumentHeader/dispersion_coef_samp"
                same_dispersion = haskey(obs,native_dispersion) &&
                    obs[native_dispersion][:,:,1] == h[native_dispersion][:,:,1]
                same_ids || same_dispersion || error("science subset and calibration need shared IDs or matching dispersion")
            end
            maxsignal = Float64(source("Metadata/MaxMS")[1])
            open(output,"w") do io
                columns = ["sounding_id","frame","footprint","sif_base","sif_extended",
                           "o2_scale_base","o2_scale_extended","base_pixels","extended_pixels",
                           "sif_extended_flag0","n_extended_flag0","core_chi2_o2","core_chi2_no_o2"]
                for center in RED_LINES
                    append!(columns, ["depth_$center", "predicted_$center"])
                end
                println(io, join(columns, ','))
                for fp in axes(id,1)
                    d = red_response(h, fp, λ; mask_values=(0,2))
                    snr = source("InstrumentHeader/snr_coef")[:, :, fp, 1][:,d.pixels]
                    for frame in 1:stride:size(id,2)
                        qual[fp,frame] == 0 && 0 <= sza[fp,frame] <= 70 && 0 <= vza[fp,frame] < 85 || continue
                        sc, sun = vsc[fp,frame], vsun[fp,frame]
                        abs(sc) <= 10000 && abs(sun) <= 35000 || continue
                        raw = Float64.(radiance[:,fp,frame][d.pixels])
                        good = isfinite.(raw) .& (raw .> 0)
                        σ = maxsignal/100 .* sqrt.(100 .* abs.(raw) ./ maxsignal .* snr[1,:].^2 .+ snr[2,:].^2)
                        good .&= isfinite.(σ) .& (σ .> 0)
                        extended = good .& (771.08 .<= d.wave .<= 772.48)
                        base = findall(extended .& (d.wave .<= 771.73) .& (d.flags .== 0))
                        length(base) >= 12 || continue
                        scale = median(raw[base])
                        y = raw ./ scale
                        airmass = secd(sza[fp,frame]) + secd(vza[fp,frame])
                        A, Aoff, ground = measured_basis(d, λ, tables, sc, sun, airmass)
                        away = [all(c -> abs(w-c) > 0.032, RED_LINES) for w in ground]
                        clean = findall(extended .& (d.flags .== 0))
                        train, core = findall(extended .& away), findall(extended .& .!away)
                        isempty(core) && continue
                        fits = map((base,findall(extended),clean,train)) do indices
                            measured_fit(A, y, σ ./ scale, indices)
                        end
                        any(isnothing,fits) && continue
                        b,e,flag0,hold = fits
                        off = measured_fit(Aoff, y, σ ./ scale, train)
                        isnothing(off) && continue
                        core_chi2(basis, fit) = sum(abs2, ((basis[core,:]*fit.β .- y[core]) .* scale) ./ σ[core])/length(core)
                        predicted = -A[:,5] .* hold.β[5]
                        empirical = A*hold.β .+ predicted .- y
                        depths = map(RED_LINES) do center
                            heldout_depth(ground, center, extended, empirical ./ hold.continuum,
                                          predicted ./ hold.continuum)
                        end
                        println(io, join((id[fp,frame],frame,fp,b.sif,e.sif,b.oxygen,e.oxygen,
                                          length(base),count(extended),flag0.sif,length(clean),
                                          core_chi2(A,hold),core_chi2(Aoff,off),Iterators.flatten(depths)...), ','))
                    end
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 5 || error("expected header L1B, science L1B, output CSV, H₂O CSV, frame stride")
    measured_red(ARGS[1:4]..., parse(Int,ARGS[5]))
end
