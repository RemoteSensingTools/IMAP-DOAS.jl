#!/usr/bin/env julia
"""Freeze OCO detector protections for three Fraunhofer line cores and terrestrial K I D1."""
module OCOSpikeCalibration

using HDF5: h5open
using SHA: sha256
using TOML: print as print_toml

const SOLAR_CORES_NM = (769.7744, 769.8905, 770.1099)
const K_D1_NM = 770.108
const PEAK_FRACTION = 0.70

function interpolate(x, y, q)
    first(x) <= q <= last(x) || return 0.0
    i = clamp(searchsortedlast(x,q),1,length(x)-1)
    t = (q-x[i])/(x[i+1]-x[i])
    return (1-t)*y[i] + t*y[i+1]
end

# The local baseline joins the two shoulders ±25 pm from the nominal feature.
# Trapezoid weights integrate only that feature's missing solar radiance.
function solar_core(wavelength, solar, center)
    lo,hi = center-0.025,center+0.025
    first(wavelength)<=lo<hi<=last(wavelength) || error("solar table does not cover $center nm")
    nodes = vcat(lo,filter(x->lo<x<hi,wavelength),hi)
    length(nodes)>=7 || error("solar table undersamples $center nm")
    values = interpolate.(Ref(wavelength),Ref(solar),nodes)
    baseline = first(values) .+ (last(values)-first(values)) .* ((nodes .- lo)/(hi-lo))
    depth = max.(0,baseline .- values)
    maximum(depth)>0 || error("solar table lacks an absorption core at $center nm")
    widths = diff(nodes)
    weights = depth .* (vcat(0,widths) + vcat(widths,0)) ./ 2
    return (;nodes,weights)
end

function calibration(header, footprint)
    coefficients = Float64.(header["dispersion_coef_samp"][:,footprint,1])
    all_flags = header["bad_sample_list"][:,footprint,1]
    detector = [1000*evalpoly(i,coefficients) for i in eachindex(all_flags)]
    pixels = findall(x->769.55 <= x <= 770.38,detector)
    isempty(pixels) && error("footprint $footprint has no native w770 channels")
    span = first(pixels):last(pixels)
    offset = 1000 .* Float64.(header["ils_delta_lambda"][:,span,footprint,1])
    response = Float64.(header["ils_relative_response"][:,span,footprint,1])
    # A unit-area line measured in two channels must use each channel's ILS area.
    for (dx,r) in zip(eachcol(offset),eachcol(response))
        all(isfinite,dx) && all(>(0),diff(dx)) && all(isfinite,r) || error("invalid ILS")
        area = sum(diff(dx) .* (r[1:end-1]+r[2:end]))/2
        area>0 || error("invalid ILS area")
        r ./= area
    end
    return (;pixels,detector=detector[pixels],offset,response,flags=all_flags[pixels])
end

function project_core(cal, core, bounds_pm, residual_pm)
    # Detector wavelength = rest wavelength × physical Doppler factor − fitted residual shift.
    # bounds_pm is the signed displacement at the K reference wavelength. Sample the
    # union over translations at ≤0.25 pm spacing; the resulting pixel list stays fixed.
    lo,hi = extrema(pm*λ/K_D1_NM for pm in bounds_pm for λ in extrema(core.nodes))
    lo -= residual_pm
    hi += residual_pm
    displacement = range(lo,hi;length=max(2,ceil(Int,(hi-lo)/0.25)+1))
    selected = falses(length(cal.pixels))
    score = zeros(length(selected))
    for pm in displacement
        shifted = core.nodes .+ 0.001*pm
        for j in eachindex(score)
            dx = view(cal.offset,:,j)
            r = view(cal.response,:,j)
            score[j] = sum(w*interpolate(dx,r,λ-cal.detector[j]) for (λ,w) in zip(shifted,core.weights))
        end
        peak = maximum(score)
        peak>0 || error("feature outside detector band at $pm pm")
        selected .|= score .>= PEAK_FRACTION*peak
    end
    return cal.pixels[selected .& iszero.(cal.flags)]
end

function calibrate(l1b, scene, target, solar_bounds, terrestrial_bounds, shift_bound)
    for interval in (solar_bounds,terrestrial_bounds)
        all(isfinite,interval) && first(interval)<=last(interval) || error("provide ordered, finite Doppler bounds in pm")
    end
    isfinite(shift_bound) && shift_bound>=0 || error("residual-shift bound must be nonnegative")
    wave,solar = h5open(scene) do f
        soundings=f["soundings"]
        w=soundings[first(sort(collect(keys(soundings))))*"/windows/w770"]
        Float64.(read(w["solar_wavelength_nm"])),Float64.(read(w["solar"]))
    end
    all(isfinite,wave) && all(>(0),diff(wave)) && all(isfinite,solar) || error("prepared solar transmission must be finite and its wavelength grid increasing")
    cores = [solar_core(wave,solar,λ) for λ in SOLAR_CORES_NM]
    potassium = (;nodes=[K_D1_NM],weights=[1.0])
    maps = Dict{String,Vector{Int}}()
    h5open(l1b) do f
        for fp in 1:8
            cal=calibration(f["InstrumentHeader"],fp)
            solar_ids=map(c->project_core(cal,c,solar_bounds,shift_bound),cores)
            k_ids=project_core(cal,potassium,terrestrial_bounds,shift_bound)
            maps[string(fp)] = sort(unique(vcat(solar_ids...,k_ids)))
            println("FP",fp,"  solar ",join((join(ids,',') for ids in solar_ids)," | "),
                    "  K ",join(k_ids,','),"  unique ",length(maps[string(fp)]))
        end
    end
    open(target,"w") do io
        println(io,"# Native one-based detector IDs; separate mission/granule calibration.")
        println(io,"# Calibration: ",basename(realpath(l1b)),". Solar source: ",basename(scene))
        digest=bytes2hex(sha256(reinterpret(UInt8,vcat(wave,solar))))
        println(io,"# Native Float64 wavelength_nm + solar SHA-256: ",digest)
        println(io,"# Detector-frame Doppler allowance at 770.108 nm (pm): solar ",solar_bounds,
            ", terrestrial ",terrestrial_bounds,"; residual wavelength shift ±",shift_bound," pm.")
        println(io,"# Minimum relative core sensitivity 0.70; static bad pixels excluded.")
        print_toml(io,Dict("windows"=>Dict("w770"=>Dict("spike_eof"=>Dict("footprints"=>maps))));sorted=true)
    end
    return maps
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==8 || error("calibrate_spike_pixels.jl L1B SCENE.h5 MAP.toml SOLAR_MIN_PM SOLAR_MAX_PM EARTH_MIN_PM EARTH_MAX_PM RESIDUAL_PM")
    a,b,c,d,e=parse.(Float64,ARGS[4:8])
    OCOSpikeCalibration.calibrate(ARGS[1:3]...,(a,b),(c,d),e)
end
