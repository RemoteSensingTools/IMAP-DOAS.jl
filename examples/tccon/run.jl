#!/usr/bin/env julia

using HDF5: attributes, create_group, h5open
using Printf: @printf
using SHA: sha256
using SparseArrays: sparse
import AtmosphericAbsorption as AA
import IMAPDOAS as I
import TOML

const SPECTRUM = "pa20041222saaaaa.001"
const GGG_NAME = "pa20041222saaaaa.019"
# GGG zenaz, evaluated for the date, time and location in this OPUS header.
const GGG_VELOCITY_FACTOR = 0.9999989043306731
const WINDOW = "park_falls"

function opus_spectrum(path)
    header = Dict{String,String}()
    for row in eachline(path * ".hdr")
        match = Base.match(r"^  ([A-Z0-9]+): (.+)$", row)
        isnothing(match) || (header[match[1]] = strip(match[2]))
    end
    number(name) = parse(Float64, header[name])
    count = parse(Int, header["NPT"])
    header["DXU"] == "WN" && header["APF"] == "BX" && header["DPF"] == "1" ||
        error("Expected an unapodized Float32 spectrum on a wavenumber grid")
    observed = open(path) do io
        # OPUS directory starts at the byte offset stored after its 12-byte
        # preamble. Data entries store 32-bit words, and pointers use bytes.
        read(io, 4) == UInt8[0x0a, 0x0a, 0xfe, 0xfe] || error("Invalid OPUS signature")
        seek(io, 12)
        directory, _, entries = ntuple(_ -> Int(ltoh(read(io, UInt32))), 3)
        seek(io, directory)
        records = [ntuple(_ -> Int(ltoh(read(io, UInt32))), 3) for _ in 1:entries]
        _, _, offset = only(entry for entry in records
                            if mod(entry[1], 32768) == 1031 && entry[2] == count)
        seek(io, offset)
        raw = read!(io, Vector{UInt32}(undef, count))
        Float64.(reinterpret(Float32, ltoh.(raw))) .* number("CSF")
    end
    return (; wavenumber=range(number("FXV"), number("LXV"); length=count), observed,
              opd=number("OPL"), fov=number("FOV") * 1e-3, snr=number("SNR"))
end

function read_profile(path, ray_path)
    source = readlines(path)
    position = findfirst(row -> strip(row) == "Next Spectrum:" * GGG_NAME, source)
    isnothing(position) && error("GGG profile missing for $GGG_NAME")
    header_count, _, level_count = parse.(Int, split(source[position+1]))
    header = position + header_count
    names = String.(split(source[header]))
    values = hcat([parse.(Float64, split(row)) for row in source[header+1:header+level_count]]...)
    column(name) = vec(values[only(findall(==(name), names)), :])

    ray = split(only(row for row in eachline(ray_path) if startswith(row, GGG_NAME)))
    height = column("Height")
    atmosphere = height .>= 0                     # skip laboratory cell levels
    slant_km = parse.(Float64, ray[10:end])
    length(slant_km) == count(atmosphere) || error("Profile and ray levels differ")
    zmin = parse(Float64, ray[7])
    sza = parse(Float64, ray[4])
    fov = parse(Float64, ray[6])
    return (; height=height[atmosphere], pressure=1013.25 .* column("Pres")[atmosphere],
              temperature=column("Temp")[atmosphere], density=column("Density")[atmosphere],
              water=column("1h2o")[atmosphere], co2=column("1co2")[atmosphere],
              methane=column("1ch4")[atmosphere], slant_km, zmin, sza, fov)
end

function dry_vertical_column(profile)
    # Integrate log-linear air density and linear nodal weights vertically.
    # Ray lengths below are separate and enter only the spectral model.
    molecules = zeros(length(profile.height))
    nodes = (-sqrt(3 / 5), 0.0, sqrt(3 / 5))
    weights = (5 / 9, 8 / 9, 5 / 9)
    for i in 1:length(molecules)-1
        dz = profile.height[i+1] - profile.height[i]
        lower = clamp((profile.zmin - profile.height[i]) / dz, 0, 1)
        span = (1 - lower) / 2
        for (node, weight) in zip(nodes, weights)
            fraction = lower + span * (1 + node)
            density = profile.density[i] * (profile.density[i+1] / profile.density[i])^fraction
            amount = density * dz * 1e5 * span * weight
            molecules[i] += (1 - fraction) * amount
            molecules[i+1] += fraction * amount
        end
    end
    return molecules .* (1 .- profile.water)
end

function fts_response(grid, detectors, opd, fov, half_width)
    rows, columns, values = Int[], Int[], Float64[]
    # Integrate a symmetric angular box with three Gauss nodes. The boxcar
    # broadens the sinc by the finite spectrometer aperture.
    nodes = (-sqrt(3 / 5), 0.0, sqrt(3 / 5))
    weights = (5 / 18, 4 / 9, 5 / 18)
    for (row, center) in pairs(detectors)
        # grid is ordered by increasing wavelength, hence descending cm⁻¹.
        low = searchsortedfirst(grid, center + half_width; rev=true)
        high = searchsortedlast(grid, center - half_width; rev=true)
        samples = low:high
        box_width = center * fov^2 / 8
        kernel = map(view(grid, samples)) do point
            offset = point - center
            sinc_box = sum(weight * sinc(2 * opd * (offset + node * box_width / 2))
                           for (node, weight) in zip(nodes, weights))
            return sinc_box * (1 - (offset / half_width)^2)^2
        end
        append!(rows, fill(row, length(samples)))
        append!(columns, samples)
        append!(values, kernel ./ sum(kernel))
    end
    return sparse(rows, columns, values, length(detectors), length(grid))
end

function gas_depth(line_list, wavelength, profile, gas, abundance)
    port = AA.HitranPort(line_list; edition="GGG2020")
    ν = 1e7 ./ wavelength
    cutoff = 12.0
    lines = AA.load_lines(port; mol=gas, ν_min=last(ν)-cutoff-1, ν_max=first(ν)+cutoff+1)
    isempty(lines.ν0) && error("No $gas lines found in the fitting interval")
    model = AA.LineByLineModel(lines; wing_cutoff=cutoff)
    slant_column = 1e5 .* profile.slant_km .* profile.density .* abundance
    # Line-by-line spectroscopy is evaluated at each wavelength: no ABSCO lookup applies.
    return I.optical_depth(model, wavelength, profile.pressure, profile.temperature, slant_column;
                           absco_interpolation=nothing)
end

function reference_co2(path)
    record = split(only(row for row in eachline(path) if startswith(strip(row), GGG_NAME)))
    return parse(Float64, record[13])
end

function main(args)
    length(args) == 4 || error("usage: run.jl GGG_ROOT TELLURIC_161 TOON_108 OUTPUT_DIRECTORY")
    ggg_root, telluric, toon, output = abspath.(args)
    spectrum_path = joinpath(ggg_root, "src", "i2s", "spectra", "benchmark", SPECTRUM)
    reference_dir = joinpath(ggg_root, "install", "benchmark_results")
    profile_path = joinpath(reference_dir, "pa_ggg_benchmark.mav")
    ray_path = joinpath(reference_dir, "pa_ggg_benchmark.ray")
    column_path = joinpath(reference_dir, "co2_6220.pa_ggg_benchmark.col")
    spectrum = opus_spectrum(spectrum_path)
    profile = read_profile(profile_path, ray_path)
    recipe = TOML.parsefile(joinpath(@__DIR__, "recipe.toml"))
    recipe["solar"]["file"] = toon
    recipe["solar"]["disk_fraction"] = profile.fov / 0.0092
    lower, upper = recipe["windows"][WINDOW]["range_cm1"]

    channels = reverse(findall(ν -> lower <= ν <= upper, spectrum.wavenumber))
    detector = spectrum.wavenumber[channels]
    measurement = spectrum.observed[channels]
    continuum_scale = maximum(measurement)
    half_width = 0.45
    step = 0.0015
    margin = half_width + 0.06
    wavenumber = collect((ceil((upper + margin) / step) * step):-step:(lower - margin))
    wavelength = 1e7 ./ wavenumber
    response = fts_response(wavenumber, detector, spectrum.opd, spectrum.fov, half_width)
    co2 = gas_depth(telluric, wavelength, profile, "CO2", profile.co2)
    water = gas_depth(telluric, wavelength, profile, "H2O", profile.water)
    methane = gas_depth(telluric, wavelength, profile, "CH4", profile.methane)
    dry_air = dry_vertical_column(profile)
    xco2_prior = sum(dry_air .* profile.co2 ./ (1 .- profile.water)) / sum(dry_air)

    mkpath(output)
    scene_path, recipe_path, run_path = joinpath.(Ref(output), ("scene.h5", "recipe.toml", "run.toml"))
    all(!ispath, (scene_path, recipe_path, run_path, joinpath(output, "result.h5"))) ||
        error("Choose an output directory without a previous TCCON run")
    h5open(scene_path, "w") do file
        info = attributes(file)
        info["spectrum"] = SPECTRUM
        info["ggg_reference_spectrum"] = GGG_NAME
        info["ggg_reference_co2_scale"] = reference_co2(column_path)
        info["ggg_solar_zenith_deg"] = profile.sza
        for (id, path) in (("spectrum", spectrum_path), ("header", spectrum_path * ".hdr"),
                           ("profile", profile_path), ("ray", ray_path), ("telluric", telluric))
            info[id * "_sha256"] = bytes2hex(open(sha256, path))
        end
        g = create_group(file, "windows/$WINDOW")
        g["wavelength_nm"], g["detector_nm"] = wavelength, 1e7 ./ detector
        g["radiance"] = measurement ./ continuum_scale
        g["noise_sigma"] = fill(inv(spectrum.snr), length(measurement))
        g["solar_doppler_factor"] = GGG_VELOCITY_FACTOR
        g["incident_airmass"], g["viewing_airmass"] = 1.0, 0.0
        g["pressure_hpa"], g["temperature_k"] = profile.pressure, profile.temperature
        g["optical_depth/CO2"], g["optical_depth/H2O"], g["optical_depth/CH4"] = co2, water, methane
        g["dry_air_column"] = dry_air
        g["prior_vmr/CO2"] = profile.co2 ./ (1 .- profile.water)
        g["response/colptr"], g["response/rowval"], g["response/nzval"] =
            response.colptr, response.rowval, response.nzval
    end
    open(io -> TOML.print(io, recipe), recipe_path, "w")
    write(run_path, """
    run_version = 1
    recipe = "recipe.toml"
    scene = "scene.h5"
    output = "result.h5"
    """)
    result_path = I.run_retrieval(I.read_run(run_path))
    h5open(result_path, "r") do result
        fit = result["soundings/1/$WINDOW/1"]
        state, names = read(fit["state"]), read(fit["names"])
        residual = read(fit["residual"])
        scale = state[only(findall(==("co2"), names))]
        @printf("Prior dry-air column CO₂ %.2f ppm; fitted scale %.5f (%.2f ppm)\n",
                1e6*xco2_prior, scale, 1e6*xco2_prior*scale)
        @printf("RMS residual %.3f%% of normalized continuum over %d detector samples\n",
                100*sqrt(sum(abs2, residual) / length(residual)), length(residual))
        @printf("GGG full-window CO₂ scale %.5f; IMAP status %s\n",
                reference_co2(column_path), read(attributes(fit)["status"]))
    end
    return result_path
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
