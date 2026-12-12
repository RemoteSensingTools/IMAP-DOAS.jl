# Native OCO L1B and Met files: variable mapping, calibration, quality flags and the
# sounding-ID join of spectra and meteorology. Units are converted at this boundary.

const OCO_BAND_NAMES = ("o2", "weak_co2", "strong_co2")

const NativeCalibration{F} = @NamedTuple{wave_nm::Vector{Float64},delta_nm::Matrix{Float64},
    ils::Matrix{Float64},flags::Vector{F},snr::Matrix{Float64},max_signal::Float64,saturation::Float64}

const NativeBand{F} = @NamedTuple{wave_nm::Vector{Float64},delta_nm::Matrix{Float64},
    ils::Matrix{Float64},flags::Vector{F},radiance::Vector{Float64},noise::Vector{Float64},
    radiance_scale::Float64,spike::Union{Nothing,Vector{Float64}}}

struct NativeOCOOrbit{V,C}
    variables::V
    ids::Matrix{Int64}
    quality::Matrix{UInt64}
    documented_radiance_bits::UInt64
    met_location::Matrix{CartesianIndex{2}}
    calibration::C
    humidity_field::String
end

# Some derived products omit the L1B quality legend. Recognize only bits whose
# number, band and radiance error are explicitly identified in this input file.
function documented_radiance_bits(description)
    legend = lowercase(description isa AbstractString ? String(description) : join(description," "))
    mask = UInt64(0)
    for (band,bandname) in enumerate((r"\bo2\b",r"\b(wco2|weak co2)\b",r"\b(sco2|strong co2)\b"))
        for (bit,cause) in ((15+band,r"cal"),(28+band,r"exceed.*max"),(31+band,r"wrap"))
            descriptor = match(Regex("\\b$bit\\s*:?\\s*([^,;.]+)"),legend)
            isnothing(descriptor) && continue
            text = only(descriptor.captures)
            occursin(bandname,text) && occursin(cause,text) && (mask |= UInt64(1)<<bit)
        end
    end
    return mask
end

function has_native_variable(dataset, path)
    groups = split(path, '/')
    for name in groups[1:end-1]
        haskey(dataset.group, name) || return false
        dataset = dataset.group[name]
    end
    return haskey(dataset, last(groups))
end

function native_oco_mapping(l1, met, atmosphere=I.HydrostaticOCOAtmosphere())
    geometry = Dict(
        "id" => "SoundingGeometry/sounding_id",
        "quality" => "SoundingGeometry/sounding_qual_flag",
        "solar_zenith" => "SoundingGeometry/sounding_solar_zenith",
        "viewing_zenith" => "SoundingGeometry/sounding_zenith",
        "spacecraft_velocity" => "SoundingGeometry/sounding_relative_velocity",
        "solar_velocity" => "SoundingGeometry/sounding_solar_relative_velocity",
    )
    for name in atmosphere_geometry_fields(atmosphere)
        dataset = "SoundingGeometry/sounding_$name"
        has_native_variable(l1,dataset) ||
            throw(ArgumentError("oco.atmosphere = \"$(I.atmosphere_name(atmosphere))\" requires $dataset"))
        geometry[name] = dataset
    end
    ils = Dict(
        "wave" => "InstrumentHeader/dispersion_coef_samp",
        "delta" => "InstrumentHeader/ils_delta_lambda",
        "relative" => "InstrumentHeader/ils_relative_response",
        "flags" => "InstrumentHeader/bad_sample_list",
    )
    measurement = Dict{String,Any}()
    bands = Int[]
    for (band, name) in enumerate(OCO_BAND_NAMES)
        radiance = "SoundingMeasurements/radiance_$name"
        has_native_variable(l1, radiance) || continue
        push!(bands, band)
        measurement["radiance_$band"] = radiance
        measurement["continuum_$band"] = "SoundingMeasurements/rad_continuum_$name"
        spike = "SpikeEOF/spike_eof_weighted_residual_$name"
        has_native_variable(l1,spike) && (measurement["spike_$band"] = spike)
    end
    isempty(bands) && throw(ArgumentError("L1B has no supported OCO radiance bands"))
    measurement["bands"] = bands
    noise = Dict("snr" => "InstrumentHeader/snr_coef", "max_signal" => "Metadata/MaxMS")
    saturation = "InstrumentHeader/measureable_signal_max_observed"
    if has_native_variable(l1, saturation)
        noise["saturation"] = saturation
    end

    meteo = Dict(
        "pressure" => "Meteorology/vector_pressure_levels_met",
        "temperature" => "Meteorology/temperature_profile_met",
        "humidity" => I.OCO_MET_HUMIDITY_FIELD,
        "surface_pressure" => "FootprintMeteorology/footprint_surface_pressure_met",
    )
    if haskey(met.group, "Meteorology")
        meteo["id"] = "SoundingGeometry/sounding_id"
        if !has_native_variable(met, meteo["surface_pressure"])
            meteo["surface_pressure"] = "Meteorology/surface_pressure_met"
        end
    else
        meteo = Dict(key => replace(path, '/' => '_') for (key, path) in meteo)
        if haskey(met, "SoundingGeometry_sounding_id")
            meteo["id"] = "SoundingGeometry_sounding_id"
        else
            meteo["date"] = "SoundingGeometry_sounding_id_Date"
            meteo["time"] = "SoundingGeometry_sounding_id_Time"
        end
    end
    return Dict("Geometry" => geometry, "ILS" => ils, "Measurement" => measurement,
                "Noise" => noise, "Meteorology" => meteo)
end

# L1B and Met identifiers and quality flags share the footprint-by-frame grid.
sounding_grid(::Type{T},variable) where T = I.scene_matrix(T,variable[:, :])

function native_met_ids(meteo)
    haskey(meteo, "id") && return sounding_grid(Int64,meteo["id"])
    date = sounding_grid(Int64,meteo["date"])
    time = sounding_grid(Int64,meteo["time"])
    size(date) == size(time) || throw(ArgumentError("reduced Met sounding dates and times have different shapes"))
    # Reduced Met stores YYMMDDHH and MMSScc in separate integer arrays.
    return map(date, time) do d, t
        10100 <= d < 100_000_000 && 0 <= t < 1_000_000 ?
            2_000_000_000_000_000 + 1_000_000 * d + t : 0
    end
end

function native_met_locations(l1_ids, met_ids)
    met_index = Dict{Int64,CartesianIndex{2}}()
    for j in CartesianIndices(met_ids)
        id = met_ids[j]
        id > 0 || continue
        haskey(met_index, id) && throw(ArgumentError("duplicate Met sounding ID $id"))
        met_index[id] = j
    end
    seen = Set{Int64}()
    return map(l1_ids) do id
        id > 0 || return CartesianIndex(0, 0)
        id in seen && throw(ArgumentError("duplicate L1B sounding ID $id"))
        push!(seen, id)
        get(met_index, id, CartesianIndex(0,0))
    end
end

function check_native_met(meteo, id_shape)
    profile_shape = size(meteo.pressure)
    length(profile_shape) == 3 && profile_shape[1] >= 2 && profile_shape[2:3] == id_shape &&
        size(meteo.temperature) == size(meteo.humidity) == profile_shape ||
        throw(DimensionMismatch("OCO Met profiles must have shape (level, footprint, frame)"))
    surface_shape = size(meteo.surface_pressure)
    (surface_shape == id_shape || (length(surface_shape) == 3 && surface_shape[2:3] == id_shape)) ||
        throw(DimensionMismatch("OCO Met surface pressure must match the footprint/frame dimensions"))
end

# Resolve the file adapter's dynamically keyed variables once while the files
# are open. Sounding reads then index the concrete NetCDF variables directly.
function native_variables(source)
    fields(dictionary,names) = NamedTuple{names}(map(name -> get(dictionary,String(name),nothing),names))
    geometry = fields(source.geometry,(:solar_zenith,:viewing_zenith,:spacecraft_velocity,:solar_velocity,:latitude,:altitude))
    meteo = fields(source.meteo,(:pressure,:temperature,:humidity,:surface_pressure))
    ils = fields(source.ils,(:wave,:delta,:relative,:flags))
    noise = fields(source.noise,(:snr,:max_signal,:saturation))
    bands = source.measurement["bands"]::Vector{Int}
    measurements = ntuple(length(OCO_BAND_NAMES)) do band
        band in bands || return nothing
        (; radiance=source.measurement["radiance_$band"],continuum=source.measurement["continuum_$band"],
           spike=get(source.measurement,"spike_$band",nothing))
    end
    return (;geometry,meteo,ils,noise,bands,measurements)
end

"""Open an OCO L1B/Met pair and use its variables while both files are open."""
function with_oco(f, input)
    return IO.NCDataset(input.l1b, "r") do l1
        IO.NCDataset(input.met, "r") do met
            mapping = native_oco_mapping(l1,met,input.atmosphere)
            source = IO.load_L1(mapping,l1,met)
            ids = sounding_grid(Int64,source.geometry["id"])
            quality = sounding_grid(UInt64,source.geometry["quality"])
            size(ids) == size(quality) || throw(ArgumentError("L1B sounding IDs and quality flags have different shapes"))
            fields = atmosphere_geometry_fields(input.atmosphere)
            all(name -> size(source.geometry[name]) == size(ids), fields) ||
                throw(DimensionMismatch("L1B $(join(fields," and ")) must match sounding IDs"))
            met_ids = native_met_ids(source.meteo)
            variables = native_variables(source)
            check_native_met(variables.meteo, size(met_ids))
            matched = native_met_locations(ids, met_ids)
            cache = Dict{Tuple{Int,Int},NativeCalibration{eltype(variables.ils.flags)}}()
            legend = get(source.geometry["quality"].attrib,"Description","")
            f(NativeOCOOrbit(variables,ids,quality,documented_radiance_bits(legend),matched,cache,
                             mapping["Meteorology"]["humidity"]))
        end
    end
end

native_quality(orbit::NativeOCOOrbit, footprint, frame) = orbit.quality[footprint, frame]
native_bands(orbit::NativeOCOOrbit) = orbit.variables.bands

# File variables carry their element type even when the NetCDF access method
# itself has an abstract return. Normalize the shape before applying physics.
native_vector(variable,indices::Integer...) = variable[:,indices...]::Vector{eltype(variable)}
native_matrix(variable,indices::Integer...) = variable[:,:,indices...]::Matrix{eltype(variable)}
native_scalar(variable,indices::Integer...) = variable[indices...]::eltype(variable)
"""The spectrum of one sounding in Float64, a missing value as NaN."""
native_spectrum(variable,footprint,frame) = Float64.(coalesce.(native_vector(variable,footprint,frame),NaN))::Vector{Float64}


native_surface_pressure(surface, band, fp, frame) = native_surface_pressure(surface, band, fp, frame, Val(ndims(surface)))
native_surface_pressure(surface, band, fp, frame, ::Val{2}) = native_scalar(surface,fp,frame)
native_surface_pressure(surface, band, fp, frame, ::Val{3}) = native_scalar(surface,band,fp,frame)

"""
    atmosphere_geometry_fields(atmosphere)

The `SoundingGeometry/sounding_<name>` variables a native atmosphere reads
beyond the common geometry: none for the hydrostatic atmosphere, the
latitude and altitude for the archived v42_4 gravity.
"""
atmosphere_geometry_fields(::I.HydrostaticOCOAtmosphere) = ()
atmosphere_geometry_fields(::I.ArchivedOCOAtmosphere) = ("latitude","altitude")

native_surface_pressure(::I.HydrostaticOCOAtmosphere,surface,band,fp,frame) = native_surface_pressure(surface,band,fp,frame)
function native_surface_pressure(::I.ArchivedOCOAtmosphere,surface,band,fp,frame)
    if ndims(surface) == 2
        return coalesce(surface[fp,frame],NaN)
    end
    band_pressures = native_vector(surface,fp,frame)
    all(x -> x isa Real && isfinite(x) && x > 0,band_pressures) ||
        throw(I.InvalidSounding(:invalid_meteorology))
    return sum(Float64,band_pressures) / length(band_pressures)
end

function native_profile(orbit::NativeOCOOrbit, footprint, frame; band::Integer=1, atmosphere=I.HydrostaticOCOAtmosphere())
    id = orbit.ids[footprint, frame]
    id > 0 || throw(ArgumentError("no sounding at footprint $footprint and frame $frame"))
    met_fp, met_frame = Tuple(orbit.met_location[footprint, frame])
    met_fp > 0 || throw(ArgumentError("L1B sounding ID $id is absent from Met"))
    meteo = orbit.variables.meteo
    pressure_hpa = (Float64.(native_vector(meteo.pressure,met_fp,met_frame)) ./ 100)::Vector{Float64}
    temperature_k = Float64.(native_vector(meteo.temperature,met_fp,met_frame))::Vector{Float64}
    specific_humidity = Float64.(native_vector(meteo.humidity,met_fp,met_frame))::Vector{Float64}
    surface_pressure_hpa = Float64(native_surface_pressure(atmosphere,meteo.surface_pressure,band,met_fp,met_frame)) / 100
    length(pressure_hpa) == length(temperature_k) == length(specific_humidity) >= 2 ||
        throw(ArgumentError("invalid Met profile lengths for sounding $id"))
    valid = all(p -> isfinite(p) && p > 0, pressure_hpa) &&
        all(t -> isfinite(t) && t > first(I.MET_TEMPERATURE_LIMITS_K), temperature_k) &&
        all(q -> isfinite(q) && I.MIN_MET_SPECIFIC_HUMIDITY < q < 1, specific_humidity) &&
        isfinite(surface_pressure_hpa) && surface_pressure_hpa > 0
    valid || throw(I.InvalidSounding(:invalid_meteorology))
    order = sortperm(pressure_hpa)
    pressure_hpa = pressure_hpa[order]
    all(>(0), diff(pressure_hpa)) ||
        throw(I.InvalidSounding(:invalid_meteorology))
    temperature_k = temperature_k[order]
    specific_humidity = max.(specific_humidity[order], 0)
    return native_pressure_layers(atmosphere,(; pressure_hpa, temperature_k, specific_humidity,
                                            surface_pressure_hpa, humidity_field=orbit.humidity_field))
end

native_pressure_layers(::I.ArchivedOCOAtmosphere, profile) = profile

function native_pressure_layers(::I.HydrostaticOCOAtmosphere, profile)
    (; pressure_hpa,temperature_k,specific_humidity,surface_pressure_hpa) = profile
    # Met provides pressure at the T and q sampling levels. Infer interfaces
    # halfway between levels, then intersect those layers with the atmosphere.
    top = max(0, pressure_hpa[1] - (pressure_hpa[2] - pressure_hpa[1]) / 2)
    surface_pressure_hpa > top || throw(I.InvalidSounding(:invalid_meteorology))
    interfaces = (pressure_hpa[1:end-1] .+ pressure_hpa[2:end]) ./ 2
    active = searchsortedfirst(interfaces, surface_pressure_hpa)
    pressure_edges_hpa = [top; interfaces[1:active-1]; surface_pressure_hpa]
    resize!(pressure_hpa, active)
    resize!(temperature_k, active)
    resize!(specific_humidity, active)
    oco_full_level_pressure_hpa = pressure_hpa
    if last(pressure_hpa) > surface_pressure_hpa
        pressure_hpa = copy(pressure_hpa)
        pressure_hpa[end] = (pressure_edges_hpa[end-1] + surface_pressure_hpa) / 2
    end

    return (; profile..., pressure_hpa, pressure_edges_hpa, oco_full_level_pressure_hpa)
end

function native_coordinates(orbit,footprint,frame)
    geometry = orbit.variables.geometry
    solar_zenith = Float64(geometry.solar_zenith[footprint,frame])
    viewing_zenith = Float64(geometry.viewing_zenith[footprint,frame])
    spacecraft_velocity = Float64(geometry.spacecraft_velocity[footprint,frame])
    solar_velocity = Float64(geometry.solar_velocity[footprint,frame])
    coordinates = (; footprint,frame,solar_zenith,viewing_zenith,spacecraft_velocity,solar_velocity)
    isnothing(geometry.latitude) && return coordinates
    latitude = Float64(coalesce(geometry.latitude[footprint,frame],NaN))
    altitude = Float64(coalesce(geometry.altitude[footprint,frame],NaN))
    return (; coordinates...,latitude,altitude)
end

function native_calibration(orbit::NativeOCOOrbit, band::Integer, footprint)
    band in native_bands(orbit) || throw(ArgumentError("L1B has no radiance for band $band"))
    return get!(orbit.calibration, (band, footprint)) do
        variables = orbit.variables
        coefficients = Float64.(native_vector(variables.ils.wave,footprint,band))
        delta_nm = I.NANOMETERS_PER_MICROMETER .* Float64.(native_matrix(variables.ils.delta,footprint,band))
        ils = Float64.(native_matrix(variables.ils.relative,footprint,band))
        flags = native_vector(variables.ils.flags,footprint,band)
        wave_nm = [I.NANOMETERS_PER_MICROMETER * evalpoly(pixel, coefficients) for pixel in eachindex(flags)]
        snr = Float64.(native_matrix(variables.noise.snr,footprint,band))
        max_signal = Float64(native_scalar(variables.noise.max_signal,band))
        isfinite(max_signal) && max_signal > 0 ||
            throw(ArgumentError("invalid Metadata/MaxMS for OCO band $band"))
        saturation = isnothing(variables.noise.saturation) ? Inf : Float64(native_scalar(variables.noise.saturation,band))
        saturation > 0 || throw(ArgumentError("invalid detector saturation radiance for OCO band $band"))
        (; wave_nm, delta_nm, ils, flags, snr, max_signal, saturation)
    end
end

function native_band(orbit::NativeOCOOrbit, band::Integer, footprint, frame)
    calibration = native_calibration(orbit, band, footprint)
    (; wave_nm, delta_nm, ils, flags, snr, max_signal, saturation) = calibration
    measurement = orbit.variables.measurements[band]
    radiance = native_spectrum(measurement.radiance,footprint,frame)
    radiance_scale = Float64(coalesce(native_scalar(measurement.continuum,footprint,frame),NaN))
    isfinite(radiance_scale) && radiance_scale > 0 ||
        throw(I.InvalidSounding(:invalid_continuum))
    # OCO L1B ATBD §3.7.1, Eq. 3-8 uses Metadata/MaxMS to normalize
    # the radiance. InstrumentHeader separately gives detector saturation.
    percent = max_signal / I.OCO_NOISE_PERCENT_SCALE
    noise = map(eachindex(radiance)) do pixel
        r, photon, background = radiance[pixel], snr[1, pixel], snr[2, pixel]
        if isfinite(r) && r < saturation && 0 <= photon < Inf && 0 <= background < Inf
            return percent * sqrt(abs(r / percent) * photon^2 + background^2)
        end
        return Inf
    end
    spike = isnothing(measurement.spike) ? nothing : native_spectrum(measurement.spike,footprint,frame)
    return (; wave_nm, delta_nm, ils, flags, radiance, noise, radiance_scale, spike)
end
