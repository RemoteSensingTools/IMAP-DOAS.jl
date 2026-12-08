#!/usr/bin/env julia
"""Match local FIRMS active-fire centers to native OCO O₂-band footprints."""
module OCOFireFootprints

using Dates
using HDF5
using TOML

function sounding_utc(id)
    s = string(id)  # YYYYMMDDhhmmss, tenths of a second, footprint
    length(s) == 16 && all(isdigit, s) || return nothing
    t = tryparse(DateTime, s[1:14], dateformat"yyyymmddHHMMSS")
    return isnothing(t) ? nothing : t + Millisecond(100 * parse(Int, s[15:15]))
end

function confidence_pass(value, threshold)
    score = tryparse(Float64, value)
    if !isnothing(score)
        threshold isa Real || error("MODIS confidence requires a percentage threshold")
        return 0 <= score <= 100 && score >= threshold
    end
    categories = ("l", "n", "h")
    rank = findfirst(==(lowercase(value)), categories)
    isnothing(rank) && error("Unrecognized FIRMS confidence '$value'")
    threshold in categories || error("VIIRS confidence requires --confidence=l, n or h")
    return rank >= findfirst(==(threshold), categories)
end

function hotspots(path, first_time, last_time, confidence, satellite)
    hits = Tuple{DateTime,Float64,Float64}[]
    open(path) do io
        # FIRMS standard CSV uses plain comma-separated fields with no embedded commas.
        fields = split(strip(readline(io)), ',')
        columns = Dict(strip(name, ['"', '\ufeff', ' ']) => i for (i,name) in pairs(fields))
        all(haskey(columns,k) for k in ("acq_date","acq_time","latitude","longitude","confidence")) ||
            error("Expected FIRMS acquisition date/time, latitude, longitude and confidence fields")
        !isnothing(satellite) && !haskey(columns,"satellite") && error("Missing satellite column")
        for line in eachline(io)
            isempty(strip(line)) && continue
            row = split(line, ',')
            length(row) == length(fields) || error("Invalid FIRMS row or embedded field delimiter")
            field(k) = strip(row[columns[k]], ['"', ' ', '\r'])
            !isnothing(satellite) && field("satellite") != satellite && continue
            # In the science archive type 0 means presumed vegetation fire.
            haskey(columns,"type") && field("type") != "0" && continue
            day = Date(field("acq_date"))
            Date(first_time) <= day <= Date(last_time) || continue
            hhmm = lpad(field("acq_time"), 4, '0')
            tod = Time(hhmm, dateformat"HHMM")
            instant = DateTime(day, tod)
            first_time <= instant <= last_time || continue
            confidence_pass(field("confidence"), confidence) || continue
            lat, lon = parse(Float64,field("latitude")), parse(Float64,field("longitude"))
            -90 <= lat <= 90 && -180 <= lon <= 180 || error("Invalid hotspot coordinates")
            push!(hits, (instant,lat,lon))
        end
    end
    return sort!(hits; by=first)
end

wrap_longitude(x) = mod(x + 180, 360) - 180

# OCO's four corners are cyclically ordered. Work in a continuous local longitude chart.
function footprint_polygon(longitudes, latitudes)
    all(x -> -180 <= x <= 180, longitudes) && all(y -> -90 <= y <= 90, latitudes) || return nothing
    origin = Float64(first(longitudes))
    x = Tuple(wrap_longitude(Float64(lon) - origin) for lon in longitudes)
    y = Tuple(Float64.(latitudes))
    area2 = sum(x[i] * (y[mod1(i+1,4)] - y[mod1(i-1,4)]) for i in 1:4)
    abs(area2) > 1e-14 && maximum(x)-minimum(x)<180 || return nothing
    return (;origin,x,y)
end

function covers(polygon, lon, lat)
    q = wrap_longitude(lon - polygon.origin)
    x,y = polygon.x, polygon.y
    minimum(x) <= q <= maximum(x) && minimum(y) <= lat <= maximum(y) || return false
    inside = false
    for i in 1:4
        j = mod1(i+1,4)
        cross = (x[j]-x[i])*(lat-y[i]) - (y[j]-y[i])*(q-x[i])
        if abs(cross) <= 1e-12 && min(x[i],x[j]) <= q <= max(x[i],x[j]) &&
                                min(y[i],y[j]) <= lat <= max(y[i],y[j])
            return true  # include a center on the boundary
        end
        if (y[i] > lat) != (y[j] > lat) && signbit(cross) == signbit(y[j]-y[i])
            inside = !inside
        end
    end
    return inside
end

"""Return positive center-in-polygon matches with frame, footprint, sounding ID and count."""
function match_fire(l1b, csv; minutes=10.0, confidence=80, satellite=nothing,
                    frames=nothing, footprints=nothing, clean_o2=false)
    isfinite(minutes) && minutes >= 0 || error("minutes must be finite and nonnegative")
    if confidence isa Real
        0 <= confidence <= 100 || error("confidence must be 0–100 percent")
    else
        confidence in ("l","n","h") || error("confidence must be a percentage or l, n, h")
    end
    lag = Millisecond(round(Int, minutes * 60_000))
    return h5open(l1b) do f
        ids = read(f["SoundingGeometry/sounding_id"])
        fps = isnothing(footprints) ? axes(ids,1) : footprints
        frs = isnothing(frames) ? axes(ids,2) : frames
        stamps = sounding_utc.(ids[fps,frs])
        times = filter(!isnothing, vec(stamps))
        isempty(times) && error("No valid OCO sounding IDs in selection")
        hits = hotspots(csv, minimum(times)-lag, maximum(times)+lag, confidence, satellite)
        hit_times = first.(hits)
        geo = f["FootprintGeometry"]
        # Native HDF5 dimensions in Julia are corner, band, footprint, frame.
        lon = geo["footprint_vertex_longitude"][:,1,:,:]
        lat = geo["footprint_vertex_latitude"][:,1,:,:]
        flags = read(geo["footprint_o2_qual_flag"])
        matches = NamedTuple{(:frame,:footprint,:sounding_id,:count),Tuple{Int,Int,Int64,Int}}[]
        for (j,frame) in pairs(frs), (i,fp) in pairs(fps)
            t = stamps[i,j]
            isnothing(t) && continue
            # Bits 8–11 indicate failed geolocation, time, ephemeris or attitude.
            flag = flags[fp,frame]
            (flag & 0x0f00 != 0 || clean_o2 && !iszero(flag)) && continue
            polygon = footprint_polygon(view(lon,:,fp,frame), view(lat,:,fp,frame))
            isnothing(polygon) && continue
            span = searchsortedfirst(hit_times,t-lag):searchsortedlast(hit_times,t+lag)
            count_inside = count(k -> covers(polygon, hits[k][3], hits[k][2]), span)
            count_inside > 0 && push!(matches, (;frame,footprint=fp,sounding_id=ids[fp,frame],count=count_inside))
        end
        return matches
    end
end

function selection(s)
    index = Int[]
    for item in split(s, ',')
        ends = parse.(Int, split(item, ':'))
        length(ends) in (1,2) && 1 <= first(ends) <= last(ends) || error("Invalid selection $item")
        append!(index, first(ends):last(ends))
    end
    return sort!(unique!(index))
end

function main(args)
    length(args) >= 3 || error("Usage: match_fire_footprints.jl L1B.h5 FIRMS.csv fire.toml [--minutes=10 --confidence=80 --satellite=Aqua --frames=1:10 --footprints=4 --clean-o2]")
    options = Dict{Symbol,Any}()
    for arg in args[4:end]
        if arg == "--clean-o2"
            options[:clean_o2] = true
            continue
        end
        key, value = split(arg,'=';limit=2)
        if key in ("--frames","--footprints")
            options[Symbol(key[3:end])] = selection(value)
        elseif key == "--confidence"
            number = tryparse(Float64,value)
            options[:confidence] = isnothing(number) ? lowercase(value) : number
        elseif key == "--minutes"
            options[:minutes] = parse(Float64,value)
        elseif key == "--satellite"
            options[:satellite] = value
        else
            error("Unknown option $key")
        end
    end
    matches = match_fire(args[1], args[2]; options...)
    ispath(args[3]) && error("Use a new output path")
    open(args[3],"w") do io
        TOML.print(io, Dict("fire"=>Dict("sounding_ids"=>Int64[m.sounding_id for m in matches])))
    end
    println("frame,footprint,sounding_id,hotspot_count")
    foreach(m -> println(join(values(m), ',')), matches)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    OCOFireFootprints.main(ARGS)
end
