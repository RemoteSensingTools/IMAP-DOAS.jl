# L1B fields of the columnar product: time, geolocation, viewing geometry,
# surface type and operation mode of each sounding, as CF coordinates.
#
# The run's input type says which L1B fields exist (`l1b_fields`): scene files
# carry none, native OCO runs those of the L1B file. The product declares the
# columns from that type before any sounding; the values are read once per
# orbit (`read_l1b`) and each delivered sounding keeps its location on the
# L1B grid (`L1BLocation`), from which the writer tasks read the values.

"""Which L1B fields a run's input gives the product."""
abstract type L1BFields end
"""Scene files: no L1B fields."""
struct NoL1BFields <: L1BFields end
"""Native OCO input: the fields of the L1B file on its footprint × frame grid."""
struct OCOL1BFields <: L1BFields end
l1b_fields(input) = NoL1BFields()
l1b_fields(::OCOInput) = OCOL1BFields()

"""
The L1B fields of an OCO orbit on the footprint × frame grid (Julia
`(footprint, frame)`, the L1B's C order `[frame, footprint]`); the footprint
vertices of band 1 (O₂) as `(vertex, footprint, frame)`. A field whose dataset
the file lacks is `nothing` and leaves fill.
"""
struct OCOL1BGrid
    time::Union{Nothing,Matrix{Float64}}
    time_tai93::Union{Nothing,Matrix{Float64}}
    latitude::Union{Nothing,Matrix{Float32}}
    longitude::Union{Nothing,Matrix{Float32}}
    vertex_latitude::Union{Nothing,Array{Float32,3}}
    vertex_longitude::Union{Nothing,Array{Float32,3}}
    surface_altitude::Union{Nothing,Matrix{Float32}}
    solar_zenith_angle::Union{Nothing,Matrix{Float32}}
    solar_azimuth_angle::Union{Nothing,Matrix{Float32}}
    sensor_zenith_angle::Union{Nothing,Matrix{Float32}}
    sensor_azimuth_angle::Union{Nothing,Matrix{Float32}}
    land_fraction::Union{Nothing,Matrix{Float32}}
    land_water_indicator::Union{Nothing,Matrix{Int8}}
    operation_mode::Union{Nothing,Matrix{String}}
    operation_mode_substituted::Union{Nothing,Matrix{Bool}}  # true where the granule mode replaced an undecodable entry
    orbit::Union{Nothing,Int64}
    size::Tuple{Int,Int}                # (footprints, frames) of the L1B sounding grid
    absent::Vector{String}              # L1B datasets the file lacks
end

"""The L1B fields of the run's input, read once per orbit (`nothing` for inputs without them)."""
read_l1b(r) = read_l1b(l1b_fields(r.scene), r.scene)
read_l1b(::NoL1BFields, input) = nothing
read_l1b(::OCOL1BFields, input::OCOInput) = read_oco_l1b(input.l1b)
"""
The L1B fields of the OCO L1B file `path` (`OCOL1BGrid`) on the grid of its
sounding IDs. A dataset the file lacks is listed and left as fill; one of
another shape is an error.
"""
function read_oco_l1b(path::AbstractString)
    h5open(path) do f
        haskey(f, OCO_SOUNDING_ID_DATASET) || throw(ArgumentError("$path has no $OCO_SOUNDING_ID_DATASET"))
        n = size(f[OCO_SOUNDING_ID_DATASET]::Dataset)
        absent = String[]
        function stored(name, expected...)
            haskey(f, name) || (push!(absent, name); return nothing)
            x = read(f[name]::Dataset)
            size(x) in expected || throw(ArgumentError("$path: $name has shape $(size(x)), not $(join(expected, " or ")) like the sounding IDs"))
            return x
        end
        grid(name, T) = l1b_values(T, stored(name, n))
        vertices(name) = band_vertices(stored(name, (OCO_FOOTPRINT_VERTICES, OCO_BANDS, n...)))
        g(name) = "SoundingGeometry/sounding_$name"
        time_strings = grid(g("time_string"), String)
        vertex_latitude, vertex_longitude = counterclockwise!(vertices("FootprintGeometry/footprint_vertex_latitude"),
                                                              vertices("FootprintGeometry/footprint_vertex_longitude"))
        operation_mode, substituted = read_operation_mode(f, n, path, absent)
        tai93 = grid(g("time_tai93"), Float64)
        return OCOL1BGrid(sounding_unix_seconds(time_strings, tai93), tai93,
            grid(g("latitude"), Float32), grid(g("longitude"), Float32), vertex_latitude, vertex_longitude,
            grid(g("altitude"), Float32), grid(g("solar_zenith"), Float32), grid(g("solar_azimuth"), Float32),
            grid(g("zenith"), Float32), grid(g("azimuth"), Float32), grid(g("land_fraction"), Float32),
            grid(g("land_water_indicator"), Int8), operation_mode, substituted,
            orbit_number(stored(OCO_ORBIT_DATASET, (), (1,))), n, absent)
    end
end

"""
    read_operation_mode(file, sounding_shape, path, absent) -> (modes, substituted)

Read one acquisition-mode code per sounding. Some NetCDF conversions store
each code as a leading character axis. If an entry in that representation
cannot be decoded, use the verified granule mode from `Metadata/OperationMode`
and mark it: `substituted` is true for each sounding whose mode is the
granule's rather than its own. The product writes the marks per sounding
(`operation_mode_substituted`) and their number
(`l1b_operation_mode_substituted_soundings`), so the replacement is never
silent. The granule mode is only a guess for such a sounding: it is wrong
wherever the sounding's own mode differs from the granule's. The mode affects
only the `operation_mode` label and which sampled spectra are kept
(`special_mode`, mask 8 of `selection_reason`); the retrieval,
the geometry and the air mass do not use it. `modes` and `substituted` are
`nothing` without the dataset.
"""
function read_operation_mode(file, sounding_shape, path, absent)
    dataset = "SoundingGeometry/sounding_operation_mode"
    if !haskey(file,dataset)
        push!(absent,dataset)
        return nothing, nothing
    end
    raw = read(file[dataset]::Dataset)
    size(raw) == sounding_shape && return l1b_values(String,raw), fill(false, sounding_shape)
    raw isa AbstractArray{<:AbstractString,3} && size(raw)[2:3] == sounding_shape ||
        throw(ArgumentError("$path: $dataset has shape $(size(raw)); expected $sounding_shape or a leading character axis"))
    unpad(code) = rstrip(code, (' ', '\0'))
    modes = map(CartesianIndices(sounding_shape)) do index
        String(unpad(join(view(raw,:,Tuple(index)...))))
    end
    undecodable = map(!in(OCO_OPERATION_MODES),modes)
    any(undecodable) || return modes, undecodable
    header_path = "Metadata/OperationMode"
    haskey(file,header_path) ||
        throw(ArgumentError("$path: undecodable $dataset entries and no $header_path"))
    header = read(file[header_path]::Dataset)
    granule_mode = unpad(header isa AbstractString ? header : join(header))
    granule_mode in OCO_OPERATION_MODES ||
        throw(ArgumentError("$path: invalid $header_path code $(repr(granule_mode))"))
    return map((mode, replaced) -> replaced ? String(granule_mode) : mode, modes, undecodable), undecodable
end

orbit_number(::Nothing) = nothing
orbit_number(x::Integer) = Int64(x)
orbit_number(x::AbstractVector{<:Integer}) = Int64(only(x))
# L1B values in the product's element type; L1B fills and values the type cannot hold become the product's fill.
l1b_values(::Type, ::Nothing) = nothing
l1b_values(::Type{T}, x::AbstractArray{<:Real}) where {T<:AbstractFloat} = map(v -> v == OCO_L1B_FILL ? T(NaN) : T(v), x)
l1b_values(::Type{T}, x::AbstractArray{<:Integer}) where {T<:Integer} =
    map(v -> v in OCO_L1B_INTEGER_FILLS || !(typemin(T) <= v <= typemax(T)) ? RetrievalIO.default_fill(T) : T(v), x)
l1b_values(::Type{String}, x::AbstractArray{<:AbstractString}) = map(s -> String(rstrip(s, '\0')), x)
# Band 1 (O₂) of (vertex, band, footprint, frame).
band_vertices(::Nothing) = nothing
band_vertices(x::AbstractArray{<:Real,4}) = l1b_values(Float32, x[:, OCO_FOOTPRINT_VERTEX_BAND, :, :])
"""
Footprint vertices in counterclockwise order seen from above, as CF cell bounds
require: the L1B order, reversed where it is clockwise. The L1B orders the
vertices by instrument corner (slit end × along-track smear), so their
handedness on the ground flips when the nadir-mode yaw passes −90° and the
slit turns parallel to the ground track (a quarter of the footprints of orbit
58704a, all at yaw below −90°). The orientation is the sign of the polygon
area in (longitude, latitude), longitudes taken relative to the first vertex
across the antimeridian. Near yaw −90° a few footprints are slivers or
self-intersecting; they keep the L1B vertices in this order.
"""
counterclockwise!(lat, lon) = (lat, lon)
function counterclockwise!(lat::Array{Float32,3}, lon::Array{Float32,3})
    for j in CartesianIndices(size(lat)[2:3])
        signed_area(view(lat, :, j), view(lon, :, j)) < 0 || continue
        reverse!(view(lat, 2:OCO_FOOTPRINT_VERTICES, j))
        reverse!(view(lon, 2:OCO_FOOTPRINT_VERTICES, j))
    end
    return lat, lon
end
function signed_area(lat, lon)
    x(k) = mod(lon[k] - lon[1] + HALF_TURN_DEGREES, 2HALF_TURN_DEGREES) - HALF_TURN_DEGREES
    n = length(lat)
    return sum(x(k) * lat[mod1(k + 1, n)] - x(mod1(k + 1, n)) * lat[k] for k in 1:n) / 2
end
"""
UTC seconds since 1970-01-01 (POSIX, no leap seconds) of an L1B time string
(`yyyy-mm-ddTHH:MM:SS.sssZ`); NaN if it is not one. A time within a leap
second (second 60) has no POSIX time and is stored as the following second,
so `time` repeats that second's values; `time_tai93` stays strictly increasing.
"""
function unix_seconds(s::AbstractString)
    t = tryparse(Dates.DateTime, s, OCO_TIME_FORMAT)
    isnothing(t) || return Dates.datetime2unix(t)
    leap = tryparse(Dates.DateTime, replace(s, OCO_LEAP_SECOND_FIELD => OCO_LAST_ORDINARY_SECOND_FIELD), OCO_TIME_FORMAT)
    return isnothing(leap) ? NaN : Dates.datetime2unix(leap) + 1
end

"""A sounding's place on the L1B grid of its orbit."""
struct L1BLocation{G}
    grid::G
    footprint::Int
    frame::Int
end
"""The sounding's L1B location; `nothing` without L1B fields or outside the grid (frame 0)."""
l1b_location(::Nothing, scene) = nothing
function l1b_location(g::OCOL1BGrid, scene)
    return 1 <= scene.footprint <= g.size[1] && 1 <= scene.frame <= g.size[2] ?
        L1BLocation(g, Int(scene.footprint), Int(scene.frame)) : nothing
end

"""The value of L1B field `F` at the sounding's location (`nothing`: fill)."""
l1b_value(::Nothing, field) = nothing
l1b_value(l::L1BLocation, ::Val{F}) where {F} = grid_value(getfield(l.grid, F), l.footprint, l.frame)
grid_value(::Nothing, footprint, frame) = nothing
grid_value(m::AbstractMatrix, footprint, frame) = @inbounds m[footprint, frame]
grid_value(m::AbstractArray{<:Any,3}, footprint, frame) = ntuple(k -> @inbounds(m[k, footprint, frame]), Val(OCO_FOOTPRINT_VERTICES))

"""Target, calibration and transition modes: their spectra are always kept (`SampledSpectra`)."""
special_mode(::Union{Nothing,L1BLocation}) = false
special_mode(l::L1BLocation{OCOL1BGrid}) = special_operation_mode(l1b_value(l, Val(:operation_mode)))
special_operation_mode(::Nothing) = false
special_operation_mode(mode::AbstractString) = !(mode in ORDINARY_OPERATION_MODES)

#### Columns

"""Per-sounding footprint vertices: CF cell bounds of latitude and longitude."""
struct OnVertices <: Placement end
placement_dims(::OnVertices, g) = [VERTEX_DIMENSION]
"""Dimensions a sounding-level placement adds to the table."""
sounding_dimensions(::Placement) = Pair{String,Int}[]
sounding_dimensions(::OnVertices) = [VERTEX_DIMENSION => OCO_FOOTPRINT_VERTICES]
place!(row, ::OnVertices, enc, x::RowValues, v, g) = length(x) == length(row) && store_all!(row, eachindex(row), enc, x)

l1b_columns(::NoL1BFields) = AbstractColumn[]
function l1b_columns(::OCOL1BFields)
    value(F) = (K = Val(F); v -> l1b_value(v.scene.l1b, K))
    sg(name) = "L1B SoundingGeometry/sounding_$name"
    angle(name, standard_name, source, long_name; extra...) =
        column(name, Float32, Scalar(), value(Symbol(name)); units="degree", standard_name, long_name, source=sg(source), extra...)
    return AbstractColumn[
        column("time", Float64, Scalar(), value(:time); units=COLUMNAR_TIME_UNITS, calendar="standard", standard_name="time",
               long_name="sounding time (UTC)",
               source=sg("time_string") * "; from sounding_time_tai93 and the IERS leap seconds where the L1B has no time strings",
               comment="the L1B rounds its time strings to 1 ms, so the two sources differ by up to 0.5 ms; " *
                       "l1b_missing_datasets names the strings where they are missing"),
        column("time_tai93", Float64, Scalar(), value(:time_tai93); units="s",
               long_name="sounding time in TAI seconds since 1993-01-01T00:00:00 UTC, leap seconds counted", source=sg("time_tai93")),
        column("latitude", Float32, Scalar(), value(:latitude); units="degrees_north", standard_name="latitude",
               long_name="geodetic latitude of the sounding (Earth topography)", bounds="latitude_bounds", source=sg("latitude")),
        column("longitude", Float32, Scalar(), value(:longitude); units="degrees_east", standard_name="longitude",
               long_name="longitude of the sounding (Earth topography)", bounds="longitude_bounds", source=sg("longitude")),
        column("latitude_bounds", Float32, OnVertices(), value(:vertex_latitude); units="degrees_north",
               long_name="latitude of the footprint vertices (band 1, O2)",
               source="L1B FootprintGeometry/footprint_vertex_latitude", comment=FOOTPRINT_VERTEX_COMMENT),
        column("longitude_bounds", Float32, OnVertices(), value(:vertex_longitude); units="degrees_east",
               long_name="longitude of the footprint vertices (band 1, O2)",
               source="L1B FootprintGeometry/footprint_vertex_longitude", comment=FOOTPRINT_VERTEX_COMMENT),
        column("surface_altitude", Float32, Scalar(), value(:surface_altitude); units="m", standard_name="surface_altitude",
               long_name="mean surface altitude within the sounding (Earth topography)", source=sg("altitude"),
               cell_methods="area: mean", comment="above the geoid (0 m over water in the L1B)"),
        angle("solar_zenith_angle", "solar_zenith_angle", "solar_zenith", "solar zenith angle at the sounding"),
        angle("solar_azimuth_angle", "solar_azimuth_angle", "solar_azimuth",
              "solar azimuth angle at the sounding"; comment=AZIMUTH_COMMENT),
        angle("sensor_zenith_angle", "sensor_zenith_angle", "zenith", "zenith angle of the line of sight to the spacecraft"),
        angle("sensor_azimuth_angle", "sensor_azimuth_angle", "azimuth",
              "azimuth angle of the line of sight to the spacecraft";
              comment=AZIMUTH_COMMENT * "; undefined where sensor_zenith_angle is near 0 (nadir)"),
        column("land_fraction", Float32, Scalar(), value(:land_fraction); units="percent", standard_name="land_area_fraction",
               cell_methods="area: mean", source=sg("land_fraction"), long_name="percentage of land surface within the sounding"),
        column("land_water_indicator", Int8, Scalar(), value(:land_water_indicator); units="1", source=sg("land_water_indicator"),
               long_name="surface type at the sounding", flag_values=Int8.(0:length(LAND_WATER_MEANINGS)-1),
               flag_meanings=join(LAND_WATER_MEANINGS, " ")),
        column("operation_mode", UInt8, Scalar(), value(:operation_mode); units="1", encoding=Enumeration(OCO_OPERATION_MODES),
               long_name="science acquisition mode (L1B two-letter abbreviation)", source=sg("operation_mode"),
               comment=OPERATION_MODE_COMMENT),
        flag_column("operation_mode_substituted", value(:operation_mode_substituted);
                    long_name="1 where operation_mode is the granule mode because the sounding's own L1B entry was undecodable")]
end

operation_mode_attributes(::Nothing) = Dict{String,Any}()
operation_mode_attributes(substituted::AbstractArray{Bool}) =
    Dict{String,Any}("l1b_operation_mode_substituted_soundings" => count(substituted))

"""Attributes of the L1B quality flag: CF bit masks and meanings where the input is OCO L1B."""
quality_flag_attributes(::NoL1BFields) = (;)
quality_flag_attributes(::OCOL1BFields) = (; flag_masks=UInt64[UInt64(1) << bit for (bit, _) in OCO_L1B_QUALITY_BITS],
    flag_meanings=join(last.(OCO_L1B_QUALITY_BITS), " "),
    comment="bits of the OCO L1B legend (SoundingGeometry/sounding_qual_flag); bits 18, 25 and 37, which the legend " *
            "names ambiguously, follow its O2, weak-CO2, strong-CO2 order; 0 is a valid sounding")

"""
CF `coordinates` of every per-sounding variable of the main table where the
input gives the L1B time and position; the coordinates themselves, their
bounds and the row flag are left out.
"""
add_coordinates!(::NoL1BFields, schema) = schema
function add_coordinates!(::OCOL1BFields, schema)
    for v in schema.variables
        v.name in L1B_COORDINATE_VARIABLES && continue
        v.name == RetrievalIO.ROW_WRITTEN_VARIABLE && continue
        v.attributes["coordinates"] = join(L1B_AUXILIARY_COORDINATES, " ")
    end
    return schema
end

"""Global attributes of the L1B fields: the orbit, the datasets the L1B lacked, and the number of
soundings of the input granule whose `operation_mode` is the granule mode because their own entry
could not be decoded (`l1b_operation_mode_substituted_soundings`, written whenever the file has
per-sounding modes; the column `operation_mode_substituted` marks them)."""
l1b_attributes(::Nothing) = Dict{String,Any}()
function l1b_attributes(g::OCOL1BGrid)
    a = Dict{String,Any}()
    isempty(g.absent) || (a["l1b_missing_datasets"] = g.absent)
    isnothing(g.orbit) || (a["orbit"] = g.orbit)
    merge!(a, operation_mode_attributes(g.operation_mode_substituted))
    return a
end
