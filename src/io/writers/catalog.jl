# A catalog of finished columnar products: one row per product (one orbit
# for orbit runs) with its orbit, time range, latitude and longitude extremes,
# row counts, QA, schema and software identity and the SHA-256 of its files.
# The catalog is itself a RetrievalIO table, written in any product format.

"""
    catalog_entry(format, path) -> NamedTuple

The catalog row of the finished columnar product at `path`: its file names
and SHA-256 (a Zarr store: of its sorted files, see `CATALOG_TREE_HASH`), the
L1B orbit, the time range and the latitude and longitude extremes of its
written rows (footprint vertices and sounding coordinates; longitudes as the
ends of their largest gap, west > east across the antimeridian), row counts
(rows, written, with a fit, with an accepted fit), QA, schema version and hash, and the
software and input provenance (`CATALOG_PROVENANCE_ATTRIBUTES`). Values the product lacks are fill (NaN, the Int64 fill
or "").
"""
function catalog_entry(format::RetrievalIO.ProductFormat, path::AbstractString)
    p = ColumnarProduct(format, path)
    a = p.attributes
    written = written_rows(p)
    spectra = string(get(a, "spectra_file", ""))
    text(key) = string(get(a, key, ""))
    count_of(key) = Int64(get(a, key, CATALOG_INT_FILL))
    time = written_values(p, written, "time")
    latitude = written_values(p, written, "latitude_bounds", "latitude")
    west, east = longitude_extent(written_values(p, written, "longitude_bounds", "longitude"))
    return (; product_file=basename(path), product_sha256=content_sha256(format, path), spectra_file=spectra,
        spectra_sha256=isempty(spectra) ? "" : content_sha256(format, joinpath(dirname(path), spectra)),
        orbit=count_of("orbit"), time_start=extreme(minimum, time), time_end=extreme(maximum, time),
        latitude_min=extreme(minimum, latitude), latitude_max=extreme(maximum, latitude), longitude_min=west, longitude_max=east,
        rows=Int64(length(written)), rows_written=Int64(count(written)), fit_counts(p, written)...,
        product_qa=text("product_qa"), schema_violation_count=count_of("schema_violation_count"),
        schema_version=text("schema_version"), schema_sha256=text("schema_sha256"), date_created=text("date_created"),
        (Symbol(k) => text(k) for k in CATALOG_PROVENANCE_ATTRIBUTES)...)
end

"""Which rows of a product were written."""
written_rows(p::ColumnarProduct) = stored(p, RetrievalIO.ROW_WRITTEN_VARIABLE) .== RetrievalIO.ROW_WRITTEN
"""Finite values over the written rows of every stored variable of `names` (footprint bounds and the coordinate)."""
function written_values(p::ColumnarProduct, written, names...)
    values = Float64[]
    for name in names
        name in p.names || continue
        x = stored(p, name)
        for (slice, w) in zip(eachslice(x; dims=ndims(x)), written), v in slice
            w && isfinite(v) && push!(values, v)
        end
    end
    return values
end
extreme(f, values) = isempty(values) ? NaN : f(values)
"""
Westernmost and easternmost longitude of `values`: the ends of the largest
gap between them on the circle, so a product across the antimeridian has
west > east (the ACDD convention); NaN without values.
"""
function longitude_extent(values)
    isempty(values) && return NaN, NaN
    v = sort!(unique(mod.(values .+ HALF_TURN_DEGREES, 2HALF_TURN_DEGREES) .- HALF_TURN_DEGREES))
    gaps = diff(v)
    k = isempty(gaps) ? 0 : argmax(gaps)
    wrap = first(v) + 2HALF_TURN_DEGREES - last(v)
    return k == 0 || wrap >= gaps[k] ? (first(v), last(v)) : (v[k+1], v[k])
end
"""The number of written rows with a fit and with an accepted fit, in any fit group."""
fit_counts(p::ColumnarProduct, written) =
    (; rows_fitted=rows_with(p, written, "fit_present"), rows_accepted=rows_with(p, written, "accepted"))
"""
Written rows with `field` set in any fit group; fill where the product does not
say (no `fit_groups`, or any group without the variable: a partial count would
read as a complete one).
"""
function rows_with(p::ColumnarProduct, written, field)
    haskey(p.attributes, FIT_GROUPS_ATTRIBUTE) || return CATALOG_INT_FILL
    names = [group_column(String(g), field) for g in text_list(p.attributes[FIT_GROUPS_ATTRIBUTE])]
    all(in(p.names), names) || return CATALOG_INT_FILL
    any_set = reduce((x, name) -> x .| (stored(p, name) .== 1), names; init=falses(length(written)))
    return Int64(count(written .& any_set))
end

"""SHA-256 of a product file, or of a Zarr store's files (`CATALOG_TREE_HASH`)."""
content_sha256(::RetrievalIO.ProductFormat, path) = bytes2hex(open(sha256, path))
function content_sha256(::RetrievalIO.ZarrStore, path)
    files = sort!([relpath(joinpath(root, f), path) for (root, _, fs) in walkdir(path) for f in fs])
    return bytes2hex(sha256(join(("$f $(bytes2hex(open(sha256, joinpath(path, f))))\n" for f in files))))
end

"""
    write_catalog(format, path, entries) -> path

Write catalog rows (`catalog_entry`) as a table with one row per product
along `$CATALOG_ROW_DIMENSION`. The file appears at `path` when it is
complete; an existing file is an error.
"""
function write_catalog(format::RetrievalIO.ProductFormat, path::AbstractString, entries::AbstractVector{<:NamedTuple})
    isempty(entries) && throw(ArgumentError("a catalog needs at least one product"))
    keys_ = keys(first(entries))
    all(e -> keys(e) == keys_, entries) || throw(ArgumentError("catalog entries have different fields"))
    vars = [catalog_variable(k, [getfield(e, k) for e in entries]) for k in keys_]
    schema = RetrievalIO.ProductSchema(CATALOG_ROW_DIMENSION, RetrievalIO.Dimension[], vars;
        attributes=Dict{String,Any}("title" => "IMAP-DOAS columnar product catalog", "Conventions" => COLUMNAR_CONVENTIONS,
                                    "catalog_version" => CATALOG_VERSION, "product_tree_hash" => CATALOG_TREE_HASH,
                                    "date_created" => Dates.format(Dates.now(Dates.UTC), COLUMNAR_DATE_FORMAT)))
    b = RetrievalIO.RowBatch(schema, collect(eachindex(entries)))
    for (j, e) in enumerate(entries), k in keys_
        RetrievalIO.set_row!(b, schema, String(k), j, getfield(e, k))
    end
    write_output(path) do partial
        w = RetrievalIO.create(format, partial, schema, length(entries))
        try
            RetrievalIO.write_rows!(w, b)
            RetrievalIO.finalize!(w)
        catch
            RetrievalIO.abort!(w)
            rethrow()
        end
    end
    return path
end
catalog_variable(k, values::AbstractVector{<:AbstractString}) =
    RetrievalIO.Variable(String(k), RetrievalIO.FixedText{max(1, maximum(ncodeunits, values))}; attributes=catalog_attributes(k))
catalog_variable(k, values::AbstractVector{T}) where {T<:Real} = RetrievalIO.Variable(String(k), T; attributes=catalog_attributes(k))
catalog_attributes(k) = get(CATALOG_ATTRIBUTES, String(k), Dict{String,Any}())
