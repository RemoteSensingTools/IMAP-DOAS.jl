# A made-up profile retrieval, unrelated to any particular package, written
# through every format with concurrent out-of-order batches and read back.

using Random
using RetrievalIO
using RetrievalIO: Dimension, Variable, StaticVariable, set_row!, create, write_rows!, write_attributes!, finalize!,
    read_variable, reopen, rows_written, check_format, recompress, Contiguous, Uncompressed, Deflate, Zstd, LZ4,
    NoShuffle, ByteShuffle, BitShuffle
import NCDatasets, Blosc, Zarr

const NSOUNDINGS = 1000
const NLEVELS = 20
const BAND_PIXELS = (a=50, b=80)
const BATCH = 64
const SKIPPED = 701:733          # rows never delivered
const SAMPLE_EVERY = 97          # rows copied into the secondary spectra table
const CHILD_START_SECONDS = 600   # longest wait for the killed-writer process to report it is ready

function profile_schema()
    dims = [Dimension("level", NLEVELS), Dimension("level_2", NLEVELS), Dimension("pixel_a", BAND_PIXELS.a), Dimension("pixel_b", BAND_PIXELS.b),
            Dimension("state", 3)]
    vars = [Variable("sounding_id", Int64; attributes=Dict("long_name" => "sounding identifier"), marking=RetrievalIO.UnmarkedFill()),
            Variable("latitude", Float32; attributes=Dict("units" => "degrees_north")),
            Variable("xgas", Float64; attributes=Dict("units" => "mol mol-1")),
            Variable("profile", Float64, ["level"]),
            Variable("averaging_kernel", Float32, ["level", "level_2"]),
            Variable("radiance_a", Float32, ["pixel_a"]),
            Variable("radiance_b", Float32, ["pixel_b"]),
            Variable("pixel_count_b", Int32; attributes=Dict("long_name" => "valid entries of radiance_b")),
            Variable("status", FixedText{16}),
            Variable("quality", UInt8),
            Variable("state_value", Float64, ["state"])]
    statics = [StaticVariable("pressure", collect(range(1000.0, 50.0; length=NLEVELS)), ["level"];
                              attributes=Dict("units" => "hPa")),
               StaticVariable("state_name", FixedText{12}.(["scale", "shift", "offset"]), ["state"])]
    return ProductSchema("sounding", dims, vars; statics,
                         attributes=Dict("title" => "synthetic profile retrieval", "version" => 3,
                                         "sources" => ["a.h5", "b.h5"], "threshold" => 0.25))
end

# Deterministic content per row; band b is ragged (shorter for odd rows).
function row_values(r)
    rng = Xoshiro(r)
    nb = isodd(r) ? BAND_PIXELS.b - 7 : BAND_PIXELS.b
    (sounding_id=Int64(2025_0000_0000 + r), latitude=Float32(-60 + r / 10), xgas=4.2e-4 + r * 1e-9,
     profile=rand(rng, NLEVELS), averaging_kernel=rand(rng, Float32, NLEVELS, NLEVELS),
     radiance_a=rand(rng, Float32, BAND_PIXELS.a), radiance_b=rand(rng, Float32, nb), pixel_count_b=Int32(nb),
     status=isodd(r) ? "converged" : "max_iterations", quality=UInt8(r % 3), state_value=rand(rng, 3))
end

function make_batch(s, rows)
    b = RowBatch(s, rows)
    for (j, r) in enumerate(rows), (name, value) in pairs(row_values(r))
        set_row!(b, s, String(name), j, value)
    end
    return b
end

# Batches complete out of order; one batch has scattered rows.
function batch_plan(seed)
    rows = setdiff(1:NSOUNDINGS, SKIPPED)
    plan = [collect(c) for c in Iterators.partition(rows, BATCH)]
    push!(plan, splice!(plan[2], [1, 5, 9]))
    return shuffle(Xoshiro(seed), plan)
end

function write_product(format, path; seed=1, tasks=4)
    s = profile_schema()
    w = create(format, path, s, NSOUNDINGS)
    bg = BackgroundWriter(w; tasks)
    for rows in batch_plan(seed)
        put!(bg, make_batch(s, rows))
    end
    close(bg)
    write_attributes!(w, Dict("rows_written" => rows_written(w)))
    return finalize!(w)
end

function expected(name)
    s = profile_schema()
    v = s.variables[s.index[name]]
    shape = Tuple(RetrievalIO.dimension_length(s, d) for d in v.dims)
    T = v.eltype <: FixedText ? String : v.eltype
    fillv = v.eltype <: FixedText ? "" : RetrievalIO.default_fill(v.eltype)
    out = fill(fillv, shape..., NSOUNDINGS)
    for r in setdiff(1:NSOUNDINGS, SKIPPED)
        x = getproperty(row_values(r), Symbol(name))
        x isa AbstractArray ? (view(out, axes(x)..., r) .= x) : (out[r] = x)
    end
    return out
end
same(a, b) = isequal(a, b)

