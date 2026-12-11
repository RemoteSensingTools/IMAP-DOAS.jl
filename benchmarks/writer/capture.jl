# Captured soundings of a native OCO run, replayed by the writer benchmarks.

using IMAPDOAS, Printf, Random, Serialization
const IM = IMAPDOAS

const JITTER = 1e-4
const REPLAY_SEED = 20261207

#### Capture

"""A product that keeps every delivered sounding in memory."""
struct Capture <: IM.ProductOutput
    soundings::Vector{Any}
    attributes::Dict{String,Any}
    prior_sources::Dict{String,UInt32}
end
Capture() = Capture(Any[], Dict{String,Any}(), Dict{String,UInt32}())
IM.with_product(f, c::Capture, r) = (f(c); r.output)
IM.product_attributes(c::Capture) = c.attributes
# Delivered soundings are not modified afterwards (the columnar writer relies on it too), so no copy is kept.
IM.write_sounding!(c::Capture, i, scene, results; prior_sources, recipe, products=nothing) = push!(c.soundings, (scene, results))
IM.finish_product!(c::Capture, recipe, ids, prior_sources, checkpoint, late_attributes) = merge!(c.prior_sources, prior_sources)

with_product_output(r, product, output) = IM.Run(r.recipe, r.recipe_path, r.scene, output, r.backend, r.precision,
    r.fire_sounding_ids, r.layer_optics, r.sounding_batch_size, r.float32_table_nodes, product)

#### Jitter

jitter(rng, x::AbstractFloat) = isfinite(x) && x != 0 ? x * (1 + JITTER * randn(rng)) : x
jitter(rng, x::AbstractArray{<:AbstractFloat}) = map(v -> jitter(rng, v), x)
jitter(rng, x::NamedTuple) = map(v -> jitter(rng, v), x)
jitter(rng, x::Tuple) = map(v -> jitter(rng, v), x)
jitter(rng, x::Vector{<:NamedTuple}) = [jitter(rng, v) for v in x]
jitter(rng, x::Dict) = Dict(k => jitter(rng, v) for (k, v) in x)
jitter(rng, x) = x

"""The soundings of the run `capture_toml`, cached next to it as `.jls` (scratch) to rerun benchmarks alone."""
function load_capture(capture_toml)
    cached = string(first(splitext(capture_toml)), ".jls")
    isfile(cached) && return deserialize(cached)
    c = Capture()
    capture_run = read_run(capture_toml)
    t = @elapsed run_retrieval(with_product_output(capture_run, c, joinpath(dirname(cached), "capture.unused")))
    @printf("# captured %d soundings in %.1f s\n", length(c.soundings), t)
    serialize(cached, c)
    return c
end

"""A captured sounding with every fit jittered (`JITTER`), as a distinct sounding of the orbit."""
jittered(rng, (scene, results)) = (scene, jittered_groups(rng, results))
jittered_groups(rng, results::Tuple) = map(g -> jittered_group(rng, g), results)
# The element type of the delivered vector is kept (a union of the group result types).
jittered_groups(rng, results::AbstractVector) = convert(typeof(results), [jittered_group(rng, g) for g in results])
# Same group result type as delivered (its field types may be unions).
jittered_group(rng, g) = typeof(g)(Tuple(merge(g, (; fits=[jitter(rng, fit) for fit in g.fits]))))
