abstract type AbstractLayerOptics end

"""Compute layer-resolved optical depths before assembling fitted coefficients."""
struct FullLayerOptics <: AbstractLayerOptics end

"""Accumulate eligible archived OCO linear ABSCO subcolumns on CUDA."""
struct ArchivedAbscoSubcolumnOptics <: AbstractLayerOptics end

"""
Sum eligible layer optical depths per fitted state on the device, batched over
the soundings of one stacked solve. Windows or providers without a batched
evaluation, and runs fitted one sounding at a time, keep full host layers.
"""
struct BatchedLayerOptics <: AbstractLayerOptics end

layer_optics_name(::FullLayerOptics) = "full_layers"
layer_optics_name(::ArchivedAbscoSubcolumnOptics) = "archived_absco_subcolumns"
layer_optics_name(::BatchedLayerOptics) = "batched_layer_sums"

"""
What a run does when a Float64 run, or batched device layer sums, would read
ABSCO tables with Float32 node wavenumbers (see `check_table_nodes`). Rounding
the nodes shifts every spectral line of the table, so such tables bias exact
lookups. The run key `float32_table_nodes` selects one: `"warn"` (default),
`"error"` or `"allow"`.
"""
abstract type TableNodePolicy end
"""Warn about Float32 table nodes and continue (the default)."""
struct WarnTableNodes <: TableNodePolicy end
"""Refuse Float32 table nodes."""
struct ErrorTableNodes <: TableNodePolicy end
"""Accept Float32 table nodes without a message."""
struct AllowTableNodes <: TableNodePolicy end

const FLOAT32_TABLE_NODE_POLICIES = Dict("warn" => WarnTableNodes(), "error" => ErrorTableNodes(), "allow" => AllowTableNodes())

const LAYER_OPTICS = Dict("full_layers" => FullLayerOptics(),
                          "archived_absco_subcolumns" => ArchivedAbscoSubcolumnOptics(),
                          "batched_layer_sums" => BatchedLayerOptics())

"""
Default number of independently prepared soundings fitted by one batched MAP
solve on CUDA (run key `sounding_batch_size`). Each solve then evaluates all
soundings' forward models and normal equations in parallel instead of one
sounding per launch. Larger values amortize kernel launches further but hold
more prepared soundings in host memory before their products are written.
"""
const NVIDIA_SOUNDING_BATCH_SIZE = 256
"""
Default batch size on CPU. One keeps the per-sounding dense solver, which
threads across soundings instead.
"""
const CPU_SOUNDING_BATCH_SIZE = 1

"""
Default number of native OCO preparation workers on CUDA when soundings are
fitted in batches (overridden by `oco.workers`, capped by the thread count).
Preparation can allocate device buffers, for example device subcolumn sums, so
this default does not grow with the host's thread count.
"""
const NVIDIA_PREPARATION_WORKERS = 8

default_sounding_batch_size(::CPU) = CPU_SOUNDING_BATCH_SIZE
default_sounding_batch_size(::NVIDIA) = NVIDIA_SOUNDING_BATCH_SIZE

function checked_sounding_batch_size(n)
    n isa Integer && !(n isa Bool) && n > 0 || throw(ArgumentError("sounding_batch_size must be a positive integer"))
    return Int(n)
end

"""
Resolved recipe, scene, destination, precision, backend and optical-depth method
for one calculation. `sounding_batch_size` is the largest number of independent
soundings fitted by one batched solve. Recipes with walking priors always fit
one sounding at a time in acquisition order.
"""
struct Run{R,B,T,S,O<:AbstractLayerOptics,N<:TableNodePolicy,P<:ProductOutput}
    recipe::R
    recipe_path::Union{Nothing,String}
    scene::S
    output::String
    backend::B
    precision::Type{T}
    fire_sounding_ids::Set{Int64}
    layer_optics::O
    sounding_batch_size::Int
    float32_table_nodes::N
    product::P
    detect_potassium_emission::Bool
    function Run(recipe::R, recipe_path, scene::S, output, backend::B, precision::Type{T}, ids, layer_optics::O,
                 sounding_batch_size, float32_table_nodes::N=WarnTableNodes(),
                 product::P=SoundingGroupsHDF5(), detect_potassium_emission::Bool=false) where {R,B,T,S,O<:AbstractLayerOptics,N<:TableNodePolicy,P<:ProductOutput}
        return new{R,B,T,S,O,N,P}(recipe,recipe_path,scene,output,backend,precision,ids,layer_optics,
                              checked_sounding_batch_size(sounding_batch_size),float32_table_nodes,product,detect_potassium_emission)
    end
end

Run(recipe, recipe_path, input, output, backend, precision) =
    Run(recipe, recipe_path, input, output, backend, precision, Set{Int64}())
Run(recipe, recipe_path, input, output, backend, precision, ids) =
    Run(recipe, recipe_path, input, output, backend, precision, ids, FullLayerOptics())
Run(recipe, recipe_path, input, output, backend, precision, ids, layer_optics) =
    Run(recipe, recipe_path, input, output, backend, precision, ids, layer_optics, default_sounding_batch_size(backend))

"""Largest number of soundings fitted by one solve. Walking priors fit one sounding at a time."""
effective_sounding_batch_size(r) = has_walking_states(r.recipe) ? 1 : r.sounding_batch_size
function checked_fire_ids(ids)
    ids isa Vector && all(id -> id isa Integer && !(id isa Bool) && id > 0,ids) ||
        throw(ArgumentError("fire.sounding_ids must contain positive integer sounding IDs"))
    allunique(ids) || throw(ArgumentError("duplicate fire.sounding_ids"))
    return Set{Int64}(ids)
end
