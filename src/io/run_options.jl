# The `Run` type and its checked construction (positional and the keyword `Run(model; …)`),
# the residual emission screen choice and the default batch sizes and preparation workers per backend.

"""
    EmissionScreen

Optional diagnostic that a run evaluates on each fitted sounding's residuals
without changing the fit. `Run.emission_screen` holds one. To add a screen,
define a subtype carrying its parameters, with methods of `check_screen`
(whether the recipe has a window to screen, `run.jl`), `screen_cache`,
`screen_product` (the per-sounding evaluation, `sounding_products.jl`),
`screen_provenance!` (run attributes, `run_metadata.jl`) and `screen_columns`
(columnar product, `writers/columns.jl`). The run TOML key (`emission_screen`
in `read_run.jl`) and the `potassium` field of `SoundingProducts` still name
the one screen that exists and need a second entry as well.
"""
abstract type EmissionScreen end

"""No residual screen (the default)."""
struct NoEmissionScreen <: EmissionScreen end

"""Refuse a residual screen that can evaluate no window of `recipe`; returns the screen."""
check_screen(screen::EmissionScreen,recipe) = screen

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

"""The absolute path of an output; the slash some shells append to a directory (`x.zarr/`) is not part of its name."""
function output_path(output)
    path = abspath(output)
    return isempty(basename(path)) ? dirname(path) : path
end

"""Marks fields that the `Run` constructor has already checked and normalized."""
struct CheckedRunFields end

"""
Resolved recipe, scene, destination, precision, backend and optical-depth method
for one calculation. `sounding_batch_size` is the largest number of independent
soundings fitted by one batched solve. Recipes with walking priors always fit
one sounding at a time in acquisition order. `emission_screen` is the optional
residual diagnostic evaluated on every fitted sounding ([`EmissionScreen`](@ref)).
Derive a changed copy with `with_fields(run; output=…)`, which keeps every other field.

Every construction, positional, by keyword (`Run(model; …)`), from a run file
or by `with_fields`, runs the same checks and normalization: the precision is
Float32 or Float64, the input names only windows and gases of the recipe
(`check_input_names`), the residual screen has a window to screen, fire sounding IDs are distinct positive integers, the
batch size is positive, and the output and a scene file path are made absolute.
"""
struct Run{R,B,T,S,O<:AbstractLayerOptics,N<:TableNodePolicy,P<:ProductOutput,E<:EmissionScreen}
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
    emission_screen::E
    function Run(recipe, recipe_path, scene, output, backend, precision::Type, ids, layer_optics::AbstractLayerOptics,
                 sounding_batch_size, float32_table_nodes::TableNodePolicy=WarnTableNodes(),
                 product::ProductOutput=default_product(), emission_screen::EmissionScreen=NoEmissionScreen())
        precision in (Float32,Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
        return Run(CheckedRunFields(),recipe,recipe_path,check_input_names(recipe,run_input(scene)),output_path(output),
                   backend,precision,checked_fire_ids(ids),layer_optics,checked_sounding_batch_size(sounding_batch_size),
                   float32_table_nodes,product,check_screen(emission_screen,recipe))
    end
    # The input's type is known here, after the check above.
    """Internal: store fields the constructor above has checked and normalized, without checking them; call no other way."""
    function Run(::CheckedRunFields, recipe::R, recipe_path, scene::S, output::String, backend::B, precision::Type{T},
                 ids::Set{Int64}, layer_optics::O, sounding_batch_size::Int, float32_table_nodes::N, product::P,
                 emission_screen::E) where {R,B,T,S,O<:AbstractLayerOptics,N<:TableNodePolicy,P<:ProductOutput,E<:EmissionScreen}
        return new{R,B,T,S,O,N,P,E}(recipe,recipe_path,scene,output,backend,precision,ids,layer_optics,
                                    sounding_batch_size,float32_table_nodes,product,emission_screen)
    end
end

"""
    Run(model; scene, output, backend=CPU(), precision=Float64, fire_sounding_ids=(),
        layer_optics=FullLayerOptics(), sounding_batch_size=default_sounding_batch_size(backend),
        float32_table_nodes=WarnTableNodes(), product=default_product(), emission_screen=NoEmissionScreen())

Bind a model to a prepared HDF5 scene or native OCO input and an output file.
`product` chooses how the product is written (`ColumnarOutput`); the default
is an uncompressed CDF-5 netCDF file without spectra or prior trace
(`default_product`).
Pass the result to `run_retrieval`. For in-memory spectra, use `prepare` and
`retrieve` directly.
`ArchivedAbscoSubcolumnOptics()` selects device-side subcolumn accumulation
for compatible native OCO windows. Other windows use `FullLayerOptics()`.
`sounding_batch_size` bounds the number of independent soundings fitted by one
batched solve. Walking priors always fit one sounding at a time.
`float32_table_nodes` (`WarnTableNodes()`, `ErrorTableNodes()` or `AllowTableNodes()`) handles ABSCO tables with
Float32 node wavenumbers in Float64 runs and batched device sums.
`emission_screen=PotassiumResidualScreen()` writes a per-sounding K I screening
diagnostic when `run_retrieval` saves the product; pass
`PotassiumResidualScreen(potassium_screen_parameters(Dict("min_snr" => 6.0)))`
to change a threshold.
"""
function Run(model::Recipe; scene::Union{AbstractString,OCOInput}, output::AbstractString,
             backend::ComputeBackend=CPU(), precision=Float64, fire_sounding_ids=(),
             layer_optics::AbstractLayerOptics=FullLayerOptics(),
             sounding_batch_size::Integer=default_sounding_batch_size(backend),
             float32_table_nodes::TableNodePolicy=WarnTableNodes(), product::ProductOutput=default_product(),
             emission_screen::EmissionScreen=NoEmissionScreen())
    # Checked here too, so that a value that is not a type gets the same message.
    precision in (Float32,Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
    path = isnothing(model.snapshot) ? nothing : model.snapshot.path
    # The positional constructor checks the fields and makes the paths absolute.
    return Run(model,path,scene,output,backend,precision,collect(fire_sounding_ids),layer_optics,sounding_batch_size,
               float32_table_nodes,product,emission_screen)
end

Run(recipe, recipe_path, input, output, backend, precision) =
    Run(recipe, recipe_path, input, output, backend, precision, Set{Int64}())
Run(recipe, recipe_path, input, output, backend, precision, ids) =
    Run(recipe, recipe_path, input, output, backend, precision, ids, FullLayerOptics())
Run(recipe, recipe_path, input, output, backend, precision, ids, layer_optics) =
    Run(recipe, recipe_path, input, output, backend, precision, ids, layer_optics, default_sounding_batch_size(backend))

"""Largest number of soundings fitted by one solve. Walking priors fit one sounding at a time."""
effective_sounding_batch_size(r) = has_walking_states(r.recipe) ? 1 : r.sounding_batch_size
"""Fire sounding IDs as a set: any collection (array, set, tuple, range) of distinct positive integers."""
function checked_fire_ids(ids)
    list = collect(ids)
    all(id -> id isa Integer && !(id isa Bool) && id > 0,list) ||
        throw(ArgumentError("fire.sounding_ids must contain positive integer sounding IDs"))
    allunique(list) || throw(ArgumentError("duplicate fire.sounding_ids"))
    return Set{Int64}(list)
end
# A single value or a string is not a collection of IDs, although Julia iterates it.
checked_fire_ids(ids::Union{Number,AbstractString,AbstractChar}) =
    throw(ArgumentError("fire.sounding_ids must be a list of positive integer sounding IDs"))
# The IDs of an existing run (`with_fields`) are checked again and kept as they are.
checked_fire_ids(ids::Set{Int64}) = (checked_fire_ids(collect(ids)); ids)
