# Where a nonlinear state's solver iteration starts. A first-guess source
# changes only the initial value: never the prior mean, its uncertainty or
# the bounds. Each sounding is still fitted independently, so batching and
# the posterior are unchanged; only the solver's path to the optimum differs.

"""
    AbstractFirstGuess

Source of a state's initial solver value. Select it with the state key
`first_guess`. [`RecipeFirstGuess`](@ref) and
[`PreviousFootprintMedian`](@ref) are provided. A new source defines
`first_guess_value(source, memory, state, scene)`, which returns the initial
value in the fitted coordinate or `nothing` for the recipe value; its product
label `first_guess_name`, its `inspect` line `first_guess_description`, its
TOML parser `first_guess_source(::Type, table, path)` with an entry in
`FIRST_GUESS_SOURCES`, and `validate_first_guess(source, kind, path)`. A
source carried between batches also defines `remembers_first_guess` and the
`remember_sample!` update of [`FirstGuessMemory`](@ref IMAPDOAS.FirstGuessMemory).
"""
abstract type AbstractFirstGuess end

"""
    RecipeFirstGuess()

Start at the recipe's initial value: the prior mean, or the configured
initial value of an uninformative prior.
"""
struct RecipeFirstGuess <: AbstractFirstGuess end

"""No frame limit on a carried first guess: the value is held until a later batch replaces it."""
const FIRST_GUESS_UNLIMITED_FRAME_GAP = typemax(Int)
"""No χ² ceiling on the fits that seed a carried first guess, as for a walking prior's `accept_chi2`."""
const FIRST_GUESS_UNLIMITED_CHI2 = Inf

"""
    PreviousFootprintMedian(; max_frame_gap=FIRST_GUESS_UNLIMITED_FRAME_GAP, accept_chi2=FIRST_GUESS_UNLIMITED_CHI2)

Start at the median of the state over the accepted fits (see
[`accepted_fit`](@ref IMAPDOAS.accepted_fit)) of the same footprint in the
most recently completed batch that had any, clamped to the state bounds. Only
fits with `chi2 <= accept_chi2` that end inside the bound margin (see
`inside_walk_bounds`) contribute, as for a walking prior. The value is stored
with the latest frame that contributed to it and expires once a sounding's
frame is more than `max_frame_gap` frames away from that frame; an expired or
missing value starts at the recipe value. Both limits default to none. Batches
of one footprint complete in acquisition order, so the start values depend
only on that order.

Only states whose offsets drift slowly along a footprint take it: wavelength
shifts, wavelength calibration terms and solar stretches (see
`carries_first_guess`). Other kinds are rejected when the recipe is parsed.
"""
struct PreviousFootprintMedian <: AbstractFirstGuess
    max_frame_gap::Int
    accept_chi2::Float64
    function PreviousFootprintMedian(max_frame_gap::Integer,accept_chi2::Real)
        max_frame_gap >= 1 && accept_chi2 > 0 ||
            throw(ArgumentError("previous_footprint_median needs max_frame_gap >= 1 and positive accept_chi2"))
        new(max_frame_gap,accept_chi2)
    end
end
PreviousFootprintMedian(; max_frame_gap=FIRST_GUESS_UNLIMITED_FRAME_GAP, accept_chi2=FIRST_GUESS_UNLIMITED_CHI2) =
    PreviousFootprintMedian(max_frame_gap,accept_chi2)

"""Product label of a first-guess source, recorded as the prior trace's `initial_source`."""
first_guess_name(::RecipeFirstGuess) = "recipe"
first_guess_name(::PreviousFootprintMedian) = "previous_footprint_median"

# The recipe value is the default and is not printed.
first_guess_description(::RecipeFirstGuess) = ""
first_guess_description(source::PreviousFootprintMedian) =
    "   first guess " * first_guess_name(source) * " (max_frame_gap " * frame_gap_description(source.max_frame_gap) *
    ", accept_chi2 " * string(source.accept_chi2) * ")"
frame_gap_description(gap) = gap == FIRST_GUESS_UNLIMITED_FRAME_GAP ? "none" : string(gap)

"""First-guess source types accepted by the state key `first_guess` (a name, or a table with `kind`)."""
const FIRST_GUESS_SOURCES = Dict(first_guess_name(s()) => s for s in (RecipeFirstGuess,PreviousFootprintMedian))

parse_first_guess(table,path) = haskey(table,"first_guess") ?
    parse_first_guess_source(table["first_guess"],"$path.first_guess") : RecipeFirstGuess()
parse_first_guess_source(name::AbstractString,path) = parse_first_guess_source(Dict{String,Any}("kind"=>name),path)
parse_first_guess_source(table::AbstractDict,path) =
    first_guess_source(choice(FIRST_GUESS_SOURCES,required(table,"kind",path),"$path.kind"),table,path)
parse_first_guess_source(value,path) = throw(ArgumentError("$path must be a source name or a table with kind"))
function first_guess_source(::Type{RecipeFirstGuess},table,path)
    fields(table,("kind",),path)
    return RecipeFirstGuess()
end
function first_guess_source(::Type{PreviousFootprintMedian},table,path)
    fields(table,("kind","max_frame_gap","accept_chi2"),path)
    gap = get(table,"max_frame_gap",FIRST_GUESS_UNLIMITED_FRAME_GAP)
    gap isa Integer || throw(ArgumentError("$path.max_frame_gap must be an integer number of frames"))
    chi2 = get(table,"accept_chi2",FIRST_GUESS_UNLIMITED_CHI2)
    chi2 isa Real || throw(ArgumentError("$path.accept_chi2 must be a number"))
    return PreviousFootprintMedian(gap,chi2)
end

"""
    FirstGuessMemory()

Initial values carried between batches by [`PreviousFootprintMedian`](@ref):
per state and footprint, one Float64 value in the fitted coordinate and the
latest frame that contributed to it. One run owns it, and only its fitting
task reads and updates it.
"""
struct FirstGuessMemory
    values::Dict{Tuple{String,Int},@NamedTuple{value::Float64,frame::Int}}
end
FirstGuessMemory() = FirstGuessMemory(Dict{Tuple{String,Int},@NamedTuple{value::Float64,frame::Int}}())

"""A run's first-guess memory, `nothing` when no state of `recipe` carries its first guess."""
first_guess_memory(recipe) = remembers_first_guess(recipe) ? FirstGuessMemory() : nothing

"""
Whether one task must fit each footprint's soundings in acquisition order, one
outstanding job per footprint: walking priors and carried first guesses read
the footprint's previous fits.
"""
sequential_footprints(recipe) = has_walking_states(recipe) || remembers_first_guess(recipe)

"""Whether any state of `recipe` carries its first guess between batches."""
remembers_first_guess(recipe) = any(s -> remembers_first_guess(s.first_guess),recipe.states)
remembers_first_guess(::AbstractFirstGuess) = false
remembers_first_guess(::PreviousFootprintMedian) = true

"""
    first_guess_value(source, memory, state, scene)

Initial value of `state` for `scene` in the fitted coordinate, or `nothing`
for the recipe value. `retrieve` and `retrieve_batch` pass no memory and start
every state at its recipe value; `run` and `retrieve_chunk` carry it.
"""
first_guess_value(::RecipeFirstGuess,memory,state,scene) = nothing
first_guess_value(::PreviousFootprintMedian,::Nothing,state,scene) = nothing
function first_guess_value(source::PreviousFootprintMedian,memory::FirstGuessMemory,state,scene)
    record = get(memory.values,(state.id,scene.footprint),nothing)
    isnothing(record) && return nothing
    # Values more than `max_frame_gap` frames away have expired.
    abs(scene.frame - record.frame) <= source.max_frame_gap || return nothing
    return record.value
end

# Whether a fit may seed the next start of a state with this source.
seeds_first_guess(source::PreviousFootprintMedian,fit) = fit.accepted && fit.chi2 <= source.accept_chi2

"""
    remember_first_guess!(memory, recipe, results)

Replace each footprint's carried initial values by the median of its accepted
fits in `results`, the retrieval results of one batch as `retrieve` returns
them per scene, stored with the latest contributing frame. Fits above the
source's `accept_chi2` or within the bound margin of a state's interval (see
`inside_walk_bounds`) do not contribute: a start on an active bound would seed
the next soundings there. A state without such fits keeps its previous value
until it expires. Fire soundings and potassium candidates share the memory of
their footprint; the value only sets where their solver starts.
"""
remember_first_guess!(::Nothing,recipe,results) = nothing
function remember_first_guess!(memory::FirstGuessMemory,recipe,results)
    remembers_first_guess(recipe) || return memory
    samples = Dict{Tuple{String,Int},Vector{Float64}}()
    frames = Dict{Tuple{String,Int},Int}()
    for scene_results in results, group in scene_results, fit in group.fits, state in recipe.states
        remember_sample!(samples,frames,state.first_guess,state,group,fit)
    end
    for (key,values) in samples
        memory.values[key] = (;value=median!(values),frame=frames[key])
    end
    return memory
end
remember_sample!(samples,frames,::AbstractFirstGuess,state,group,fit) = nothing
function remember_sample!(samples,frames,source::PreviousFootprintMedian,state,group,fit)
    seeds_first_guess(source,fit) || return nothing
    i = findfirst(==(state.id),fit.names)
    isnothing(i) && return nothing
    # Bounds and state are both in the reported coordinate.
    trace = fit.prior_trace[findfirst(t -> t.id == state.id,fit.prior_trace)]
    inside_walk_bounds(fit.product_state[i],trace.lower,trace.upper) || return nothing
    value = fit.product_state[i] - fitted_origin(state.kind)
    isfinite(value) || return nothing
    key = (state.id,group.footprint)
    push!(get!(() -> Float64[],samples,key),value)
    frames[key] = max(get(frames,key,group.frame),group.frame)
    return nothing
end

# Median of a nonempty vector, reordering it.
function median!(values::Vector{Float64})
    n = length(values)
    upper = partialsort!(values,cld(n+1,2))
    isodd(n) && return upper
    return (partialsort!(values,cld(n,2)) + upper) / 2
end
