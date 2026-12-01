"""Ordinary Julia array execution."""
struct CPU end
"""NVIDIA execution, provided by the CUDA extension."""
struct NVIDIA end

abstract type StateKind end
"""Multiplicative scale on a gas prior profile."""
struct GasScale <: StateKind end
"""
Natural logarithm of a multiplicative gas scale. A zero state reproduces the prior profile.

```jldoctest
julia> IMAPDOAS.scale(GasLogScale(), 0.0)
1.0
```
"""
struct GasLogScale <: StateKind end
"""Residual wavelength shift in picometers."""
struct Shift <: StateKind end
"""Reflecting boundary pressure in hPa."""
struct ReflectorPressure <: StateKind end
abstract type ContinuumPlacement end
"""Evaluate the multiplicative continuum on the fine grid before instrument integration."""
struct BeforeILS <: ContinuumPlacement end
"""Evaluate the multiplicative continuum at detector wavelengths after integration."""
struct AfterILS <: ContinuumPlacement end
abstract type EmissionPlane end
"""A radiance model without an additive emission source."""
struct NoEmission <: EmissionPlane end
"""Additive fluorescence reported at the sensor."""
struct ApparentSIF <: EmissionPlane end
"""Surface fluorescence transmitted along the viewing leg."""
struct SurfaceSIF <: EmissionPlane end

"""A named physical state. Gas groups use (lower, upper] pressure bounds in hPa."""
struct State{K<:StateKind}
    id::String
    kind::K
    species::String
    unit::String
    pressure_hpa::Tuple{Float64,Float64}
    mean::Float64
    sigma::Float64
    lower::Float64
    upper::Float64
    step::Float64
    walk_sigma::Float64
    accept_chi2::Float64
end

"""A spectral fit interval with its own linear continuum and optional emission amplitude."""
struct Window{C<:ContinuumPlacement,E<:EmissionPlane,I}
    id::String
    range_nm::Tuple{Float64,Float64}
    reference_nm::Float64
    degree::Int
    continuum::C
    emission::E
    states::Vector{String}
    fixed_gases::Vector{String}
    instrument::I
end

"""
    Recipe(table::AbstractDict; directory=pwd())

Construct a version-1 scientific recipe from a dictionary with TOML keys.
Resolve relative spectroscopy files from `directory`.
"""
struct Recipe{W,S,A}
    windows::W
    states::S
    algorithm::A
    spectroscopy::Dict{String,SpectroscopySource}
end

"""Resolved recipe, scene, destination, precision and backend for one calculation."""
struct Run{R,B,T}
    recipe::R
    recipe_path::String
    scene::String
    output::String
    backend::B
    precision::Type{T}
end

function fields(table, allowed, path)
    table isa AbstractDict || throw(ArgumentError("$path must be a table"))
    for key in keys(table)
        key in allowed || throw(ArgumentError("unknown field $path.$key"))
    end
    return table
end

function required(table, key, path)
    get(table, key) do
        throw(ArgumentError("missing $path.$key"))
    end
end

function choice(options, key, path)
    get(options, key) do
        throw(ArgumentError("invalid $path = $(repr(key)); expected one of $(join(keys(options), ", "))"))
    end
end

function interval(values, path)
    values isa AbstractVector && length(values) == 2 &&
        all(x -> x isa Real, values) && values[1] < values[2] ||
        throw(ArgumentError("$path must contain increasing lower and upper bounds"))
    return (Float64(values[1]), Float64(values[2]))
end

function distinct_names(values, path)
    values isa AbstractVector && all(x -> x isa AbstractString, values) && allunique(values) ||
        throw(ArgumentError("$path must contain distinct names"))
    return String[value for value in values]
end

const STATE_KINDS = Dict(
    "scale" => GasScale(),
    "log_scale" => GasLogScale(),
    "shift" => Shift(),
    "reflector_pressure" => ReflectorPressure(),
)
const CONTINUUM_PLACEMENTS = Dict("pre_ils" => BeforeILS(), "post_ils" => AfterILS())
const EMISSION_PLANES = Dict("none" => NoEmission(), "apparent" => ApparentSIF(), "surface" => SurfaceSIF())
const RESPONSE_SOURCES = Dict("prepared" => PreparedResponse(), "measured" => MeasuredResponse())
const SOLVERS = Dict("safeguarded_gauss_newton" => OE.SafeguardedGaussNewton, "gauss_newton" => OE.GaussNewton)
const BACKENDS = Dict("cpu" => CPU(), "cuda" => NVIDIA())
const PRECISIONS = Dict("Float32" => Float32, "Float64" => Float64)

const GasProfileState = Union{GasScale,GasLogScale}

state_defaults(::GasScale) = (unit="1", lower=0.0, step=0.001)
state_defaults(::GasLogScale) = (unit="1", lower=-Inf, step=0.001)
state_defaults(::Shift) = (unit="pm", lower=-Inf, step=0.05)
state_defaults(::ReflectorPressure) = (unit="hPa", lower=0.0, step=1.0)

function state_profile(::GasProfileState, table, path)
    species = String(required(table, "species", path))
    pressure = interval(get(table, "pressure_hpa", [0.0, Inf]), "$path.pressure_hpa")
    return species, pressure
end

function state_profile(::StateKind, table, path)
    if haskey(table, "pressure_hpa") || haskey(table, "species")
        throw(ArgumentError("$path.kind does not take a gas profile"))
    end
    return "", (0.0, Inf)
end

function parse_state(id, table)
    path = "states.$id"
    fields(table, ("kind", "unit", "mean", "sigma", "lower", "upper", "species",
                   "pressure_hpa", "walk_sigma", "accept_chi2", "step"), path)
    kind = choice(STATE_KINDS, required(table, "kind", path), "$path.kind")
    species, pressure = state_profile(kind, table, path)
    defaults = state_defaults(kind)
    unit = defaults.unit
    get(table, "unit", unit) == unit || throw(ArgumentError("$path.unit must be $unit"))

    mean = Float64(required(table, "mean", path))
    sigma = Float64(required(table, "sigma", path))
    lower = Float64(get(table, "lower", defaults.lower))
    upper = Float64(get(table, "upper", Inf))
    isfinite(mean) && sigma > 0 && lower <= mean <= upper && lower < upper ||
        throw(ArgumentError("invalid $path prior or bounds"))

    walk_sigma = Float64(get(table, "walk_sigma", Inf))
    accept_chi2 = Float64(get(table, "accept_chi2", Inf))
    walk_sigma > 0 && accept_chi2 > 0 && (isinf(walk_sigma) || kind isa Shift) ||
        throw(ArgumentError("invalid $path.walk_sigma or accept_chi2"))
    step = Float64(get(table, "step", defaults.step))
    isfinite(step) && step > 0 || throw(ArgumentError("invalid $path.step"))
    return State(id, kind, species, unit, pressure, mean, sigma, lower, upper, step,
                 walk_sigma, accept_chi2)
end

function parse_window(id, table)
    path = "windows.$id"
    fields(table, ("range_nm", "reference_nm", "continuum_degree", "continuum", "emission",
                   "states", "fixed_gases", "instrument"), path)
    bounds = interval(required(table, "range_nm", path), "$path.range_nm")
    all(isfinite, bounds) && first(bounds) > 0 ||
        throw(ArgumentError("$path.range_nm must be positive and finite"))
    reference = Float64(get(table, "reference_nm", sum(bounds) / 2))
    isfinite(reference) && reference > 0 ||
        throw(ArgumentError("$path.reference_nm must be positive and finite"))
    degree = get(table, "continuum_degree", 0)
    degree isa Integer && degree >= 0 ||
        throw(ArgumentError("$path.continuum_degree must be a nonnegative integer"))

    continuum = choice(CONTINUUM_PLACEMENTS, get(table, "continuum", "pre_ils"), "$path.continuum")
    emission = choice(EMISSION_PLANES, get(table, "emission", "none"), "$path.emission")
    instrument = choice(RESPONSE_SOURCES, get(table, "instrument", "prepared"), "$path.instrument")
    states = distinct_names(get(table, "states", String[]), "$path.states")
    fixed_gases = distinct_names(get(table, "fixed_gases", String[]), "$path.fixed_gases")
    return Window(id, bounds, reference, degree, continuum, emission, states, fixed_gases, instrument)
end

"""Resolve the named states in the order declared by a window."""
function window_states(recipe::Recipe, window::Window)
    return Tuple(only(state for state in recipe.states if state.id == id) for id in window.states)
end

function validate_window_states(window, states)
    path = "windows.$(window.id)"
    for kind in (Shift, ReflectorPressure)
        count(state -> state.kind isa kind, states) <= 1 ||
            throw(ArgumentError("$path contains multiple $kind states"))
    end
    gases = filter(state -> state.kind isa GasProfileState, states)
    if !isempty(gases) && any(state -> state.kind isa ReflectorPressure, states)
        throw(ArgumentError("$path: a fitted reflecting boundary currently requires fixed gas profiles"))
    end

    for (index, gas) in pairs(gases)
        species = gas.species
        species in window.fixed_gases && throw(ArgumentError("$path both fixes and fits $species"))
        lower, upper = gas.pressure_hpa
        for other in gases[1:index-1]
            other.species == species || continue
            other_lower, other_upper = other.pressure_hpa
            if max(lower, other_lower) < min(upper, other_upper)
                throw(ArgumentError("$path has overlapping pressure groups for $species"))
            end
        end
    end
    return nothing
end

function parse_solver(table)
    fields(table, ("algorithm", "max_iter", "tolerance"), "solver")
    algorithm = choice(SOLVERS, get(table, "algorithm", "safeguarded_gauss_newton"), "solver.algorithm")
    iterations = get(table, "max_iter", 20)
    tolerance = Float64(get(table, "tolerance", 1e-4))
    iterations isa Integer && iterations > 0 && isfinite(tolerance) && tolerance > 0 ||
        throw(ArgumentError("invalid solver.max_iter or solver.tolerance"))
    return algorithm(max_iter=iterations, tol=tolerance)
end

function Recipe(table::AbstractDict; directory=pwd())
    fields(table, ("recipe_version", "windows", "states", "solver", "spectroscopy"), "recipe")
    get(table, "recipe_version", nothing) === 1 || throw(ArgumentError("expected recipe_version = 1"))
    window_tables = required(table, "windows", "recipe")
    isempty(window_tables) && throw(ArgumentError("recipe.windows is empty"))
    windows = Tuple(parse_window(id, window_tables[id]) for id in sort!(collect(keys(window_tables))))

    state_tables = get(table, "states", Dict())
    state_ids = unique(id for window in windows for id in window.states)
    mismatched = symdiff(Set(state_ids), Set(keys(state_tables)))
    isempty(mismatched) || throw(ArgumentError("windows.states and declared states differ: $mismatched"))
    states = Tuple(parse_state(id, state_tables[id]) for id in state_ids)

    algorithm = parse_solver(get(table, "solver", Dict()))
    providers = spectroscopy_config(get(table, "spectroscopy", Dict()), abspath(directory))
    species = Set{String}(state.species for state in states)
    recipe = Recipe(windows, states, algorithm, providers)
    for window in windows
        validate_window_states(window, window_states(recipe, window))
        union!(species, window.fixed_gases)
    end
    issubset(keys(providers), species) || throw(ArgumentError("spectroscopy contains an unused species"))
    return recipe
end

"""Read a version-1 recipe with spectroscopy paths relative to its TOML file."""
function read_recipe(path)
    return Recipe(parsefile(path); directory=dirname(abspath(path)))
end

"""Read a run file. Paths are relative to the TOML containing the path."""
function read_run(path)
    table = fields(parsefile(path), ("run_version", "recipe", "scene", "output", "backend", "precision"), "run")
    get(table, "run_version", nothing) === 1 || throw(ArgumentError("expected run_version = 1"))
    directory = dirname(abspath(path))
    resolve(key) = normpath(joinpath(directory, required(table, key, "run")))
    recipe_path = resolve("recipe")
    backend = choice(BACKENDS, get(table, "backend", "cpu"), "run.backend")
    precision = choice(PRECISIONS, get(table, "precision", "Float64"), "run.precision")
    return Run(read_recipe(recipe_path), recipe_path, resolve("scene"), resolve("output"), backend, precision)
end
