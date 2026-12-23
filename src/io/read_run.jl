# Run TOML → `Run`: the recipe, observations (prepared scene or native OCO input
# `OCOInput`), output, backend, precision and product options.

function fire_ids(table)
    fields(table, ("sounding_ids",), "fire")
    return checked_fire_ids(required(table,"sounding_ids","fire"))
end
"""
    OCOInput(; l1b, met, frames=nothing, footprints=nothing, grid_step_nm=DEFAULT_GRID_STEP_NM, gas_vmr=Dict(), …)
    OCOInput(input; changes...)

Native OCO L1B/Met inputs, detector sampling and optional one-based subsets,
with the fields and defaults of the run table `[oco]`; the second form copies
`input` with some of its fields changed.
"""
struct OCOInput
    l1b::String
    met::String
    frames::Union{Nothing,Vector{Int}}
    footprints::Union{Nothing,Vector{Int}}
    grid_step_nm::Float64
    pixel_ranges::Dict{String,UnitRange{Int}}
    gas_vmr::Dict{String,NativeGasInput}
    detector_pixels::Dict{String,Dict{Int,UnitRange{Int}}}
    detector_pixel_map_path::Union{String,Nothing}
    detector_pixel_map_sha256::Union{String,Nothing}
    detector_quality::Union{StrictDetectorQuality,EarlyO2SpatialQuality,ArchivedOCODetectorQuality}
    geometry::Union{PlaneParallelAirMass,ArchivedOCOAirMass}
    atmosphere::Union{HydrostaticOCOAtmosphere,ArchivedOCOAtmosphere}
    workers::Union{Int,Nothing}
    window_grid_step_nm::Dict{String,Float64}
    continue_from::Union{String,Nothing}
    excluded_detector_pixels::ExcludedDetectorPixels

    function OCOInput(; l1b, met, frames=nothing, footprints=nothing, grid_step_nm=DEFAULT_GRID_STEP_NM,
                      pixel_ranges=Dict{String,UnitRange{Int}}(), gas_vmr=Dict{String,NativeGasInput}(),
                      detector_pixels=Dict{String,Dict{Int,UnitRange{Int}}}(), detector_pixel_map_path=nothing,
                      detector_pixel_map_sha256=nothing, detector_quality=StrictDetectorQuality(),
                      geometry=PlaneParallelAirMass(), atmosphere=HydrostaticOCOAtmosphere(), workers=nothing,
                      window_grid_step_nm=Dict{String,Float64}(), continue_from=nothing,
                      excluded_detector_pixels=ExcludedDetectorPixels())
        gases = gas_vmr isa Dict{String,NativeGasInput} ? gas_vmr :
            Dict{String,NativeGasInput}(gas => value isa FixedInput ? value : Float64(value) for (gas,value) in gas_vmr)
        isnothing(workers) || (workers isa Int && workers > 0) ||
            throw(ArgumentError("oco.workers must be a positive integer"))
        return new(l1b,met,frames,footprints,grid_step_nm,pixel_ranges,gases,detector_pixels,detector_pixel_map_path,
                   detector_pixel_map_sha256,detector_quality,geometry,atmosphere,workers,window_grid_step_nm,continue_from,
                   excluded_detector_pixels)
    end
end
OCOInput(input::OCOInput; changes...) =
    OCOInput(; (name => getfield(input,name) for name in fieldnames(OCOInput))...,changes...)

function detector_range(bounds, name)
    bounds isa AbstractVector && length(bounds) == 2 && all(x -> x isa Int,bounds) &&
        1 <= bounds[1] <= bounds[2] || throw(ArgumentError("$name requires an inclusive one-based [first,last] pixel range"))
    return bounds[1]:bounds[2]
end

function detector_pixel_map(source, directory, recipe, ranges, footprints)
    pixels = Dict{String,Dict{Int,UnitRange{Int}}}()
    isnothing(source) && return pixels, nothing, nothing
    path = source isa String ? normpath(joinpath(directory,source)) : nothing
    contents = isnothing(path) ? nothing : read(path,String)
    data = isnothing(contents) ? source : TOML.parse(contents)
    fields(data, ("windows",), "detector_pixel_map")
    windows = required(data, "windows", "detector_pixel_map")
    fields(windows, [w.id for w in recipe.windows], "detector_pixel_map.windows")
    isempty(windows) && throw(ArgumentError("detector_pixel_map.windows is empty"))
    for (id, entry) in windows
        name = "detector_pixel_map.windows.$id"
        haskey(ranges,id) && throw(ArgumentError("both pixel_ranges and a fixed detector map supplied for $id"))
        fields(entry, ("range_nm","pixels","footprints"), name)
        if haskey(entry,"range_nm")
            declared = interval(entry["range_nm"], "$name.range_nm")
            nominal = only(w.range_nm for w in recipe.windows if w.id == id)
            all(isapprox.(declared,nominal;rtol=0,atol=RANGE_MATCH_ATOL_NM)) ||
                throw(ArgumentError("$name.range_nm does not match the science recipe"))
        end
        selected = Dict{Int,UnitRange{Int}}()
        # Footprint zero denotes the default range. Native footprint IDs start at one.
        haskey(entry,"pixels") && (selected[0] = detector_range(entry["pixels"], "$name.pixels"))
        for (key,bounds) in subtable(entry,"footprints",name)
            selected[footprint_key(key,"$name.footprints")] = detector_range(bounds, "$name.footprints.$key")
        end
        required_footprints = isnothing(footprints) ? (1:OCO_FOOTPRINTS) : footprints
        haskey(selected,0) || all(fp -> haskey(selected,fp),required_footprints) ||
            throw(ArgumentError("$name lacks a pixel range for a requested footprint"))
        pixels[id] = selected
    end
    return pixels, path, isnothing(contents) ? nothing : bytes2hex(sha256(contents))
end

"""
    excluded_detector_pixels(table) -> ExcludedDetectorPixels

The run key `oco.excluded_detector_pixels`: a table per band (`o2`, `weak_co2`,
`strong_co2`) that lists one-based pixels by footprint.
"""
function excluded_detector_pixels(table)
    name = "oco.excluded_detector_pixels"
    fields(table,OCO_BAND_NAMES,name)
    pixels = Dict{Tuple{Int,Int},Vector{Int}}()
    for (band,label) in enumerate(OCO_BAND_NAMES)
        for (key,ids) in subtable(table,label,name)
            ids isa AbstractVector && all(x -> x isa Int,ids) ||
                throw(ArgumentError("$name.$label.$key must be a list of one-based detector pixels"))
            pixels[band,footprint_key(key,"$name.$label")] = sort(ids)
        end
    end
    return ExcludedDetectorPixels(pixels)
end

function native_indices(table, key)
    haskey(table,key) || return nothing
    values = table[key]
    values isa AbstractVector && !isempty(values) && all(x -> x isa Int && x > 0,values) &&
        allunique(values) || throw(ArgumentError("oco.$key requires distinct positive integer indices"))
    return sort(values)
end

function parse_native_gas_input(gas, value, directory=pwd())
    path = "oco.gas_vmr.$gas"
    water = uppercase(gas) == "H2O"
    if value isa AbstractDict
        source = required(value,"source",path)
        if source in ("specified","constant")
            fields(value,("source","value","unit"),path)
            water && throw(ArgumentError("native H2O comes from Met specific humidity"))
            fraction = required(value,"value",path)
            valid_dry_fraction(fraction) || throw(ArgumentError("$path requires a dry-air mole fraction"))
            unit = optional_text(value,"unit",path)
            isnothing(unit) || unit == "1" || throw(ArgumentError("$path.unit must be 1"))
            return FixedInput(Specified(Float64(fraction);unit))
        end
        if source == "physical_estimate"
            if water
                fields(value,("source","provider"),path)
                get(value,"provider","oco_meteorology") == "oco_meteorology" ||
                    throw(ArgumentError("$path requires the oco_meteorology provider"))
                return NATIVE_WATER_INPUT
            end
            provider = optional_text(value,"provider",path)
            provider in (nothing,"oco_meteorology","oco_geometry") &&
                throw(ArgumentError("$path requires a custom dry mole-fraction provider"))
            return FixedInput(parse_value_source(value,path,directory))
        end
        throw(ArgumentError("unknown $path.source: $source"))
    end
    water && throw(ArgumentError("native H2O comes from Met specific humidity"))
    valid_dry_fraction(value) || throw(ArgumentError("$path requires a dry-air mole fraction"))
    return Float64(value)
end

function checked_grid_spacing(value, key)
    value isa Real && !(value isa Bool) && isfinite(value) && value > 0 ||
        throw(ArgumentError("$key must be positive and finite"))
    return Float64(value)
end

grid_spacing(input::OCOInput,window) = get(input.window_grid_step_nm,window.id,input.grid_step_nm)

function oco_input(table, directory, recipe)
    fields(table, ("l1b","met","frames","footprints","grid_step_nm","pixel_ranges","detector_pixel_map","gas_vmr","detector_quality","geometry","atmosphere","workers","window_grid_step_nm","continue_from",
                   "excluded_detector_pixels"), "oco")
    path(key) = normpath(joinpath(directory,required_text(table,key,"oco")))
    step = checked_grid_spacing(get(table,"grid_step_nm",DEFAULT_GRID_STEP_NM),"oco.grid_step_nm")
    # Window and gas names are checked against the recipe by `check_input_names`.
    steps = subtable(table,"window_grid_step_nm","oco")
    window_steps = Dict{String,Float64}(k => checked_grid_spacing(v,"oco.window_grid_step_nm.$k") for (k,v) in steps)
    ranges = Dict{String,UnitRange{Int}}()
    for (win, bounds) in subtable(table,"pixel_ranges","oco")
        ranges[win] = detector_range(bounds,"oco.pixel_ranges.$win")
    end
    vmr = Dict{String,NativeGasInput}("O2"=>NATIVE_OXYGEN_INPUT)
    ids = Set{String}()
    for (name,value) in subtable(table,"gas_vmr","oco")
        gas = gas_id(name)
        gas in ids && throw(ArgumentError("duplicate oco.gas_vmr binding for $gas"))
        push!(ids,gas)
        vmr[gas] = parse_native_gas_input(gas,value,abspath(directory))
    end
    footprints = native_indices(table,"footprints")
    pixels,map_path,map_hash = detector_pixel_map(get(table,"detector_pixel_map",nothing),directory,recipe,ranges,footprints)
    predecessor = optional_text(table,"continue_from","oco")
    input = OCOInput(; l1b=path("l1b"), met=path("met"), frames=native_indices(table,"frames"), footprints, grid_step_nm=step,
        pixel_ranges=ranges, gas_vmr=vmr, detector_pixels=pixels, detector_pixel_map_path=map_path,
        detector_pixel_map_sha256=map_hash,
        detector_quality=choice(DETECTOR_QUALITIES,get(table,"detector_quality","strict"),"oco.detector_quality"),
        geometry=choice(OCO_GEOMETRIES,get(table,"geometry","plane_parallel"),"oco.geometry"),
        atmosphere=choice(OCO_ATMOSPHERES,get(table,"atmosphere","hydrostatic"),"oco.atmosphere"),
        workers=get(table,"workers",nothing), window_grid_step_nm=window_steps,
        continue_from=isnothing(predecessor) ? nothing : normpath(joinpath(directory,predecessor)),
        excluded_detector_pixels=excluded_detector_pixels(subtable(table,"excluded_detector_pixels","oco")))
    return check_input_names(recipe,input)
end

"""
    check_input_names(models, input)

The one model-dependent check of an input's names, called by run files, by
every `Run` constructor and by `prepare`: every window named by a native OCO
input's `pixel_ranges`, detector pixel map and `window_grid_step_nm`, and every
gas of its `gas_vmr`, belongs to one of the `models` the input serves. Scene
files carry their own windows. Returns `input`.
"""
check_input_names(models::Tuple,input) = input
check_input_names(model,input) = check_input_names((model,),input)
function check_input_names(models::Tuple,input::OCOInput)
    windows = [w.id for model in models for w in model.windows]
    for (key,named) in (("pixel_ranges",keys(input.pixel_ranges)),("detector_pixel_map",keys(input.detector_pixels)),
                        ("window_grid_step_nm",keys(input.window_grid_step_nm)))
        unknown = sort!(collect(setdiff(named,windows)))
        isempty(unknown) || throw(ArgumentError("oco.$key names a window outside this model: $(join(unknown,", "))"))
    end
    # O₂ and H₂O have defaults, so a misspelled entry would silently leave the default in use.
    gases = reduce(union,map(native_gases,models))
    unknown = sort!(collect(setdiff(keys(input.gas_vmr),gases)))
    isempty(unknown) || throw(ArgumentError("oco.gas_vmr names $(join(unknown,", ")), which this model does not use; " *
                                            "its gases are $(join(sort!(gases),", "))"))
    return input
end
"""The gases whose mole fraction a native input may give a model: its absorbers, their parent molecules and the defaults."""
function native_gases(model)
    gases = union(recipe_gases(model),NATIVE_DEFAULT_GASES)
    return union(gases,[gas_id(isotope_for_id(gas).gas) for gas in gases if !isnothing(isotope_for_id(gas))])
end
"""The part of an input shared by several models that names windows and gases of `model`."""
function own_input(model,input::OCOInput)
    windows, gases = [w.id for w in model.windows], native_gases(model)
    own(entries,names) = filter(entry -> first(entry) in names,entries)
    return OCOInput(input; pixel_ranges=own(input.pixel_ranges,windows),detector_pixels=own(input.detector_pixels,windows),
                    window_grid_step_nm=own(input.window_grid_step_nm,windows),gas_vmr=own(input.gas_vmr,gases))
end

const RUN_KEYS = ("run_version", "recipe", "scene", "oco", "output", "backend", "precision", "fire", "layer_optics",
                  "sounding_batch_size", "float32_table_nodes", "product", "detect_potassium_emission", "potassium_quick")

"""Read a run file. Paths are relative to the TOML containing the path. An error names the file it is in."""
function read_run(path)
    file = abspath(path)
    isfile(file) || throw(ArgumentError("the run file $file does not exist"))
    table, recipe_path = reading_toml(file) do
        t = fields(parsefile(file),RUN_KEYS,"run")
        get(t, "run_version", nothing) === 1 || throw(ArgumentError("expected run_version = 1"))
        xor(haskey(t,"scene"),haskey(t,"oco")) || throw(ArgumentError("supply exactly one of scene or [oco]"))
        t, run_file_path(t,"recipe",dirname(file))
    end
    recipe = read_recipe(recipe_path)
    return reading_toml(() -> build_run(table,dirname(file),recipe,recipe_path),file)
end

run_file_path(table, key, directory) = normpath(joinpath(directory,required_text(table,key,"run")))

function build_run(table, directory, recipe, recipe_path)
    backend = choice(BACKENDS, get(table, "backend", "cpu"), "run.backend")
    precision = choice(PRECISIONS, get(table, "precision", "Float64"), "run.precision")
    layer_optics = choice(LAYER_OPTICS, get(table,"layer_optics","full_layers"),"run.layer_optics")
    input = haskey(table,"oco") ? oco_input(table["oco"],directory,recipe) : run_file_path(table,"scene",directory)
    ids = haskey(table,"fire") ? fire_ids(table["fire"]) : Set{Int64}()
    batch = checked_sounding_batch_size(get(table,"sounding_batch_size",default_sounding_batch_size(backend)))
    nodes = choice(FLOAT32_TABLE_NODE_POLICIES, get(table,"float32_table_nodes","warn"),"run.float32_table_nodes")
    product = product_output(get(table,"product",Dict{String,Any}()))
    return Run(recipe, recipe_path, input, run_file_path(table,"output",directory), backend, precision, ids, layer_optics, batch, nodes,
               product, emission_screen(table))
end

"""
    emission_screen(run_table) -> EmissionScreen

The residual screen a run TOML selects. `detect_potassium_emission = true`
selects the quick K I D1 screen; an optional `[potassium_quick]` table
overrides single parameters of `src/parameters/potassium.toml`
(see `PotassiumScreenParameters`). The table without the switch is an error,
so a run never carries parameters of a screen it does not evaluate.
"""
function emission_screen(table)
    enabled = get(table, "detect_potassium_emission", false)
    enabled isa Bool || throw(ArgumentError("detect_potassium_emission must be a boolean"))
    overrides = get(table, "potassium_quick", nothing)
    return emission_screen(Val(enabled), overrides)
end
# The TOML switch is a Bool; `Val` turns it into a type here, at the file
# boundary, so the four combinations of switch and table are four methods.
emission_screen(::Val{false}, ::Nothing) = NoEmissionScreen()
emission_screen(::Val{false}, overrides) =
    throw(ArgumentError("[potassium_quick] requires detect_potassium_emission = true"))
emission_screen(::Val{true}, ::Nothing) = PotassiumResidualScreen()
function emission_screen(::Val{true}, overrides)
    overrides isa AbstractDict || throw(ArgumentError("potassium_quick must be a table"))
    return PotassiumResidualScreen(potassium_screen_parameters(overrides, "run.potassium_quick"))
end
