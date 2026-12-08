"""
    RetrievalModel(components; spectroscopy=(;), solar=PreparedSolar(), algorithm, detection=(;), radiative_transfer=NonScattering())

Assemble a retrieval from windows, scalar states and gas profiles. Include
`ColumnRatio` and `IDPCloudScreen` components to derive cross-window products.
Windows run in declaration order. Each window lists its states in fit order.
Use the same state ID in two windows for a joint fit with one prior.

Named spectroscopy entries bind species to their providers. The default solver
is safeguarded Gauss–Newton with 20 iterations and a tolerance of 1e-4.
`read_recipe` returns the same model type.
"""
const RetrievalModel = Recipe

function Recipe(components::Union{Tuple,AbstractVector}; spectroscopy=(;), solar::SolarSource=PreparedSolar(),
                algorithm=OE.SafeguardedGaussNewton(tol=1e-4), detection=(;),
                radiative_transfer::AbstractRadiativeTransfer=NonScattering())
    parts = Tuple(components)
    all(c -> c isa Union{Window,State,GasProfile,ColumnRatio,IDPCloudScreen},parts) || throw(ArgumentError("unknown retrieval model component"))
    windows = filter(c -> c isa Window,parts)
    states = Tuple(s for part in parts for s in component_states(part))
    ratios = ColumnRatio[c for c in parts if c isa ColumnRatio]
    screens = filter(c -> c isa IDPCloudScreen,parts)
    length(screens) <= 1 || throw(ArgumentError("a model accepts at most one cloud screen"))
    return assemble_model(windows,states,algorithm,model_bindings(SpectroscopyBinding,spectroscopy; identifier=gas_id),
                          solar,model_bindings(PotassiumDetection,detection),nothing,radiative_transfer,ratios,isempty(screens) ? nothing : only(screens))
end

function model_bindings(::Type{T}, entries; identifier=String) where T
    result = Dict{String,T}()
    for (name, value) in pairs(entries)
        id = identifier(name)
        haskey(result,id) && throw(ArgumentError("duplicate binding for $id"))
        value isa T || throw(ArgumentError("$id needs a $T provider or configuration"))
        result[id] = value
    end
    return result
end

# Both Julia and TOML arrive here with physical components already constructed.
function assemble_model(windows,states,algorithm,providers,solar,detection,snapshot,radiative_transfer,ratios=ColumnRatio[],cloud=nothing)
    isempty(windows) && throw(ArgumentError("a model needs at least one spectral window"))
    allunique(w -> w.id,windows) || throw(ArgumentError("duplicate window ID"))
    all(w -> !(w.id in ("",".","..")) && !occursin('/',w.id),windows) ||
        throw(ArgumentError("window IDs must be nonempty HDF5 group names without slashes"))
    groups = connected_windows(windows)
    allunique(g -> join((windows[i].id for i in g),"+"),groups) ||
        throw(ArgumentError("joint window names collide in the output"))
    allunique(s -> s.id,states) || throw(ArgumentError("duplicate state ID"))
    foreach(validate_state_options,states)
    validate_profile_groups(windows,groups,states)
    ids = unique(id for w in windows for id in w.states)
    by_id = Dict(s.id=>s for s in states)
    mismatch = symdiff(Set(ids),Set(keys(by_id)))
    isempty(mismatch) || throw(ArgumentError("windows.states and declared states differ: $mismatch"))
    algorithm isa Union{OE.SafeguardedGaussNewton,OE.GaussNewton} ||
        throw(ArgumentError("unsupported retrieval algorithm $(typeof(algorithm))"))
    algorithm.max_iter > 0 && isfinite(algorithm.tol) && algorithm.tol > 0 ||
        throw(ArgumentError("solver iterations and tolerance must be positive"))
    if algorithm isa OE.SafeguardedGaussNewton
        0 < algorithm.step_reduction < 1 && algorithm.max_backtracks >= 0 &&
            isfinite(algorithm.cost_tolerance) && algorithm.cost_tolerance >= 0 ||
            throw(ArgumentError("invalid Gauss–Newton backtracking settings"))
    end
    recipe = Recipe(windows,Tuple(by_id[id] for id in ids),algorithm,providers,solar,detection,snapshot,radiative_transfer,ratios,cloud)
    validate_column_products(recipe)
    species = Set{String}(s.species for s in states if s.kind isa GasProfileState)
    issubset(keys(detection), (w.id for w in windows)) || throw(ArgumentError("unknown potassium detection window"))
    for w in windows
        active = window_states(recipe,w)
        validate_window_states(w,active)
        check_transport(radiative_transfer,w,detection)
        if any(s -> effective_oxygen_path(s.kind),active)
            radiative_transfer isa NonScattering ||
                throw(ArgumentError("$(w.id) effective O₂ path pressure requires non-scattering transport"))
            get(providers,"O2",nothing) isa Union{AbscoTable,AA.AbscoLUT} ||
                throw(ArgumentError("$(w.id) effective O₂ path pressure requires dry O₂ ABSCO spectroscopy"))
        end
        union!(species,w.fixed_gases)
        if haskey(detection,w.id)
            validate_detection(detection[w.id])
            widths = filter(s -> s.kind isa PotassiumWidth,active)
            length(widths)==1 || throw(ArgumentError("potassium detection in $(w.id) requires a potassium_width state"))
            width = only(widths)
            count(other->width.id in other.states,windows)==1 ||
                throw(ArgumentError("a screened potassium_width state must belong to a single window"))
            all(x->width.lower<=x<=width.upper,detection[w.id].lorentz_hwhm_pm) ||
                throw(ArgumentError("detection template half-widths must fall within the width state bounds"))
        end
    end
    issubset(keys(providers),species) || throw(ArgumentError("spectroscopy contains an unused species"))
    for (id,provider) in providers
        check_spectroscopy_provider(id,provider)
    end
    return recipe
end

"""
    Run(model; scene, output, backend=CPU(), precision=Float64, fire_sounding_ids=(),
        layer_optics=FullLayerOptics())

Bind a model to a prepared HDF5 scene or native OCO input and an output file.
Pass the result to `run_retrieval`. For in-memory spectra, use `prepare` and
`retrieve` directly.
`ArchivedAbscoSubcolumnOptics()` selects device-side subcolumn accumulation
for compatible native OCO windows. Other windows use `FullLayerOptics()`.
"""
function Run(model::Recipe; scene::Union{AbstractString,OCOInput}, output::AbstractString,
             backend::Union{CPU,NVIDIA}=CPU(), precision=Float64, fire_sounding_ids=(),
             layer_optics::AbstractLayerOptics=FullLayerOptics())
    precision in (Float32,Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
    ids = checked_fire_ids(collect(fire_sounding_ids))
    input = scene isa AbstractString ? abspath(scene) : scene
    if input isa OCOInput
        windows = Set(w.id for w in model.windows)
        issubset(keys(input.pixel_ranges),windows) && issubset(keys(input.detector_pixels),windows) ||
            throw(ArgumentError("OCO detector selection refers to a window outside this model"))
    end
    path = isnothing(model.snapshot) ? nothing : model.snapshot.path
    return Run(model,path,input,abspath(output),backend,precision,ids,layer_optics)
end
