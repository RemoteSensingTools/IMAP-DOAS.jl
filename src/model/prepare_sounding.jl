# One sounding's windows prepared together (`read_sounding_windows`): connected windows,
# fire-conditional K I models and the shared sources.

function connected_windows(windows)
    groups = Vector{Vector{Int}}()
    for (i,w) in pairs(windows)
        linked = findall(group->any(k->!isdisjoint(w.states,windows[k].states),group),groups)
        merged = reduce(vcat,groups[linked];init=Int[])
        deleteat!(groups,linked)
        push!(groups,sort!(push!(merged,i)))
    end
    sort!(groups;by=first)
end
function scene_window(w, is_fire)
    emission = is_fire ? NoEmission() : w.emission
    potassium = !is_fire && !isnothing(w.potassium) && w.potassium.fire_only ? nothing : w.potassium
    return with_fields(w;emission,potassium)
end

# Switch emission columns without recomputing spectroscopy, ILS or observation weights.
emission_state_enabled(s,emission,fit_width) =
    (fit_width || !(s.kind isa PotassiumWidth)) && (fits_emission(emission) || !(s.kind isa RelativeSIF))

default_width(::Nothing) = Val(false)
default_width(::PotassiumLine) = Val(true)
function select_potassium_model(data,window,emission,line; fit_width=default_width(line))
    # A Boolean keyword is supported for callers that choose the width explicitly.
    width = fit_width isa Val ? fit_width : fit_width ? Val(true) : Val(false)
    return select_potassium_model(data,window,emission,line,width)
end

function select_potassium_model(data,window,emission,line,::Val{FitWidth}) where FitWidth
    keep_state(s) = emission_state_enabled(s,emission,FitWidth)
    states = filter(keep_state,data.states)
    same_states = length(states) == length(data.states)
    if same_states && data.window.emission === emission && data.window.potassium === line
        return data
    end
    ids = same_states ? window.states : String[s.id for s in states]
    active = with_fields(window;emission,states=ids,potassium=line)
    coefficients = same_states ? data.coefficients : select_state_columns(data.coefficients,findall(keep_state,data.states))
    fixed = selected_fixed(data.fixed,coefficients)
    return (; data..., window=active, states, fixed, coefficients)
end
function read_sounding_windows(windows,r,T,frame,footprint,sources; sounding_id, is_fire, quality_flag)
    # `sources` come from `prepare_sources(r, …)`, which resolved the states of
    # each window of `r` once per run; every scene carries the recipe's
    # fingerprint, which retrieval checks against its recipe (`check_prepared_with`).
    data = map(r.windows,sources.window_states,windows) do w, states, input
        check_transport(r.radiative_transfer,w,r.detection)
        active = scene_window(w,is_fire)
        screened = haskey(r.detection,w.id)
        # Keep the line-ready optics for the screen, even on unclassified soundings.
        input_window = screened ? w : active
        raw = read_window(input,input_window,states,T,sources;frame,footprint,sounding_id,is_fire)
        full = (; raw..., sif_requested=fits_emission(w.emission), recipe_fingerprint=sources.recipe_fingerprint)
        normal = select_potassium_model(full,w,active.emission,active.potassium)
        screened ? (; normal..., potassium_template=full) : normal
    end
    groups = map(connected_windows([d.window for d in data])) do ix
        Tuple(data[i] for i in ix)
    end
    SpectralScene(PreparedWindowGroups(groups,T),frame,footprint,Int64(sounding_id),UInt64(quality_flag),:ready,is_fire)
end

"""
    PreparationScratch()

Scratch vectors of one scene-preparation task, reused from sounding to
sounding: the ABSCO corner accumulation of batched layer sums
(`AA.AbscoCornerWorkspace`), the wavenumbers (cm⁻¹) of an absorption grid
and the nodes (nm) of a computed solar grid. A prepared scene keeps none of
these vectors. `grids` holds the read-only grids that the task's scenes share
and keep references to (`SharedGrids`). The sources of `prepare_sources` hold `scratch = nothing`,
because concurrent tasks may share them, and each use then allocates its own
vector; `preparation_slots` gives each worker its own scratch.
"""
struct PreparationScratch
    corners::AA.AbscoCornerWorkspace
    wavenumbers_cm1::Vector{Float64}
    solar_grid_nm::Vector{Float64}
    grids::SharedGrids
end
PreparationScratch() = PreparationScratch(AA.AbscoCornerWorkspace(),Float64[],Float64[],SharedGrids())

corner_workspace(::Nothing) = nothing
corner_workspace(scratch::PreparationScratch) = scratch.corners
"""Wavenumbers (cm⁻¹) of the absorption grid `wavelength_nm`, valid until the scratch is used again."""
absorption_wavenumbers(::Nothing,wavelength_nm) = nm_to_cm1.(wavelength_nm)
absorption_wavenumbers(scratch::PreparationScratch,wavelength_nm) =
    resize!(scratch.wavenumbers_cm1,length(wavelength_nm)) .= nm_to_cm1.(wavelength_nm)
centered_wavelength(scratch::PreparationScratch,g,λ,center_nm,::Type{T}) where T =
    centered_fine_grid(wavelength_grid_sharing(g),scratch.grids,λ,center_nm,T)
unit_shape(scratch::PreparationScratch,n,::Type{T}) where T =
    get!(() -> scene_vector(T,UnitShapeSamples(n)),scratch.grids.units,(n,T))::Vector{T}
"""The nodes of `grid` (nm) as a vector, valid until the scratch is used again."""
solar_grid_nodes(::Nothing,grid) = collect(grid)
solar_grid_nodes(scratch::PreparationScratch,grid) = copyto!(resize!(scratch.solar_grid_nm,length(grid)),grid)

function prepare_sources(recipe, spectroscopy, backend; measure=unmeasured,native=false,layer_optics=FullLayerOptics(),
                         precision=nothing,float32_table_nodes=WarnTableNodes(),shared_with=())
    providers = prepare_spectroscopy(spectroscopy, backend; native)
    check_table_nodes(float32_table_nodes,providers,precision,layer_optics)
    # The states of each recipe window, resolved once per run (`window_states`).
    states = map(w -> window_states(recipe,w),recipe.windows)
    check_line_coverage(recipe,states,Dict(gas_id(name)=>source for (name,source) in pairs(spectroscopy)),providers)
    return (; spectroscopy=providers, solar=prepare_solar(recipe.solar), recipe.radiative_transfer, backend, measure,
              window_states=states, scratch=nothing,
              layer_optics, layer_nodes=layer_node_cache(), interpolant=recipe.spectral_interpolant,
              absco_interpolation=recipe.absco_interpolation, recipe_fingerprint=prepared_fingerprint(recipe),
              scene_names=SceneNames((recipe,shared_with...)))
end

native_layer_optics(run) = FullLayerOptics()
native_layer_optics(run::Run) = native_layer_optics(run.layer_optics,run.recipe,effective_sounding_batch_size(run))
native_layer_optics(optics,recipe,batch) = native_layer_optics(optics,recipe)
native_layer_optics(optics::FullLayerOptics,recipe) = optics
native_layer_optics(optics::ArchivedAbscoSubcolumnOptics,recipe) =
    any(s -> s.sequence isa PreviousAccepted,recipe.states) ? FullLayerOptics() : optics
# Batched sums need a stacked solve; one sounding at a time keeps host layers.
native_layer_optics(optics::BatchedLayerOptics,recipe) = FullLayerOptics()
native_layer_optics(optics::BatchedLayerOptics,recipe,batch) = batch > 1 ? optics : FullLayerOptics()
"""
Prepare in-memory instrument data. Keys are window IDs, values map scene dataset paths to arrays. A
dataset that `r` cannot read is an error, unless one of the recipes `shared_with` reads it.
"""
function prepare(r::Recipe, windows::AbstractDict; precision=Float64, frame=0, footprint=0,
                 backend=CPU(), spectroscopy=r.spectroscopy, sounding_id=0, is_fire::Bool=false,
                 layer_optics::AbstractLayerOptics=FullLayerOptics(), shared_with=())
    node = Dict("windows/$id"=>data for (id,data) in pairs(windows))
    sources = prepare_sources(r,spectroscopy,backend;layer_optics,shared_with)
    scene = read_sounding(node,r,precision,frame,footprint,sources;sounding_id,is_fire)
    # A deferred effective O₂ slab is checked here, as host preparation checks it.
    only(negative_virtual_layers([scene],backend)) && throw(NEGATIVE_EFFECTIVE_OXYGEN)
    return scene
end
