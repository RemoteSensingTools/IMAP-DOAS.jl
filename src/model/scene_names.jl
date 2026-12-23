# The names a scene window may hold (docs/scene.md) and their check (`SceneNames`): a dataset
# under any other name would be ignored, and a default used in place of a misspelled input.

"""Datasets of a scene window that have a name of their own."""
const SCENE_WINDOW_DATASETS = ("wavelength_nm", "detector_nm", "detector_pixel", "fixed_detector_pixels", "detector_flag",
    "detector_usable", "native_band", "response", "ils_delta_nm", "ils_response", "radiance", "radiance_scale_photons",
    "noise_sigma", "noise_sigma_nominal", "spike_eof_score", "solar", "solar_wavelength_nm", "absorption_wavelength_nm",
    "pressure_hpa", "pressure_edges_hpa", "surface_pressure_hpa", "oco_full_level_pressure_hpa", "temperature_k",
    "dry_air_column", "oco_atmosphere", "incident_airmass", "viewing_airmass", "telluric_doppler_factor",
    "solar_doppler_factor", "spacecraft_los_velocity_m_s", "solar_relative_velocity_m_s", "sif_shape", "sif_reference_nm",
    "h2o_anchor_kg_m2")
"""Groups of a scene window with one dataset per gas, such as `prior_vmr/O2`."""
const SCENE_GAS_GROUPS = ("optical_depth", "optical_depth_quadratic", "cross_section_cm2", "prior_vmr", "prior_vmr_origin",
    "broadener_vmr")
"""Groups of a scene window with one dataset per state of the recipe, such as `prior_mean/shift`."""
const SCENE_STATE_GROUPS = ("prior_mean", "prior_sigma", "prior_upper")
"""
Datasets that the scene builders of the OCO-2 and GOSAT examples store for the
record, with the dataset computed from each: the velocities (m/s) behind the
Doppler factors and the detector numbers in ACOS order. They are not read;
without the computed dataset they are unknown names.
"""
const SCENE_RECORDED_DATASETS = ("solar_relative_velocity_mps" => "solar_doppler_factor",
                                 "sounding_relative_velocity_mps" => "telluric_doppler_factor",
                                 "acos_detector_pixel" => "detector_pixel")

"""
    scene_datasets(component) -> names

Names of the window datasets a model component reads besides the standard ones
of docs/scene.md. A custom transport, solar source, instrument response,
spectroscopy or prior provider that reads its own datasets adds a method; any
other name in a scene window is an error.
"""
scene_datasets(component) = ()
scene_datasets(source::SceneField) = (source.path,)
scene_datasets(source::PhysicalEstimate) = scene_datasets(source.provider)
scene_datasets(prior::GaussianPrior) = (scene_datasets(prior.center)...,scene_datasets(prior.uncertainty)...)
scene_datasets(prior::Uninformative) = scene_datasets(prior.initial)

# Dataset paths of a window. In-memory windows are flat dictionaries of paths.
window_datasets(g::AbstractDict) = collect(String,keys(g))
function window_datasets(g::Group)
    names = String[]
    for key in keys(g)
        node = g[key]
        try
            append!(names,window_datasets(key,node))
        finally
            close(node)
        end
    end
    return names
end
window_datasets(key,node) = [key]
# A sparse response is one group of arrays, read whole.
window_datasets(key,node::Group) = key == "response" ? [key] : string.(key,"/",window_datasets(node))

"""
    SceneNames(recipes)

The names a window of a scene may hold when the scene serves `recipes`: the
datasets they read by name, and the gases and states that name datasets of the
gas and state groups. Prior datasets of other states are reported once each.
"""
struct SceneNames
    datasets::Set{String}
    gases::Vector{String}
    states::Vector{String}
    reported::Set{String}
end
function SceneNames(recipes)
    datasets = Set{String}(SCENE_WINDOW_DATASETS)
    for r in recipes, component in (r.radiative_transfer,r.solar,(w.instrument for w in r.windows)...,
                                    values(r.spectroscopy)...,(s.prior for s in r.states)...)
        union!(datasets,scene_datasets(component))
    end
    return SceneNames(datasets,reduce(union,map(recipe_gases,recipes)),unique(s.id for r in recipes for s in r.states),Set{String}())
end

"""Whether `id` names a gas of the recipes or any HITRAN molecule."""
function names_gas(id,names)
    id in names.gases && return true
    try
        gas_id(Gas(first(split(id,':'))))
        return true
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
end

"""
    check_scene_datasets(window_data, window, names::SceneNames)

Refuse a scene window with a dataset that no recipe of the scene can read, and
list the valid names closest to it. A prior dataset of a state that no recipe
has is a warning instead: the scene may serve another recipe, but a misspelled
state would leave the recipe's own prior in use.
"""
function check_scene_datasets(g,window,names)
    for name in window_datasets(g)
        name in names.datasets && continue
        any(((recorded,computed),) -> name == recorded && haskey(g,computed),SCENE_RECORDED_DATASETS) && continue
        group, item = occursin('/',name) ? split(name,'/';limit=2) : (name,"")
        group in SCENE_GAS_GROUPS && names_gas(item,names) && continue
        if group in SCENE_STATE_GROUPS && !isempty(item)
            item in names.states || warn_unread_prior(name,item,window,names)
            continue
        end
        valid = [collect(names.datasets);["$group/$gas" for group in SCENE_GAS_GROUPS for gas in names.gases];
                 ["$group/$id" for group in SCENE_STATE_GROUPS for id in names.states]]
        throw(ArgumentError("the scene window $(window.id) has an unknown dataset $name$(closest_names(name,valid)) " *
                            "(docs/scene.md lists them all)"))
    end
    return nothing
end
function warn_unread_prior(name,state,window,names)
    name in names.reported && return nothing
    push!(names.reported,name)
    @warn "the scene window $(window.id) has $name, which is not read: the recipe has no state $state. " *
          "Its states are $(join(names.states,", "))"
    return nothing
end
