# The names a scene window may hold (docs/scene.md) and their check: a dataset under any
# other name would be ignored, and a default used in place of a misspelled input.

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

"""Whether `id` names a gas of the recipe or any HITRAN molecule: a scene may serve several recipes."""
function names_gas(id,recipe)
    id in recipe_gases(recipe) && return true
    try
        gas_id(Gas(first(split(id,':'))))
        return true
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
end

"""
    check_scene_datasets(window_data, window, recipe)

Refuse a scene window with a dataset that no part of `recipe` can read, and
list the valid names closest to it.
"""
function check_scene_datasets(g,window,recipe)
    components = (recipe.radiative_transfer,recipe.solar,window.instrument,values(recipe.spectroscopy)...,
                  (state.prior for state in recipe.states)...)
    own = (SCENE_WINDOW_DATASETS...,(name for c in components for name in scene_datasets(c))...)
    recorded = (name for (name,computed) in SCENE_RECORDED_DATASETS if haskey(g,computed))
    states = [s.id for s in recipe.states]
    for name in window_datasets(g)
        (name in own || name in recorded) && continue
        group = first(split(name,'/'))
        item = chopprefix(name,"$group/")
        group in SCENE_GAS_GROUPS && names_gas(item,recipe) && continue
        group in SCENE_STATE_GROUPS && item in states && continue
        valid = [own...;["$group/$gas" for group in SCENE_GAS_GROUPS for gas in recipe_gases(recipe)];
                 ["$group/$id" for group in SCENE_STATE_GROUPS for id in states]]
        throw(ArgumentError("the scene window $(window.id) has an unknown dataset $name$(closest_names(name,valid)) " *
                            "(docs/scene.md lists them all)"))
    end
    return nothing
end
