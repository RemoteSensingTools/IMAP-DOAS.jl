# The sounding-HDF5 product (`SoundingGroupsHDF5`): one group per sounding and fit
# group with state, covariance, averaging kernel, spectra and derived products.

function write_result(g::Group,fit)
    g["state"] = fit.product_state
    for key in (:units,:names,:covariance,:averaging_kernel,:modeled,:residual,:chi2,:dof,:newton_decrement,:iterations,:detector_nm,:window_channel_count,:nonlinear_prior_mean,:nonlinear_prior_sigma,:nonlinear_initial,
                :kinds,:state_window,:prior_mean,:prior_sigma,:posterior_sigma)
        g[string(key)] = getproperty(fit,key)
    end
    # The fitted continuum at each window's reference, without and with SIF, in
    # window order; units and conventions are file attributes (PRODUCT_CONVENTIONS).
    for (label,terms) in (("no_sif",:no_sif),("with_sif",:with_sif)),
            key in (:radiance,:radiance_sigma,:normalized,:normalized_sigma)
        g["continuum_$(label)_$(key)"] = [getproperty(getproperty(c,terms),key) for c in fit.continuum]
    end
    g["continuum_wavelength_nm"] = [c.no_sif.wavelength_nm for c in fit.continuum]
    for product in fit.sif_products
        path = "sif_products/" * product.window * "/"
        g[path * "requested"] = UInt8(product.requested)
        g[path * "usable"] = UInt8(product.usable)
        g[path * "reason"] = String(product.reason)
        g[path * "amplitude"] = product.amplitude
        g[path * "sigma"] = product.sigma
        if hasproperty(product,:relative_amplitude)
            for key in (:relative_amplitude,:relative_sigma,:sigma_legacy,:continuum,:reference_pixel)
                g[path * string(key)] = getproperty(product,key)
            end
        end
    end
    if hasproperty(fit,:fit_residual)
        for key in (:fit_residual,:fit_noise_sigma,:chi2_nminus1)
            g[string(key)] = getproperty(fit,key)
        end
    end
    g["mask"] = UInt8.(fit.mask)
    # Each nonlinear state's position in its interval (`StateBound`), in the
    # order of the nonlinear states; meanings and margin are file attributes.
    g["nonlinear_at_bound"] = fit.nonlinear_at_bound
    # The recipe's fit-acceptance decision; downstream products use only accepted fits.
    g["accepted"] = UInt8(fit.accepted)
    attributes(g)["status"] = String(fit.status)
    attributes(g)["stop_criterion"] = String(fit.stop_criterion)
    attributes(g)["previous_frame_prior"] = Int(fit.used_previous)
    if hasproperty(fit,:potassium_screen)
        attributes(g)["potassium_candidate"] = UInt8(fit.potassium_candidate)
        attributes(g)["potassium_ambiguous"] = UInt8(fit.potassium_ambiguous)
        for (window,probe) in fit.potassium_screen, key in propertynames(probe)
            value = getproperty(probe,key)
            g["potassium_screen/$window/$key"] = value isa Symbol ? String(value) : value
        end
    end
    for (window,product) in fit.potassium_products, key in propertynames(product)
        value = getproperty(product,key)
        g["potassium_products/$window/$key"] = value isa Bool ? UInt8(value) : value
    end
    for (id,product) in fit.columns, key in propertynames(product)
        key === :vertical_column_gradient && continue
        g["columns/$id/$key"] = getproperty(product,key)
    end
end
function write_sounding(parent::Group, scene::SpectralScene, results; prior_sources=nothing, recipe=nothing,
                        products=isnothing(recipe) ? nothing : sounding_products(recipe,scene,results))
    meta = attributes(parent)
    meta["frame"],meta["footprint"] = scene.frame,scene.footprint
    meta["sounding_id"],meta["quality_flag"] = scene.sounding_id,scene.quality_flag
    meta["status"] = String(scene.status)
    meta["is_fire"] = UInt8(scene.is_fire)
    if any(hasproperty(fit,:potassium_screen) for group in results for fit in group.fits)
        meta["potassium_candidate"] = UInt8(any(fit.potassium_candidate for group in results for fit in group.fits))
        meta["potassium_ambiguous"] = UInt8(any(fit.potassium_ambiguous for group in results for fit in group.fits))
    end
    # Fire screening can split a configured group when it drops a shared emission state.
    if length(results) > 1 && any(g -> any(id -> occursin('+',id),g.windows),results)
        allunique(g -> join(g.windows,"+"),results) || throw(ArgumentError("joint window names collide in the output"))
    end
    isnothing(recipe) || write_column_products(parent,recipe,products)
    for (windows,group) in zip(scene.groups,results), (j,fit) in pairs(group.fits)
        g = create_group(parent,string(join(group.windows::Vector{String},"+"),"/",j))
        try
            a = attributes(g)
            a["frame"],a["footprint"],a["sounding_id"] = scene.frame,scene.footprint,scene.sounding_id
            a["is_fire"] = UInt8(scene.is_fire)
            write_result(g,fit)
            write_fit_continuum(g,windows)
            isnothing(prior_sources) || write_prior_trace(g,fit.prior_trace,prior_sources)
            g["polynomial_basis"] = [basis_name(w.window.polynomial.basis) for w in windows]
            g["polynomial_degree"] = [w.window.degree for w in windows]
            g["fit_space"] = [fit_space_name(w.window.fit_space) for w in windows]
            if any(w -> any(s -> effective_oxygen_path(s.kind),w.states),windows)
                write_effective_oxygen_pressure(g,windows,fit)
            end
            if all(w->!isempty(w.pixel),windows)
                g["native_band"] = [w.native_band for w in windows]
                g["detector_pixel"] = reduce(vcat,(w.pixel for w in windows))
                if all(w -> length(w.flag) == length(w.pixel), windows)
                    g["detector_flag"] = reduce(vcat,(w.flag for w in windows))
                end
                g["radiance_scale_photons"] = [w.radiance_scale for w in windows]
                g["surface_pressure_hpa"] = [w.surface_pressure_hpa for w in windows]
                g["h2o_anchor_kg_m2"] = [w.h2o_anchor_kg_m2 for w in windows]
                g["radiance"] = reduce(vcat,(w.y[:,j] for w in windows))
                g["noise_sigma"] = reduce(vcat,(w.noise[:,j] for w in windows))
                a["spike_eof_score_available"] = UInt8[!isnothing(w.spike) && w.spike.available for w in windows]
                if any(w -> !isnothing(w.spike),windows)
                    for (key,field) in (("spike_eof_score",:score),("noise_sigma_nominal",:nominal),
                                        ("detector_usable",:usable),("spike_eof_triggered",:triggered),
                                        ("spike_eof_inflated",:inflated),("spike_eof_protected_nominal",:retained))
                        numeric = field in (:score,:nominal)
                        parts = map(windows) do w
                            if isnothing(w.spike)
                                return numeric ? fill(NaN,length(w.pixel)) : fill(UInt8(0),length(w.pixel))
                            end
                            values = getproperty(w.spike,field)[:,j]
                            return numeric ? values : UInt8.(values)
                        end
                        g[key] = reduce(vcat,parts)
                    end
                    a["spike_eof_triggered_count"] = sum(isnothing(w.spike) ? 0 : count(w.spike.triggered[:,j]) for w in windows)
                    a["spike_eof_protected_triggered_count"] = sum(isnothing(w.spike) ? 0 :
                        count(w.spike.triggered[:,j] .& w.spike.protected) for w in windows)
                    a["spike_eof_protected_nominal_count"] = sum(isnothing(w.spike) ? 0 : count(w.spike.retained[:,j]) for w in windows)
                    g["spike_eof_protected"] = reduce(vcat,(isnothing(w.spike) ? zeros(UInt8,length(w.pixel)) :
                                                           UInt8.(w.spike.protected) for w in windows))
                end
            end
        finally
            close(g)
        end
    end
end

function write_effective_oxygen_pressure(g,windows,fit)
    effective = [findfirst(s -> effective_oxygen_path(s.kind),w.states) for w in windows]
    g["reflector_pressure_policy"] = [isnothing(i) ? "" : "effective_oxygen_path" for i in effective]
    physical_emission = [!isnothing(w.surface_optical_depth) for w in windows]
    if any(physical_emission)
        g["effective_oxygen_surface_emission_path"] = [physical ? "physical_met" : "" for physical in physical_emission]
    end
    g["effective_oxygen_pressure_upper_hpa"] =
        [isnothing(i) ? NaN : w.priors[w.states[i].id].upper for (w,i) in zip(windows,effective)]
    pressure = [isnothing(i) ? NaN : fit.state[findfirst(==(w.states[i].id),fit.names)]
                for (w,i) in zip(windows,effective)]
    g["effective_oxygen_pressure_hpa"] = pressure
    g["effective_oxygen_excess_pressure_hpa"] =
        [max(0,p-w.surface_pressure_hpa) for (w,p) in zip(windows,pressure)]
end

# The quick K I screen of one sounding under `potassium_quick`; nothing without a screen.
write_potassium_screen(parent,::Nothing) = nothing
function write_potassium_screen(parent,probe::QuickPotassiumResult)
    parent["potassium_quick/status"] = status_label(probe.status)
    for key in (:snr, :area, :area_sigma, :lorentz_hwhm_pm, :core_pixels)
        parent["potassium_quick/$key"] = getproperty(probe,key)
    end
    write_emission_flag(parent,emission_flag(probe.status))
    return nothing
end
# An undecided screen leaves `detected` out, as the columnar product leaves fill.
write_emission_flag(parent,::Nothing) = nothing
write_emission_flag(parent,flag::Bool) = (parent["potassium_quick/detected"] = UInt8(flag); nothing)

function write_column_products(parent,recipe,products::SoundingProducts)
    write_potassium_screen(parent,products.potassium)
    isempty(recipe.column_ratios) && return
    function store_product(path,values)
        isempty(values) && return
        for key in propertynames(first(values))
            data = getproperty.(values,key)
            parent["$path/$key"] = eltype(data) <: Symbol ? String.(data) : data
        end
    end
    for (r,values) in zip(recipe.column_ratios,products.ratios)
        store_product("column_ratios/$(r.id)",values)
    end
    isnothing(products.cloud) || store_product("cloud_screen",products.cloud)
end
