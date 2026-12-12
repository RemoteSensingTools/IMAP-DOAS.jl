# Fits with a fire-conditional K I line: screen first, then fit with or without the
# line, and keep the screen diagnostics.

# Screens use the same calibrated observations as the final inversion. Only a
# catalog flag can restore SpikeEOF weights. A spectral candidate changes the
# emission model and product flags, without changing the external fire label.

function observed_column(w,j)
    size(w.y,2)==1 && return w
    return (; w..., y=w.y[:,j:j], noise=w.noise[:,j:j], incident_airmass=w.incident_airmass[j:j], viewing_airmass=w.viewing_airmass[j:j],
            telluric_doppler_factor=w.telluric_doppler_factor[j:j],
            solar_to_instrument_doppler_factor=w.solar_to_instrument_doppler_factor[j:j],
            telluric_offset_nm=w.telluric_offset_nm[j:j], solar_offset_nm=w.solar_offset_nm[j:j])
end

# Evaluate each selected model with its concrete emission plane and line.
function with_screened_line(f,full,w,j,emission,detected)
    apply_line(line) = f(observed_column(select_potassium_model(full,full.window,emission,line),j))
    return detected ? apply_line(full.window.potassium) : apply_line(w.window.potassium)
end

function with_screened_window(f,w,j,screen,candidate,is_fire)
    if hasproperty(w,:potassium_template)
        full = w.potassium_template
        here = screen[w.window.id][j].detected
        return is_fire || candidate ? with_screened_line(f,full,w,j,NoEmission(),here) :
                                      with_screened_line(f,full,w,j,full.window.emission,here)
    elseif candidate
        return f(observed_column(select_potassium_model(w,w.window,NoEmission(),w.window.potassium),j))
    end
    return f(observed_column(w,j))
end
screened_window(w,j,screen,candidate,is_fire) = with_screened_window(identity,w,j,screen,candidate,is_fire)

with_screened_group(f,::Tuple{},active,j,screen,candidate,is_fire) = f(active)
function with_screened_group(f,group::Tuple,active,j,screen,candidate,is_fire)
    with_screened_window(first(group),j,screen,candidate,is_fire) do window
        with_screened_group(f,Base.tail(group),(active...,window),j,screen,candidate,is_fire)
    end
end

# A caller may assemble its own group as a vector of prepared windows.
function with_screened_group(f,group,active,j,screen,candidate,is_fire)
    windows = map(w -> screened_window(w,j,screen,candidate,is_fire),group)
    return f(windows)
end

function retrieve_screened_scene(recipe,scene,backend,history;first_guess=nothing)
    screen = Dict{String,Vector{PotassiumScreenResult}}(w.window.id => potassium_screen(w.potassium_template,w.potassium_template.window,
                  recipe.detection[w.window.id],scene,recipe.algorithm,backend;jacobian=nonlinear_jacobian(recipe),recipe.acceptance)
                  for group in scene.groups for w in group if hasproperty(w,:potassium_template))
    b = size(first(first(scene.groups)).y,2)
    all(size(w.y,2)==b for group in scene.groups for w in group) ||
        throw(DimensionMismatch("potassium screening requires corresponding observation columns across windows"))
    if b>1 && any(s.sequence isa PreviousAccepted for s in recipe.states)
        throw(ArgumentError("previous_accepted requires individually identified frames and footprints"))
    end
    candidate = [any(rows[j].detected for rows in values(screen)) for j in 1:b]
    ambiguous = [!candidate[j] && any(rows[j].status === :spike_ambiguous for rows in values(screen)) for j in 1:b]
    map_groups(scene.groups) do group
        fits = map(1:b) do j
            detected = candidate[j]
            with_screened_group(group,(),j,screen,detected,scene.is_fire) do active
                screened_fit(recipe,scene,active,screen,j,detected,ambiguous[j],backend,history;first_guess)
            end
        end
        (;windows=[w.window.id for w in group],frame=scene.frame,footprint=scene.footprint,
          sounding_id=scene.sounding_id,fits)
    end
end

function screened_fit(recipe,scene,active,screen,j,detected,ambiguous,backend,history;first_guess=nothing)
    # Reset the shift walk when transitioning between ordinary and emission models.
    context = (;scene.frame,scene.footprint,scene.sounding_id,is_fire=scene.is_fire || detected)
    args = group_inputs(active,context,history;recipe.acceptance,first_guess)
    diagnostics = Dict{String,PotassiumScreenResult}(w.window.id=>screen[w.window.id][j] for w in active if haskey(screen,w.window.id))
    for w in active
        haskey(diagnostics,w.window.id) || continue
        probe = diagnostics[w.window.id]
        probe.detected || continue
        for (i,s) in pairs(args.states)
            if s.kind isa PotassiumWidth && s.id in w.window.states
                args.initial[i,1] = clamp(probe.seed_lorentz_hwhm_pm,args.lo[i,1],args.hi[i,1])
                args.prior_trace[i] = merge(args.prior_trace[i],
                    (;previous_frame=0,previous_sounding_id=Int64(0),warm_started=false,initial_source="potassium_width_screen"))
            end
        end
    end
    fit = only(fit_group(active,args,recipe.algorithm,backend;jacobian=nonlinear_jacobian(recipe)))
    save_walk!(history,context,active,args,fit)
    products = map(fit.sif_products) do product
        if !scene.is_fire && product.requested
            detected && return (;product..., reason=:potassium_candidate)
            if ambiguous
                return (;product..., usable=false, reason=:potassium_spike_ambiguous,
                         amplitude=oftype(product.amplitude,NaN),sigma=oftype(product.sigma,NaN))
            end
        end
        product
    end
    for (id,line) in fit.potassium_products
        haskey(recipe.detection,id) || continue
        significant = fit.accepted && isfinite(line.area) &&
            isfinite(line.sigma) && line.sigma > 0 && line.area/line.sigma >= recipe.detection[id].min_snr
        fit.potassium_products[id] = (;line...,width_usable=line.width_usable && significant)
    end
    return (; fit..., sif_products=products,potassium_candidate=detected,
             potassium_ambiguous=ambiguous,potassium_screen=diagnostics)
end
