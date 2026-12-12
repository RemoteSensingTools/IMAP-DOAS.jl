#!/usr/bin/env julia
"""Compare fitted, fixed and omitted water absorption on measured OCO-2 fluorescence spectra."""
module OCOReplayWater

using HDF5: attributes, create_group, h5open
using IMAPDOAS: Recipe, prepare, retrieve_batch, legendre
import IMAPDOAS
using LinearAlgebra: dot
using SHA: sha256
using TOML: parsefile

const WATER_MODELS = (:fitted, :fixed, :omitted)

function fit_water_model(recipe_path, scene_path, model)
    config = parsefile(recipe_path)
    window = config["windows"]["w758"]
    config["windows"] = Dict("w758" => window)
    window["states"] = model == :fitted ? ["shift758", "h2o758"] : ["shift758"]
    window["fixed_gases"] = model == :fixed ? ["H2O"] : String[]
    config["states"] = Dict(id => config["states"][id] for id in window["states"])
    recipe = Recipe(config; directory=dirname(recipe_path))
    scenes = prepare(recipe, scene_path)
    # Each model starts its own shift history. The production solver resets it across frame gaps.
    results = retrieve_batch(recipe, scenes)
    return [(;scene, window=only(only(scene.groups)), fit=only(only(result).fits))
            for (scene,result) in zip(scenes,results)]
end

function fluorescence(fit, window)
    state = fit.state
    position(id) = only(findall(==(id),fit.names))
    p0, p2, sif = position("w758.P0"), position("w758.P2"), position("w758.sif")
    # OCO's L2H measurement divides the additive coefficient by P at the center of the window.
    center = state[p0] - state[p2]/2
    gradient = zeros(length(state))
    gradient[sif] = 1/center
    gradient[p0] = -state[sif]/center^2
    gradient[p2] = state[sif]/(2center^2)
    propagated = fit.covariance * gradient
    sigma = sqrt(max(0,dot(gradient,propagated)))

    # The original golden archive also stores a separate quotient, extrapolated to 757 nm.
    low, high = window.range_nm
    coordinate = (2window.reference_nm - low - high)/(high-low)
    reference = sum(state[position("w758.P$k")] * legendre(k,coordinate) for k in 0:window.degree)
    return (; sif_center_relative=state[sif]/center, sif_center_relative_sigma=sigma,
              sif_additive_normalized=state[sif], continuum_center_normalized=center,
              legacy_sif_reference_relative=state[sif]/reference), propagated
end

function water_metrics(fit, window, propagated, sif_sigma)
    index = findfirst(==("h2o758"),fit.names)
    state_index = findfirst(s->s.id=="h2o758",window.states)
    if isnothing(index)
        log_scale = mean = sigma = posterior = ak = correlation = NaN
        at_bound = false
    else
        state = window.states[state_index]
        log_scale = fit.state[index]
        mean = fit.nonlinear_prior_mean[state_index]
        sigma = fit.nonlinear_prior_sigma[state_index]
        posterior = sqrt(fit.covariance[index,index])
        ak = fit.averaging_kernel[index,index]
        correlation = propagated[index]/(sif_sigma*posterior)
        at_bound = min(log_scale-state.lower,state.upper-log_scale) <= 1e-6
        if fit.status == :converged && isfinite(ak)
            @assert isapprox(ak,1-(posterior/sigma)^2;atol=2e-6)
        end
    end
    return (; log_water_scale=log_scale,log_water_prior=mean,log_water_prior_sigma=sigma,
            log_water_posterior_sigma=posterior,water_ak=ak,water_posterior_to_prior_sigma=posterior/sigma,
            water_log_pull_prior_sigma=(log_scale-mean)/sigma,water_center_sif_correlation=correlation,
            water_at_bound=at_bound,water_slant_met_kg_m2=window.h2o_anchor_kg_m2,
            water_slant_fitted_kg_m2=exp(log_scale)*window.h2o_anchor_kg_m2)
end

function fit_metrics(row)
    (;fit,window) = row
    sif,propagated = fluorescence(fit,window.window)
    water = water_metrics(fit,window,propagated,sif.sif_center_relative_sigma)
    index = only(findall(==("shift758"),fit.names))
    prior_index = only(findall(s->s.id=="shift758",window.states))
    shift = window.states[prior_index]
    # The walking prior's rule: the recipe's fit acceptance, the χ² ceiling and the bound margin.
    accepted = fit.accepted && fit.chi2 <= shift.accept_chi2 &&
               IMAPDOAS.inside_walk_bounds(fit.state[index],shift.lower,window.priors[shift.id].upper)
    use = fit.mask
    @assert fit.residual[use] ≈ (vec(window.y)[use] .- fit.modeled[use])
    chisq = sum(abs2,fit.residual[use] ./ vec(window.noise)[use])
    @assert chisq ≈ fit.chi2 * (count(use)-fit.dof)
    return (; status=fit.status,nfit=count(use),dof=fit.dof,chi2=fit.chi2,measurement_chisq=chisq,
            sif..., shift_pm=fit.state[index],shift_sigma_pm=sqrt(fit.covariance[index,index]),
            shift_prior_pm=fit.nonlinear_prior_mean[prior_index],shift_prior_sigma_pm=fit.nonlinear_prior_sigma[prior_index],
            shift_chain_used=fit.used_previous,shift_chain_accepted=accepted,water...)
end

function verify_control(fitted, control)
    @assert (fitted.scene.frame,fitted.scene.footprint,fitted.scene.sounding_id) ==
            (control.scene.frame,control.scene.footprint,control.scene.sounding_id)
    for field in (:y,:noise,:λ,:detector_offset_nm,:response,:solar_wavelength_nm,:solar,:absorption_wavelength_nm,:incident_airmass,:viewing_airmass,:telluric_doppler_factor,:solar_to_instrument_doppler_factor,:pixel,:emission_shape,:radiance_scale)
        @assert isequal(getproperty(fitted.window,field),getproperty(control.window,field))
    end
    @assert fitted.fit.mask == control.fit.mask
end

function write_spectra(path, fits)
    h5open(path,"w") do output
        attributes(output)["radiance_units"] = "L1B continuum-normalized photon radiance"
        attributes(output)["residual_sign"] = "measurement minus model"
        for i in eachindex(fits[:fitted])
            (;scene,window,fit) = fits[:fitted][i]
            group = create_group(output,"soundings/$(scene.sounding_id)")
            attributes(group)["frame"] = scene.frame
            attributes(group)["footprint"] = scene.footprint
            group["wavelength_nm"] = fit.detector_nm
            isempty(window.pixel) || (group["detector_pixel"] = window.pixel)
            group["radiance"] = vec(window.y)
            group["noise_sigma"] = vec(window.noise)
            group["mask"] = UInt8.(fit.mask)
            group["radiance_scale_photons"] = window.radiance_scale
            for model in WATER_MODELS
                fit = fits[model][i].fit
                arm = create_group(group,string(model))
                attributes(arm)["status"] = string(fit.status)
                arm["modeled"] = fit.modeled
                arm["residual"] = fit.residual
            end
        end
    end
end

function replay(orbit, scene_path, recipe_path, destination; spectra=false)
    mkpath(destination)
    fits = Dict(model=>fit_water_model(recipe_path,scene_path,model) for model in WATER_MODELS)
    rows = NamedTuple[]
    h5open(scene_path) do file
        soundings = file["soundings"]
        by_id = Dict(read(attributes(soundings[key])["sounding_id"])=>key for key in keys(soundings))
        for i in eachindex(fits[:fitted])
            fitted,fixed,omitted = (fits[model][i] for model in WATER_MODELS)
            verify_control(fitted,fixed)
            verify_control(fitted,omitted)
            @assert all(iszero,omitted.window.fixed) && all(iszero,omitted.window.coefficients)
            water = only(findall(s->s.id=="h2o758",fitted.window.states))
            @assert all(iszero,fitted.window.fixed) && fixed.window.fixed == fitted.window.coefficients[:,water]
            @assert maximum(fixed.window.fixed) > 0
            scene = fitted.scene
            reference = soundings[by_id[scene.sounding_id]*"/reference/w758"]
            for model in WATER_MODELS
                row = fits[model][i]
                push!(rows,(;orbit,frame=scene.frame,footprint=scene.footprint,sounding_id=scene.sounding_id,
                    arm=model,mask_sha=bytes2hex(sha256(UInt8.(row.fit.mask))),
                    radiance_scale_photons=row.window.radiance_scale,
                    reference_converged=Bool(read(reference["converged"])),
                    reference_legacy_sif=read(reference["relative_sif"]),fit_metrics(row)...))
            end
        end
    end
    prefix = joinpath(destination,orbit*"_water")
    open(prefix*"_arms.csv.part","w") do io
        println(io,join(keys(first(rows)),','))
        foreach(row->println(io,join(values(row),',')),rows)
    end
    mv(prefix*"_arms.csv.part",prefix*"_arms.csv";force=true)
    if spectra
        write_spectra(prefix*"_spectra.h5.part",fits)
        mv(prefix*"_spectra.h5.part",prefix*"_spectra.h5";force=true)
    end
    println("Wrote ",length(rows)," fits to ",prefix,"_arms.csv")
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    spectra = "--spectra" in ARGS
    args = filter(!=("--spectra"),ARGS)
    length(args)>=4 && iseven(length(args)) ||
        error("usage: check_replay_water.jl [--spectra] RECIPE.toml OUTPUT_DIRECTORY ORBIT SCENE.h5 [ORBIT SCENE.h5 ...]")
    for i in 3:2:length(args)
        OCOReplayWater.replay(args[i],args[i+1],args[1],args[2];spectra)
    end
end
