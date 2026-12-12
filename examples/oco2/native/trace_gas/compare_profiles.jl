using IMAPDOAS, InstrumentOperator, LinearAlgebra

function profile_models(recipe; shape_sensitivity=false)
    window = only(recipe.windows)
    window.fit_space isa RadianceSpace && window.emission isa NoEmission &&
        isnothing(window.potassium) && isempty(window.detector_offsets) ||
        error("use a native weak-CO₂ radiance recipe with no emission or detector offsets")
    co2 = Gas(:CO2)
    pressure = PressureLayers([0.,350.,700.,1100.])
    tilt = [-1.,0.,1.] / sqrt(2.)
    curvature = [1.,-2.,1.] / sqrt(6.)
    # The same 10% uniform perturbation lives in all three priors. The
    # orthonormal tilt and curvature amplitudes have 4% and 1.5% prior SD.
    uniform = 0.1^2 * ones(3,3)
    shape = 0.04^2 * (tilt*tilt') + 0.015^2 * (curvature*curvature')
    covariance = uniform + shape
    column = ColumnScale(:co2_column,co2;prior=GaussianPrior(1.,0.1),upper=2.)
    layers = GasProfile(:co2_layer,co2,pressure;prior=ProfilePrior(ones(3),covariance),upper=2.)
    eof = eigenprofile(:co2_eof,co2,pressure,covariance;nmodes=2)
    others = filter(s->s.species != gas_id(co2),recipe.states)
    function model(gas)
        band = Window(window.id;range_nm=window.range_nm,reference_nm=window.reference_nm,
                      polynomial=window.polynomial,continuum=window.continuum,path=window.path,
                      fixed_gases=window.fixed_gases,instrument=window.instrument,states=(gas,others...))
        return RetrievalModel((band,gas,others...);spectroscopy=recipe.spectroscopy,
                              solar=recipe.solar,algorithm=recipe.algorithm,
                              radiative_transfer=recipe.radiative_transfer,
                              nonlinear_jacobian=recipe.nonlinear_jacobian)
    end
    baseline = (;column=model(column), layers=model(layers), eof=model(eof))
    shape_sensitivity || return baseline
    tighter = uniform + shape / 4
    layers_tight = GasProfile(:co2_layer,co2,pressure;prior=ProfilePrior(ones(3),tighter),upper=2.)
    eof_tight = eigenprofile(:co2_eof,co2,pressure,tighter;nmodes=2)
    return (;baseline..., layers_tight=model(layers_tight), eof_tight=model(eof_tight))
end

function write_profile_comparison(summary, spectra, comparison, scene)
    key = (comparison.sounding_id,comparison.frame,comparison.footprint)
    key == (scene.sounding_id,scene.frame,scene.footprint) || error("sounding IDs and indices differ")
    if scene.status != :ready
        println(summary,join((key...,"input",scene.status,0,0,fill(NaN,6)...),','))
        return
    end

    window = only(only(scene.groups))
    data, noise = vec(window.y), vec(window.noise)
    eligible = isfinite.(data) .& isfinite.(noise) .& (noise .> 0)
    # L1B photons per μm → spectral energy radiance in mW per nm.
    factor = window.radiance_scale .* (6.62607015e-34 * 299792458) ./ (window.detector_nm .* 1e-9)
    for row in comparison.summary
        fit = only(only(comparison.fits[row.model]).fits)
        fit.detector_nm == window.center_nm .+ window.detector_offset_nm && fit.mask == eligible ||
            error("$(row.model) changed the eligible detector samples for sounding $(first(key))")
        gas = get(fit.columns,window.window.id*".CO2",nothing)
        xco2, sigma_xco2 = isnothing(gas) ? (NaN,NaN) : (1e6*gas.dry_mole_fraction,1e6*gas.sigma)
        co2_indices = findall(id->startswith(id,"co2_"),fit.names)
        co2_dofs = sum(fit.averaging_kernel[i,i] for i in co2_indices)
        println(summary,join((key...,row.model,row.status,row.channels,row.common_channels,
            row.common_rms_sigma,row.reduced_chi2,row.dof,co2_dofs,xco2,sigma_xco2),','))
        for i in eachindex(data)
            println(spectra,join((key...,row.model,window.pixel[i],window.detector_nm[i],fit.mask[i],
                data[i]*factor[i],noise[i]*factor[i],fit.modeled[i]*factor[i],
                fit.residual[i]*factor[i]),','))
        end
    end
end

function write_vertical_profiles(io, comparison, window)
    gas = Gas(:CO2)
    key = (comparison.sounding_id,comparison.frame,comparison.footprint)
    reference = nothing
    for row in comparison.summary
        row.status === :converged || continue
        profile = profile_diagnostics(comparison,row.model,window,gas)
        grid = (profile.pressure_hpa,profile.reference_vmr)
        if isnothing(reference)
            reference = grid
        elseif grid != reference
            error("$(row.model) changed the pressure grid or reference VMR for sounding $(first(key))")
        end
        sigma = sqrt.(max.(0,diag(profile.covariance)))
        for i in eachindex(profile.pressure_hpa)
            println(io,join((key...,row.model,profile.pressure_hpa[i],
                1e6*profile.reference_vmr[i],1e6*profile.posterior_vmr[i],1e6*sigma[i]),','))
        end
    end
end

"""Compare the selected native soundings, streaming the output one run TOML at a time."""
function compare_profiles(runfiles::AbstractVector, output; shape_sensitivity=false)
    target = abspath(output)
    ispath(target) && error("choose a new output directory")
    isempty(runfiles) && error("supply at least one native run TOML")
    seen = Set{Int64}()
    mkpath(dirname(target))
    mktempdir(dirname(target)) do staging
        open(joinpath(staging,"summary.csv"),"w") do summary
            println(summary,"sounding_id,frame,footprint,model,status,channels,common_channels,common_rms_sigma,reduced_chi2,total_dofs,co2_dofs,xco2_ppm,xco2_sigma_ppm")
            open(joinpath(staging,"spectra.csv"),"w") do spectra
                println(spectra,"sounding_id,frame,footprint,model,pixel,wavelength_nm,used,measured_mw,noise_mw,modeled_mw,residual_mw")
                open(joinpath(staging,"vertical_profiles.csv"),"w") do profiles
                    println(profiles,"sounding_id,frame,footprint,model,pressure_hpa,reference_vmr_ppm,posterior_vmr_ppm,sigma_vmr_ppm")
                    for runfile in runfiles
                        run = read_run(runfile)
                        input = run.scene
                        input isa IMAPDOAS.OCOInput && !isnothing(input.frames) && !isnothing(input.footprints) ||
                            error("use a native weak-CO₂ run with explicit frames and footprints")
                        window = only(run.recipe.windows)
                        models = profile_models(run.recipe;shape_sensitivity)
                        @info "Comparing native weak-CO₂ profiles" runfile frames=length(input.frames)
                        comparisons = compare_models(models,input;backend=CPU(),precision=run.precision)
                        observations = prepare(models.column,input;backend=CPU(),precision=run.precision)
                        length(comparisons)==length(observations) || error("native sounding counts differ")
                        for (comparison,scene) in zip(comparisons,observations)
                            scene.sounding_id in seen && error("duplicate sounding ID $(scene.sounding_id)")
                            push!(seen, scene.sounding_id)
                            if shape_sensitivity && scene.status === :ready
                                only(only(scene.groups)).pixel == 210:454 ||
                                    error("expected weak-CO₂ detector pixels 210–454 for $(scene.sounding_id)")
                            end
                            write_profile_comparison(summary,spectra,comparison,scene)
                            write_vertical_profiles(profiles,comparison,window.id)
                        end
                    end
                end
            end
        end
        mv(staging,target)
    end
end

compare_profiles(runfile::AbstractString, output) = compare_profiles([runfile], output)

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) >= 3 && first(ARGS) == "--shape-sensitivity"
        compare_profiles(ARGS[3:end], ARGS[2];shape_sensitivity=true)
    elseif length(ARGS) == 2
        compare_profiles(ARGS...)
    else
        error("usage: compare_profiles.jl NATIVE_WEAK_RUN.toml NEW_DIRECTORY or --shape-sensitivity NEW_DIRECTORY RUN.toml [RUN.toml ...]")
    end
end
