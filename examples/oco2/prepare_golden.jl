#!/usr/bin/env julia
# Run in the OCO2-SIF-Retrieval project to export its inputs and reference results.
using HDF5
using LinearAlgebra: diag
using SHA: sha256
using SparseArrays: sparse
using TOML: parsefile

import MechanisticSIFRetrieval as MSR

const FRAMES = [5305, 5306, 5307, 5308, 5310]
const FOOTPRINT = 4
const RAW = "/kiwi-data/Data/satellite/OCO2"
const L1B = "oco2_L1bScND_58704a_250715_B11213r_250811204620.h5"
const MET = "oco2_L2MetND_58704a_250715_B11213r_250811211311.nc4"

function golden_runner(repository, label, product_config)
    helpers = Module(Symbol("GoldenConfiguration", label))
    Base.include(helpers, joinpath(repository, "diagnostics", "retrieval_config_env.jl"))
    settings = Base.invokelatest(() -> helpers.retrieval_environment(product_config, label))
    # Ignore any local OCO overrides. The product file and runner defaults
    # define the science, with Float64 selected for the comparison.
    environment = Dict{String,Union{String,Nothing}}(
        name => nothing for name in keys(ENV) if startswith(name, "OCO2_THREE_WINDOW_"))
    merge!(environment, settings)
    environment["OCO2_THREE_WINDOW_FLOAT_TYPE"] = "Float64"
    runner = Module(Symbol("GoldenOrbit", label))
    withenv(environment...) do
        Base.include(runner, joinpath(repository, "diagnostics", "run_three_window_orbit.jl"))
    end
    return runner
end

function response_matrix(workspace)
    operator = workspace.operator
    rows, columns = Int[], Int[]
    values = eltype(workspace.wavelength_nm)[]
    for channel in eachindex(operator.first_indices)
        first_index = operator.first_indices[channel]
        for offset in 1:operator.lengths[channel]
            weight = operator.weights[offset, channel]
            iszero(weight) && continue
            push!(rows, channel)
            push!(columns, first_index + offset - 1)
            push!(values, weight)
        end
    end
    return sparse(rows, columns, values, length(operator.first_indices),
                  length(workspace.wavelength_nm))
end

function write_window(window, model, workspace, sounding, fit_state, label)
    wavelength = workspace.wavelength_nm
    solar_factor = MSR.solar_doppler_factor(sounding.solar_relative_velocity_mps)
    telluric_factor = MSR.spacecraft_doppler_factor(sounding.sounding_relative_velocity_mps)
    solar_wavelength = model.solar.wavelength_nm
    solar_min = (first(wavelength) - 0.005) / (solar_factor * telluric_factor)
    solar_max = (last(wavelength) + 0.005) / (solar_factor * telluric_factor)
    solar_first = clamp(searchsortedlast(solar_wavelength, solar_min), 1, length(solar_wavelength))
    solar_last = clamp(searchsortedfirst(solar_wavelength, solar_max), 1, length(solar_wavelength))
    solar_indices = solar_first:solar_last

    window["wavelength_nm", shuffle=true, deflate=3] = wavelength
    window["detector_nm"] = sounding.wavelength_nm
    window["solar_wavelength_nm", shuffle=true, deflate=3] = solar_wavelength[solar_indices]
    window["solar", shuffle=true, deflate=3] = model.solar.value[solar_indices]
    window["solar_doppler_factor"] = solar_factor
    window["telluric_doppler_factor"] = telluric_factor
    window["solar_relative_velocity_mps"] = sounding.solar_relative_velocity_mps
    window["sounding_relative_velocity_mps"] = sounding.sounding_relative_velocity_mps
    incident = MSR.kasten_young_airmass(sounding.solar_zenith_deg)
    viewing = MSR.kasten_young_airmass(sounding.viewing_zenith_deg)
    window["incident_airmass"] = incident / (incident + viewing)
    window["viewing_airmass"] = viewing / (incident + viewing)
    window["radiance_scale_photons"] = sounding.continuum_radiance
    window["radiance"], window["noise_sigma"] = MSR.normalized_measurement(sounding)
    response = response_matrix(workspace)
    response_group = create_group(window, "response")
    response_group["colptr", shuffle=true, deflate=3] = response.colptr
    response_group["rowval", shuffle=true, deflate=3] = response.rowval
    response_group["nzval", shuffle=true, deflate=3] = response.nzval

    depth = create_group(window, "optical_depth")
    if label == "758"
        absorption = model.absorption.background
        window["absorption_wavelength_nm", shuffle=true, deflate=3] = absorption.wavelength_nm
        window["pressure_hpa"] = [absorption.pressure_hpa]
        window["h2o_anchor_kg_m2"] = fit_state.h2o_prior_kg_m2
        depth["H2O", shuffle=true, deflate=3] = reshape(
            fit_state.h2o_prior_kg_m2 * absorption.kg_m2_to_molecules_cm2 .*
            absorption.cross_section_cm2_molecule, :, 1)
    else
        absorption = model.absorption.variable
        edges = absorption.pressure_edges_hpa
        window["absorption_wavelength_nm", shuffle=true, deflate=3] = absorption.wavelength_nm
        window["pressure_edges_hpa"] = edges
        window["pressure_hpa"] = (edges[1:end-1] + edges[2:end]) / 2
        depth["O2", shuffle=true, deflate=3] = absorption.layer_optical_depth + absorption.layer_optical_depth_quadratic
        quadratic = create_group(window, "optical_depth_quadratic")
        quadratic["O2", shuffle=true, deflate=3] = absorption.layer_optical_depth_quadratic
        create_group(window, "prior_mean")["pressure770"] = fit_state.pressure_prior_hpa
        create_group(window, "prior_upper")["pressure770"] = fit_state.pressure_max_hpa
    end
end

function write_reference(reference, model, outcome, sounding, fit_state, label, accepted)
    result = outcome.retrieval
    continuum_and_sif = only(result.coefficients)
    shift_index = length(continuum_and_sif) + 1
    indices = vcat(eachindex(continuum_and_sif), shift_index, shift_index + (label == "758" ? 4 : 3))
    last_state = label == "758" ? result.h2o_slant_kg_m2 : result.reflector_pressure_hpa
    reference["state_names"] = vcat(["continuum_$degree" for degree in 0:length(continuum_and_sif)-2],
                              "sif", "shift_nm", label == "758" ? "h2o_slant_kg_m2" : "reflector_pressure_hpa")
    reference["state"] = vcat(continuum_and_sif, result.instrument_shift_nm, last_state)
    reference["posterior_covariance"] = result.covariance[indices, indices]
    reference["averaging_kernel_diagonal"] = result.averaging_kernel_diagonal[indices]
    reference["effective_parameter_count"] = result.effective_parameter_count
    reference["fitted_radiance"] = only(result.fitted_radiance) / sounding.continuum_radiance
    reference["relative_sif"] = MSR.relative_sif(model, continuum_and_sif)
    reference["reduced_chi2"] = result.reduced_chi2
    reference["converged"] = UInt8(outcome.converged)
    reference["iterations"] = outcome.iterations
    reference["shift_prior_nm"] = fit_state.shift_prior_nm
    reference["shift_sigma_nm"] = fit_state.shift_prior_sigma_nm
    reference["shift_chain_accepted"] = UInt8(accepted)
    reference["shift_initial_nm"] = fit_state.shift_initial_nm
    reference["gas_initial"] = label == "758" ? fit_state.h2o_initial_kg_m2 : fit_state.pressure_initial_hpa
end

function export_window!(file, runner, repository, product_config, orbit, met_orbit, label, corrected)
    config_path = joinpath(repository, "config", "real_oco2_o2.toml")
    window_name = label == "758" ? "sif_757_operational" : "sif_771"
    dry, _, config = MSR.load_configured_model(config_path; with_absorption=false,
                                                float_type=runner.FT, window_name)
    dry = runner.with_configured_instrument(runner.with_continuum_degree(dry, runner.CONTINUUM_DEGREE))
    max_signal = runner.FT(config["sounding"]["max_signal"])
    correction = runner.configured_radiance_correction(runner.RADIANCE_CORRECTION_NAME,
        runner.FT, (dry.window.lower_nm + dry.window.upper_nm) / 2)
    ils = MSR.ils_correction(runner.ILS_STRETCH, runner.ILS_SHARPEN, runner.FT)
    geometry = MSR.prepare_oco2_spectral_geometry(orbit, FOOTPRINT, dry.window, ils)
    initial_sounding = MSR.read_oco2_sounding(orbit, geometry; frame=first(FRAMES), max_signal)
    workspace = MSR.prepare_instrument(dry.instrument_backend, initial_sounding)
    fit_o2 = only(runner.FIT_O2)
    fit_h2o = runner.FIT_H2O
    o2_path = parsefile(product_config)["retrieval"]["common"]["o2_absorption_lut_path"]
    o2_lut = fit_o2 ? runner.load_absorption_lut(o2_path; source=:absco_lut) : nothing
    h2o = only(runner.h2o_configurations(runner.H2O_TREATMENT, runner.WINDOW_LABELS,
                                         (dry,), config, config_path))
    previous = nothing
    model = cache = nothing
    cached_frame = 0
    for frame in FRAMES
        sounding = MSR.read_oco2_sounding(orbit, geometry; frame, max_signal)
        runner.MIN_CONTINUUM_RADIANCE <= sounding.continuum_radiance <= max_signal ||
            error("Frame $frame lies outside the golden radiance range in window $label")
        sounding = MSR.correct_radiance(correction, sounding)
        spikes = MSR.spike_eof_for_sounding(orbit, frame, geometry)
        if spikes !== nothing
            sounding = MSR.with_inflated_channel_noise(sounding,
                spikes .> runner.SPIKE_EOF_THRESHOLD_SIGMA; factor=runner.SPIKE_EOF_NOISE_FACTOR)
        end
        met = MSR.meteorology_for_sounding(met_orbit, sounding; band=1)
        contiguous = previous !== nothing && previous.frame == frame - 1
        p = met.surface_pressure_hpa
        pmax = runner.PRESSURE_MAX_FACTOR * p
        water = met.slant_water_kg_m2
        shift = contiguous ? previous.shift : 0.0
        shift_sigma = contiguous ? hypot(previous.shift_sigma, runner.SHIFT_RANDOM_WALK_SIGMA_NM) : runner.SHIFT_SIGMA_NM
        pressure_initial = contiguous && fit_o2 ? clamp(previous.pressure, 100.0, pmax) : p
        water_initial = contiguous && fit_h2o ? max(previous.water, 1e-4) : water
        fit_state = runner.OrbitFitState(contiguous, shift, shift, shift_sigma,
            pressure_initial, p, runner.PRESSURE_SIGMA_HPA, 100.0, pmax,
            water_initial, water, max(1e-4, runner.H2O_RELATIVE_SIGMA * water))

        if !contiguous || frame - cached_frame >= runner.CACHE_FRAMES
            model = runner.profile_model(dry, sounding, met, o2_lut, o2_path, h2o.model,
                h2o.path; h2o_treatment=runner.H2O_TREATMENT, include_o2=fit_o2,
                o2_layer_grid=runner.O2_LAYER_GRID)
            cache = MSR.prepare_shared_atmosphere_basis((model,), (sounding,);
                fit_o2=(fit_o2,), fit_h2o=(fit_h2o,), fit_solar_velocity=false,
                fit_spacecraft_velocity=false, workspaces=(workspace,),
                instrument_shift_anchor_nm=shift, reflector_pressure_anchor_hpa=pressure_initial,
                h2o_anchor_kg_m2=water, h2o_log_step=0.1)
            cached_frame = frame
        end
        outcome = runner.fit_orbit_sounding(runner.ORBIT_SOLVER, (model,), (sounding,), cache,
                                             (workspace,), (fit_o2,), (fit_h2o,), fit_state)
        result = outcome.retrieval
        accepted = outcome.converged && isfinite(result.reduced_chi2) &&
                   result.reduced_chi2 <= runner.SHIFT_CHAIN_CHI2_MAX &&
                   abs(result.instrument_shift_nm) < 0.95 * runner.SHIFT_BOUND_NM
        previous = if accepted
            shift_idx = length(only(result.coefficients)) + 1
            (frame=frame, shift=result.instrument_shift_nm,
             shift_sigma=sqrt(max(0.0, result.covariance[shift_idx, shift_idx])),
             pressure=result.reflector_pressure_hpa, water=result.h2o_slant_kg_m2)
        else
            nothing
        end
        key = lpad(frame, 6, '0')
        scene = file["soundings/$key"]
        if corrected
            label == "758" && (attributes(scene)["sounding_id"] = sounding.sounding_id)
            window = create_group(scene["windows"], "w$label")
            write_window(window, model, workspace, sounding, fit_state, label)
        end
        comparison = corrected ? "reference" : "historical"
        reference = create_group(scene[comparison], "w$label")
        write_reference(reference, model, outcome, sounding, fit_state, label, accepted)
        println("$comparison frame $frame, window $label, χ²=$(result.reduced_chi2), chain accepted=$accepted")
    end
end

function corrected_reference_solver(path)
    source = read(path, String)
    first_line = first(findfirst("function fit_single_window_oe_exact(", source))
    next_function = first(findnext("\n_validate_o2_absorption(", source, first_line))
    method = source[first_line:prevind(source, next_function)]
    unpack = only(eachmatch(r"(?ms)^    state_from_compact = nonlinear_state -> begin\n.+?^    end$", method)).match
    design = only(eachmatch(r"(?ms)^    exact_design = function \(nonlinear_state\)\n.+?^    end$", method)).match
    occursin("\n        state = state_from_compact(nonlinear_state)", design) &&
        occursin("\n        water = fit_h2o ?", design) ||
        error("Reference exact-design closure has changed. Review the replay patch.")
    trial_design = replace(design, r"\bstate\b" => "trial_state", r"\bwater\b" => "trial_water")
    unpacked_state = replace(unpack, r"\bstate\b" => "full_state")
    return replace(method, unpack => unpacked_state, design => trial_design)
end

function main(args)
    1 <= length(args) <= 4 || error("usage: prepare_golden.jl REFERENCE_REPO [OUTPUT [L1B [MET]]]")
    repository = abspath(args[1])
    realpath(dirname(dirname(pathof(MSR)))) == realpath(repository) ||
        error("Activate REFERENCE_REPO with --project before regenerating the fixture.")
    output = length(args) >= 2 ? args[2] : joinpath(@__DIR__, "golden_scene.h5")
    l1b = length(args) >= 3 ? args[3] : joinpath(RAW, "L1bSc/11.2r/raw/2025/196", L1B)
    met = length(args) >= 4 ? args[4] : joinpath(RAW, "IMAP-SIF/11.2r/met/raw/2025/196", MET)
    product_config = joinpath(repository, "config", "products", "oco2_golden_l2h.toml")
    orbit = MSR.read_oco2_orbit(l1b; band=1, float_type=Float64)
    met_orbit = MSR.read_oco2_meteorology_orbit(met; float_type=Float64)
    solvers = joinpath(repository, "src", "optimal_estimation_solver.jl")
    corrected_solver = corrected_reference_solver(solvers)
    labels = ("758", "770")
    runners = map(label -> golden_runner(repository, label, product_config), labels)
    output = abspath(output)
    temporary, handle = mktemp(dirname(output))
    close(handle)
    try
        write_fixture(temporary, l1b, met, product_config, repository, solvers,
                      corrected_solver, labels, runners, orbit, met_orbit)
        mv(temporary, output; force=true)
    finally
        isfile(temporary) && rm(temporary)
    end
end

function write_fixture(path, l1b, met, product_config, repository, solvers, corrected_solver,
                       labels, runners, orbit, met_orbit)
    h5open(path, "w") do file
        provenance = attributes(file)
        provenance["l1b"] = basename(l1b)
        provenance["meteorology"] = basename(met)
        provenance["reference_product_config"] = basename(product_config)
        provenance["reference_product_sha256"] = bytes2hex(open(sha256, product_config))
        provenance["reference_runner_sha256"] = bytes2hex(open(sha256,
            joinpath(repository, "diagnostics", "run_three_window_orbit.jl")))
        provenance["reference_solver_sha256"] = bytes2hex(open(sha256, solvers))
        provenance["corrected_method_sha256"] = bytes2hex(sha256(corrected_solver))
        provenance["optical_depth_units"] = "slant, dimensionless"
        provenance["reference_precision"] = "Float64"
        soundings = create_group(file, "soundings")
        for frame in FRAMES
            scene = create_group(soundings, lpad(frame, 6, '0'))
            attributes(scene)["frame"] = frame
            attributes(scene)["footprint"] = FOOTPRINT
            create_group(scene, "windows")
            create_group(scene, "reference")
            create_group(scene, "historical")
        end
        for (label, runner) in zip(labels, runners)
            Base.invokelatest(export_window!, file, runner, repository, product_config, orbit, met_orbit, label, false)
        end
        mktempdir() do scratch
            replay = joinpath(scratch, "exact_solver_replay.jl")
            write(replay, corrected_solver)
            Base.include(MSR, replay)
            for (label, runner) in zip(labels, runners)
                Base.invokelatest(export_window!, file, runner, repository, product_config, orbit, met_orbit, label, true)
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
