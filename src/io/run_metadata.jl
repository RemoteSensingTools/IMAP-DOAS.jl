# Run provenance written to every product: input paths and hashes, native OCO settings,
# solar, spectroscopy and recipe sources.

input_paths(path::String) = (path,)
input_paths(input::OCOInput) = filter(!isnothing,(input.l1b,input.met,input.detector_pixel_map_path,input.continue_from))

function input_provenance!(a, path::String)
    a["scene"] = path
end

function input_provenance!(a, input::OCOInput)
    isnothing(input.workers) || (a["oco_requested_workers"] = input.workers)
    for (key,path) in (("l1b",input.l1b),("met",input.met))
        a[key] = path
    end
    settings = Dict{String,Any}("grid_step_nm"=>input.grid_step_nm,
                    "gas_vmr"=>Dict(gas=>native_gas_setting(source) for (gas,source) in input.gas_vmr),
                    "detector_quality"=>detector_quality_name(input.detector_quality), "geometry"=>geometry_name(input.geometry),
                    "atmosphere"=>atmosphere_name(input.atmosphere),
                    "pixel_ranges"=>Dict(k=>[first(v),last(v)] for (k,v) in input.pixel_ranges))
    isempty(input.window_grid_step_nm) || (settings["window_grid_step_nm"] = input.window_grid_step_nm)
    if !isempty(input.detector_pixels)
        windows = Dict{String,Any}()
        for (id, byfootprint) in input.detector_pixels
            entry = Dict{String,Any}()
            haskey(byfootprint,0) && (entry["pixels"] = [first(byfootprint[0]),last(byfootprint[0])])
            overrides = Dict(string(fp)=>[first(r),last(r)] for (fp,r) in byfootprint if fp != 0)
            isempty(overrides) || (entry["footprints"] = overrides)
            windows[id] = entry
        end
        settings["detector_pixel_map"] = Dict("windows"=>windows)
        if !isnothing(input.detector_pixel_map_path)
            a["detector_pixel_map_file"] = input.detector_pixel_map_path
            a["detector_pixel_map_sha256"] = input.detector_pixel_map_sha256
        end
    end
    excluded = excluded_pixel_table(input.excluded_detector_pixels)
    isempty(excluded) || (settings["excluded_detector_pixels"] = excluded)
    isnothing(input.frames) || (settings["frames"] = input.frames)
    isnothing(input.footprints) || (settings["footprints"] = input.footprints)
    a["oco_settings_toml"] = sprint(io -> TOML.print(io,settings;sorted=true))
    a["oco_atmosphere"] = atmosphere_name(input.atmosphere)
    fixed_inputs = native_fixed_inputs(input.gas_vmr)
    archived_water_provenance!(fixed_inputs,input.atmosphere)
    fixed_inputs["gravity"] = Dict("units"=>"m/s^2", "origin"=>gravity_origin(input.atmosphere))
    a["native_fixed_inputs_toml"] = sprint(io -> TOML.print(io,fixed_inputs;sorted=true))
end
# The archived atmosphere derives H₂O from the Met specific humidity.
archived_water_provenance!(fixed_inputs,::HydrostaticOCOAtmosphere) = fixed_inputs
function archived_water_provenance!(fixed_inputs,::ArchivedOCOAtmosphere)
    water = fixed_inputs["gas_vmr"]["H2O"]
    water["origin"] = archived_oco_water_origin(OCO_MET_HUMIDITY_FIELD)
    water["setting"] = merge(water["setting"],Dict("wet_mole_fraction_per_specific_humidity"=>ARCHIVE_WET_MOLE_FRACTION_PER_SPECIFIC_HUMIDITY))
    return fixed_inputs
end

solar_provenance!(a, ::SolarSource) = nothing
function solar_provenance!(a, solar::ToonSolar)
    a["solar_disk_fraction"] = solar.disk_fraction
    a["solar_line_margin_cm1"] = solar.line_margin_cm1
end
solar_provenance!(a, solar::TabulatedSolar) = (a["solar_file_sha256"] = solar.sha256)
function solar_provenance!(a, solar::SolarSplineBands)
    bands = solar.bands
    m = first(bands).spectrum.metadata
    a["solar_band_paths"] = [b.path for b in bands]
    a["solar_band_sha256"] = [b.sha256 for b in bands]
    a["solar_linelist_sha256"] = m.source_sha256
    a["solar_source_hash_kind"] = m.source_hash_kind
    a["solar_linelist_version"] = m.version
    a["solar_disk_fraction"] = m.disk_fraction
    a["solar_line_margin_cm1"] = m.line_margin
    a["solar_interpolation"] = m.interpolation
end
function solar_provenance!(a, solar::SolarBands)
    a["solar_band_paths"] = [s.path for s in solar.tables]
    a["solar_band_sha256"] = [s.sha256 for s in solar.tables]
end

function recipe_provenance!(a, snapshot::Nothing)
    a["recipe_source"] = "programmatic"
end

function recipe_provenance!(a, snapshot::RecipeSnapshot)
    a["recipe_source"] = isnothing(snapshot.path) ? "dictionary" : "file"
    a["recipe_directory"] = snapshot.directory
    isnothing(snapshot.path) || (a["recipe_path"] = snapshot.path)
    a["recipe_toml"] = snapshot.text
    a["recipe_sha256"] = bytes2hex(sha256(snapshot.text))
end

# Input files a run reads when it starts, by the start of the attribute that holds their SHA-256.
observation_files(scene::String) = ["scene" => scene]
observation_files(scene::OCOInput) = ["l1b" => scene.l1b, "met" => scene.met]
# A Toon solar line list is read when the run starts; other solar files were read with the recipe.
solar_files(::SolarSource) = Pair{String,String}[]
solar_files(solar::ToonSolar) = ["solar_file" => solar.path]
function input_files(r)
    files = [observation_files(r.scene); solar_files(r.recipe.solar)]
    for (id,source) in r.recipe.spectroscopy
        hasproperty(source,:path) && push!(files,"spectroscopy_$(id)" => source.path)
    end
    return files
end

"""
    check_input_files(run)

Refuse a run whose observations, solar line list or spectroscopy tables do not
exist, before anything is read, and list all that are missing.
"""
function check_input_files(r)
    missing_files = ["$label = $path" for (label,path) in input_files(r) if !isfile(path)]
    isempty(missing_files) || throw(ArgumentError("missing input files of the run: $(join(missing_files,"; "))"))
    return nothing
end

# Hash independent input files concurrently; the attributes are set on the calling task.
function write_input_hashes(a,r)
    files = ["$(label)_sha256" => path for (label,path) in input_files(r)]
    hashes = Dict{String,Task}()
    @sync for (_,path) in files
        get!(hashes,path) do
            Threads.@spawn bytes2hex(open(sha256,$path))
        end
    end
    for (label,path) in files
        a[label] = fetch(hashes[path])::String
    end
    return nothing
end

# Backend choices requested by the run. What a run actually used is counted
# after its soundings are fitted (`detector_convolution_counts`).
backend_provenance!(a,::ComputeBackend) = nothing
backend_provenance!(a,backend::NVIDIA) =
    (a["detector_convolution_requested"] = convolution_name(backend.detector_convolution); nothing)

"""
    screen_provenance!(attributes, screen)

Record the residual screen of a run: nothing without one; for the quick K I
screen its method and every parameter value used (`potassium_quick_*`).
"""
screen_provenance!(a,::NoEmissionScreen) = nothing
function screen_provenance!(a,screen::PotassiumResidualScreen)
    p = screen.parameters
    a["potassium_quick_method"] = "K I D1 matched filter on detector residuals"
    a["potassium_quick_center_nm"] = p.center_nm
    a["potassium_quick_min_snr"] = p.min_snr
    a["potassium_quick_gaussian_hwhm_nm"] = p.gaussian_hwhm_nm
    a["potassium_quick_lorentz_hwhm_pm"] = copy(p.lorentz_hwhm_pm)
    a["potassium_quick_half_window_nm"] = p.half_window_nm
    a["potassium_quick_min_core_pixels"] = p.min_core_pixels
    a["potassium_quick_leave_one_out_snr"] = p.min_leave_one_out_snr
    a["potassium_quick_weak_min_snr"] = p.weak_min_snr
    a["potassium_quick_weak_leave_one_out_snr"] = p.weak_min_leave_one_out_snr
    a["potassium_quick_flank_fraction"] = p.flank_fraction
    a["potassium_quick_min_flank_pixels"] = p.min_flank_pixels
    a["potassium_quick_min_detector_pixels"] = p.min_detector_pixels
    a["potassium_quick_core_sensitivity_fraction"] = p.core_sensitivity_fraction
    return nothing
end

"""
    detector_convolution_counts(backend, tally) -> attributes

The device response operators a finished run built, by the convolution that
integrated them (`ConvolutionTally`): `detector_convolution_<name>_responses`
for every convolution of `DETECTOR_CONVOLUTIONS` (zero when unused), e.g.
`detector_convolution_footprint_kernel_responses` and
`detector_convolution_cusparse_responses`. A batched solve counts one cached
operator per footprint and window; a sounding fitted on its own (walking
priors, batch size 1, screened potassium windows, prepared radiative-transfer
models) counts one operator per window and fit. A `cuda_footprint` run whose
responses are not eligible for the kernel therefore reports them under
cuSPARSE, whatever `detector_convolution_requested` says. CPU runs record
nothing.
"""
detector_convolution_counts(::ComputeBackend,tally) = Dict{String,Any}()
function detector_convolution_counts(::NVIDIA,tally::ConvolutionTally)
    convolutions = union(DETECTOR_CONVOLUTIONS,keys(tally.counts))
    return Dict{String,Any}("detector_convolution_$(convolution_name(c))_responses" => get(tally.counts,c,0)
                            for c in convolutions)
end

function record_run_metadata!(a,r)
    a["package"] = "IMAP-DOAS.jl $(pkgversion(@__MODULE__))"
    write_software_provenance!(a,r)
    input_provenance!(a,r.scene)
    recipe_provenance!(a,r.recipe.snapshot)
    a["radiative_transfer"] = transport_name(r.recipe.radiative_transfer)
    solar = r.recipe.solar
    a["solar_source"] = solar_source_name(solar)
    solar_provenance!(a, solar)
    for id in recipe_gases(r.recipe)
        isotope = isotope_for_id(id)
        isnothing(isotope) && continue
        a["spectroscopy_$(id)_hitran_molecule"] = isotope.gas.molecule
        a["spectroscopy_$(id)_local_isotope"] = isotope.isotope
        if get(r.recipe.spectroscopy,id,nothing) isa HitranLines
            a["spectroscopy_$(id)_hitran_reference_abundance"] = reference_abundance(isotope)
        end
    end
    write_input_hashes(a,r)
    isempty(r.fire_sounding_ids) || (a["fire_sounding_ids"] = sort!(collect(r.fire_sounding_ids)))
    a["backend"] = string(nameof(typeof(r.backend)))
    backend_provenance!(a,r.backend)
    a["precision"] = string(r.precision)
    screen_provenance!(a,r.emission_screen)
    a["layer_optics_requested"] = layer_optics_name(r.layer_optics)
    a["nonlinear_jacobian_requested"] = jacobian_name(r.recipe.nonlinear_jacobian)
    a["nonlinear_jacobian"] = jacobian_name(nonlinear_jacobian(r.recipe))
    reason = finite_difference_reason(r.recipe)
    isnothing(reason) || (a["nonlinear_jacobian_finite_difference_reason"] = reason)
    a["spectral_interpolation"] = interpolation_name(r.recipe.spectral_interpolant)
    a["absco_interpolation"] = absco_interpolation_name(r.recipe.absco_interpolation)
    for (key,value) in acceptance_attributes(r.recipe.acceptance)
        a[key] = value
    end
    a["sounding_batch_size"] = effective_sounding_batch_size(r)
    for (key,value) in PRODUCT_CONVENTIONS
        a[key] = value
    end
    a["atmospheric_absorption_version"] = string(pkgversion(AA))
    a["optimal_estimation_version"] = string(pkgversion(OE))
    return nothing
end

"""
Global attributes stating the conventions of per-fit variables, written once
per product rather than on every fit.
"""
const PRODUCT_CONVENTIONS = (
    "prior_sigma_flat_prior" => "prior_sigma = Inf marks a flat (uninformative) prior",
    "log_radiance_linear_regularization_sigma" => ARCHIVE_LOG_CONTINUUM_LINEAR_SIGMA,
    "continuum_radiance_units" => "continuum_*_radiance: scene radiance units, continuum_*_normalized times continuum_radiance_scale (OCO L1B: photons s-1 m-2 sr-1 um-1)",
    "continuum_normalized_units" => "continuum_*_normalized: fit radiance units per unit solar continuum (native OCO: fraction of the L1B band continuum)",
    "nonlinear_at_bound_meanings" => "<group>__nonlinear_at_bound (UInt8, one per nonlinear state along <group>__nonlinear_states): " * STATE_BOUND_MEANINGS,
    "nonlinear_at_bound_margin_fraction" => WALK_BOUND_MARGIN_FRACTION)
