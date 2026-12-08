"""Print the same window groups and state order used by the retrieval."""
function inspect(io::IO,r::Recipe)
    println(io,"IMAP-DOAS    ",nameof(typeof(r.algorithm)),"    max_iter=",r.algorithm.max_iter,"    tolerance=",r.algorithm.tol)
    println(io, "Solar source: ", solar_source_name(r.solar))
    println(io, "Radiative transfer: ", transport_name(r.radiative_transfer))
    method = nonlinear_jacobian(r)
    reason = finite_difference_reason(r)
    println(io, "Nonlinear Jacobian: ", jacobian_name(method),
            method === r.nonlinear_jacobian ? "" : " (requested $(jacobian_name(r.nonlinear_jacobian)); $reason)")
    println(io, "Spectral interpolation: ", interpolation_name(r.spectral_interpolant))
    println(io, "ABSCO interpolation: ", absco_interpolation_name(r.absco_interpolation))
    println(io, "Fit acceptance: ", acceptance_description(r.acceptance))
    for ids in connected_windows(r.windows)
        ws = Tuple(r.windows[k] for k in ids)
        println(io,"Fit ",join([w.id for w in ws]," + "))
        for w in ws
            println(io,"  ",w.id,"   ",w.range_nm," nm   report ",w.reference_nm," nm")
            println(io,"    ",path_description(w.path)," → ",nameof(typeof(w.instrument))," → ",fit_space_name(w.fit_space)," likelihood")
            println(io,"    Continuum  ",nameof(typeof(w.polynomial.basis))," degree ",w.degree," ",placement_description(w.continuum))
            println(io,"    Emission  ",emission_description(w.emission))
            isnothing(w.sif_shape) || println(io,"    SIF shape  ",nameof(typeof(w.sif_shape))," at ",w.reference_nm," nm")
            for o in w.detector_offsets
                println(io,"    Detector offset  ",o.id,"  ",nameof(typeof(o.shape))," after ILS")
            end
            for gas in w.fixed_gases
                println(io,"    Fixed absorption  ",gas,"  ",nameof(typeof(get(r.spectroscopy,gas,PreparedDepth()))))
            end
        end
        for w in ws
            isnothing(w.potassium) && continue
            mode = !w.potassium.fire_only ? "all soundings" :
                   haskey(r.detection,w.id) ? "spectral candidates and confirmed fires" : "confirmed fires"
            println(io,"    K I D1 ",w.potassium.center_nm," nm (",mode,")")
        end
        function fit_layout(fire)
            layout(map(ws) do w
                active = scene_window(w,fire)
                states = filter(s->(!isnothing(active.potassium) || !(s.kind isa PotassiumWidth)) &&
                                     (!(active.emission isa NoEmission) || !(s.kind isa RelativeSIF)),window_states(r,w))
                (;w=active,states)
            end)
        end
        linear,states = fit_layout(false)
        println(io,"  Linear: ",join(linear,", "))
        fire_linear,_ = fit_layout(true)
        fire_linear == linear || println(io,"  Confirmed fire linear: ",join(fire_linear,", "))
        if any(w->haskey(r.detection,w.id),ws)
            println(io,"  D1 screen: fit line area and intrinsic FWHM on spectral candidates and catalog fires")
        end
        ordered = Tuple(unique(s->s.id,[s for w in ws for s in window_states(r,w)]))
        for s in ordered
            println(io,"  ",s.id,"  ",state_description(s),"  prior ",prior_description(s.prior)," ",s.unit,"  sequence ",sequence_description(s.sequence),
                    "   bounds ",(s.lower,s.upper),first_guess_description(s.first_guess),
                    "   windows ",join([w.id for w in ws if s.id in w.states],", "))
        end
        modes = filter(s->s.kind isa ProfileMode,ordered)
        for basis in unique(s.kind.basis for s in modes)
            active = filter(s->s.kind.basis===basis,modes)
            println(io,"  Fractional VMR loadings by pressure (hPa)  ",join((s.id for s in active),", "))
            for k in axes(basis.vectors,1)
                println(io,"    (",basis.pressure_edges_hpa[k],", ",basis.pressure_edges_hpa[k+1],"]   ",
                        join((round(basis.vectors[k,s.kind.index];sigdigits=5) for s in active),"   "))
            end
        end
        for s in ordered
            p = s.prior
            if p isa ProfileMarginal && p.index == 1
                println(io,"  Prior covariance  ",join(p.ids,", "),"  (fitted coordinates)")
                show(io,MIME"text/plain"(),p.block.covariance)
                println(io)
            end
        end
    end
    for c in r.column_ratios
        println(io,"Column ratio  ",c.id,"  ",c.species,"  ",c.numerator," / ",something(c.denominator,"reference column"))
    end
    if !isnothing(r.cloud_screen)
        c = r.cloud_screen
        println(io,"Cloud screen  OCO IDP v42_4 using ",join((c.oxygen_ratio,c.co2_ratio,c.water_ratio),", "))
    end
    nothing
end
path_description(::ReflectedSun) = "reflected sunlight (incident + viewing paths)"
path_description(::DirectSun) = "direct sunlight (one atmospheric path)"
placement_description(::BeforeILS) = "before ILS"
placement_description(::AfterILS) = "after ILS"
emission_description(::NoEmission) = "none"
emission_description(::ApparentSIF) = "apparent SIF at sensor"
emission_description(::SurfaceSIF) = "surface SIF, transmitted on viewing path"
state_description(s) = state_description(s.kind,s)
state_description(k::StateKind,s) = string(nameof(typeof(k)))
state_description(k::ProfileMode,s) = "$(s.species) fractional VMR mode $(k.index) of $(size(k.basis.vectors,2)) across $(size(k.basis.vectors,1)) pressure intervals"
state_description(k::ArchivedOCOSubcolumn,s) = "$(s.species) OCO subcolumn multiplier, inclusive pressure fractions $(k.fractions)"
function state_description(k::Union{GasScale,GasLogScale},s)
    lo,hi = s.pressure_hpa
    column = (lo,hi)==(0.,Inf) ? "whole column" : "($lo, $hi] hPa"
    return "$(s.species) $(nameof(typeof(k)))  $column"
end
state_description(k::WavelengthCalibration,s) = "detector wavelength correction, order $(k.order)"
state_description(::Shift,s) = "common detector wavelength shift"
state_description(::SolarStretch,s) = "solar wavelength multiplier"
state_description(::ResidualSolarVelocity,s) = "residual solar LOS velocity, positive recession"
Base.show(io::IO,::MIME"text/plain",r::Recipe) = inspect(io,r)
inspect(r::Recipe) = inspect(stdout,r)
"""Validate a run file, including its input spectral dimensions and model bindings."""
function validate(r::Run)
    visit_scenes(identity,r,r.scene;check_selection=sequence_selection_check(r))
    r
end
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
                    "detector_quality"=>String(input.detector_quality), "geometry"=>geometry_name(input.geometry),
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
    isnothing(input.frames) || (settings["frames"] = input.frames)
    isnothing(input.footprints) || (settings["footprints"] = input.footprints)
    a["oco_settings_toml"] = sprint(io -> TOML.print(io,settings;sorted=true))
    a["oco_atmosphere"] = atmosphere_name(input.atmosphere)
    fixed_inputs = native_fixed_inputs(input.gas_vmr)
    if input.atmosphere isa ArchivedOCOAtmosphere
        water = fixed_inputs["gas_vmr"]["H2O"]
        water["origin"] = archived_oco_water_origin(OCO_MET_HUMIDITY_FIELD)
        water["setting"] = merge(water["setting"],Dict("wet_mole_fraction_per_specific_humidity"=>OCO_V42_4_WET_MOLE_FRACTION_FACTOR))
    end
    a["native_fixed_inputs_toml"] = sprint(io -> TOML.print(io,fixed_inputs;sorted=true))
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

function write_sounding(parent::Group, scene::SpectralScene, results; prior_sources=nothing, recipe=nothing)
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
    isnothing(recipe) || write_column_products(parent,recipe,results;scene_status=scene.status)
    for (windows,group) in zip(scene.groups,results), (j,fit) in pairs(group.fits)
        g = create_group(parent,string(join(group.windows::Vector{String},"+"),"/",j))
        try
            a = attributes(g)
            a["frame"],a["footprint"],a["sounding_id"] = scene.frame,scene.footprint,scene.sounding_id
            a["is_fire"] = UInt8(scene.is_fire)
            write_result(g,fit)
            write_fit_continuum(g,windows)
            isnothing(prior_sources) || write_prior_trace(g,fit.prior_trace,prior_sources)
            g["polynomial_basis"] = [basis_name(w.w.polynomial.basis) for w in windows]
            g["polynomial_degree"] = [w.w.degree for w in windows]
            g["fit_space"] = [fit_space_name(w.w.fit_space) for w in windows]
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
                g["h2o_anchor_kg_m2"] = [w.water_anchor for w in windows]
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

# Stream independent input files concurrently. All HDF5 updates stay on the writer.
hash_inputs(scene::String) = ["scene_sha256" => scene]
hash_inputs(scene::OCOInput) = ["l1b_sha256" => scene.l1b, "met_sha256" => scene.met]

function write_input_hashes(a,r)
    files = hash_inputs(r.scene)
    if r.recipe.solar isa ToonSolar
        push!(files,"solar_file_sha256" => r.recipe.solar.path)
    end
    for (id,source) in r.recipe.spectroscopy
        hasproperty(source,:path) && push!(files,"spectroscopy_$(id)_sha256" => source.path)
    end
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

function record_run_metadata!(a,r)
    a["package"] = "IMAP-DOAS.jl $(pkgversion(@__MODULE__))"
    write_software_provenance!(a,r)
    input_provenance!(a,r.scene)
    recipe_provenance!(a,r.recipe.snapshot)
    a["radiative_transfer"] = transport_name(r.recipe.radiative_transfer)
    solar = r.recipe.solar
    a["solar_source"] = solar_source_name(solar)
    solar_provenance!(a, solar)
    absorbers = union((w.fixed_gases for w in r.recipe.windows)...,
                      [s.species for s in r.recipe.states if s.kind isa GasProfileState])
    for id in absorbers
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
    a["precision"] = string(r.precision)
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
File attributes stating the conventions of per-fit datasets, written once per
product rather than on every fit.
"""
const PRODUCT_CONVENTIONS = (
    "prior_sigma_flat_prior" => "prior_sigma = Inf marks a flat (uninformative) prior",
    "log_radiance_linear_regularization_sigma" => LOG_CONTINUUM_LINEAR_SIGMA,
    "continuum_radiance_units" => "continuum_*_radiance: scene radiance units, continuum_*_normalized times continuum_radiance_scale (OCO L1B: photons s-1 m-2 sr-1 um-1)",
    "continuum_normalized_units" => "continuum_*_normalized: fit radiance units per unit solar continuum (native OCO: fraction of the L1B band continuum)",
    "nonlinear_at_bound_meanings" => "nonlinear_at_bound (UInt8, one per nonlinear state in names order after the linear terms): " * STATE_BOUND_MEANINGS,
    "nonlinear_at_bound_margin_fraction" => WALK_BOUND_MARGIN_FRACTION,
    "matrix_storage_order" => "2-D datasets are written from Julia column-major arrays: element [i,j] of covariance and averaging_kernel appears as [j,i] to row-major readers (h5py, numpy, C)")
function write_run_metadata(f,r)
    record_run_metadata!(attributes(f),r)
    write_continuum_windows(f,r.recipe)
end

"""
    run_retrieval(run; measure)

Write a new HDF5 result atomically with its science provenance. For profiling,
supply a thread-safe `measure(f, stage)` callback that calls and returns
`f()`. Native input, scene preparation, retrieval and writing are timed at
the same boundaries used by the streaming runner.
"""
run_retrieval(r::Run; measure=unmeasured) = write_retrieval(r,true;measure)

# The sequence state a run starts from, shared by `run_retrieval` and the
# in-memory `retrieve_batch(run, scenes)`: with walking states, the
# `oco.continue_from` checkpoint (or a fresh one) and its SHA-256; otherwise none.
sequence_checkpoint(r::Run,metadata) = checkpoint_enabled(r) ? read_sequence_checkpoint(r,metadata) : (nothing,nothing)
function sequence_checkpoint(r::Run)
    checkpoint_enabled(r) || return nothing, nothing
    # Run metadata hashes every input file; only a predecessor needs it.
    isnothing(r.scene.continue_from) && return NativeSequenceCheckpoint(r.precision,r.fire_sounding_ids), nothing
    metadata = Dict{String,Any}()
    record_run_metadata!(metadata,r)
    return read_sequence_checkpoint(r,metadata)
end
# One footprint's walking-prior history and carried first guesses.
footprint_sequence(r::Run,checkpoint,fp) = footprint_history(r,checkpoint,fp), first_guess_memory(r.recipe)
footprint_history(r::Run,::Nothing,fp) = walk_history(r.precision)
footprint_history(r::Run,checkpoint::NativeSequenceCheckpoint,fp) = checkpoint_history!(checkpoint,fp)

# The L1B selection check of a continued run: frames after the processed ones,
# matching sounding IDs and unchanged fire flags (`check_sequence_selection!`).
function sequence_selection_check(r::Run)
    checkpoint_enabled(r) && !isnothing(r.scene.continue_from) || return no_selection_check
    checkpoint, _ = sequence_checkpoint(r)
    return (ids,frames,footprints) -> check_sequence_selection!(checkpoint,r,ids,frames,footprints)
end

check_continued_frame(::Nothing,scene,last_frame) = nothing
function check_continued_frame(checkpoint::NativeSequenceCheckpoint,scene,last_frame)
    intervals = get(checkpoint.coverage,scene.footprint,UnitRange{Int}[])
    isempty(intervals) || scene.frame > last(last(intervals)) ||
        throw(ArgumentError("oco.continue_from frames must start after processed frame $(last(last(intervals))) for footprint $(scene.footprint)"))
    scene.frame > last_frame ||
        throw(ArgumentError("walking priors need each footprint's scenes in acquisition order; frame $(scene.frame) " *
                            "follows frame $last_frame on footprint $(scene.footprint)"))
    return nothing
end

"""
    retrieve_batch(run::Run, scenes=prepare(run); backend=run.backend)

Fit scenes prepared from `run` in memory with the sequence state of
[`run_retrieval`](@ref): each footprint's walking priors continue from the
run's `oco.continue_from` checkpoint when it names one, and carried first
guesses ([`PreviousFootprintMedian`](@ref)) accumulate per footprint in the
order given. `prepare(run)` applies the run's L1B selection check against the
checkpoint (later frames, matching sounding IDs, unchanged fire flags), and
each footprint's scenes must follow its processed frames in acquisition
order. Scenes are fitted one at a time, as `run_retrieval` does with
`sounding_batch_size = 1`; a chunked run instead carries the first guess as a
median per chunk. Nothing is written. `retrieve_batch(run.recipe, scenes)`
instead starts every history empty.
"""
function retrieve_batch(r::Run,scenes=prepare(r);backend=r.backend)
    check_prepared_with(r.recipe,scenes)
    checkpoint, _ = sequence_checkpoint(r)
    sequences = Dict{Int,typeof(footprint_sequence(r,nothing,0))}()
    last_frames = Dict{Int,Int}()
    return map_scene_results(scenes) do scene
        check_continued_frame(checkpoint,scene,get(last_frames,scene.footprint,typemin(Int)))
        last_frames[scene.footprint] = scene.frame
        history, first_guess = get!(() -> footprint_sequence(r,checkpoint,scene.footprint),sequences,scene.footprint)
        results = retrieve_scene(r.recipe,scene,backend,history;first_guess)
        remember_first_guess!(first_guess,r.recipe,(results,))
        return results
    end
end

function write_retrieval(r::Run,cache_instrument_response::Bool; measure=unmeasured)
    r.output in (input_paths(r.scene)...,r.recipe_path) && throw(ArgumentError("output overlaps an input"))
    ispath(r.output) && throw(ArgumentError("output already exists: $(r.output)"))
    checkpoint_enabled(r)  # rejects an unusable continue_from before any output exists
    mkpath(dirname(r.output))
    tmp,handle = mktemp(dirname(r.output))
    close(handle)
    try
        h5open(tmp,"w") do f
            measure(() -> write_run_metadata(f,r), :provenance)
            checkpoint, predecessor = sequence_checkpoint(r,attributes(f))
            if !isnothing(predecessor)
                attributes(f)["sequence_continued_from"] = r.scene.continue_from
                attributes(f)["sequence_predecessor_sha256"] = predecessor
            end
            check_selection = isnothing(checkpoint) ? no_selection_check :
                (ids,frames,footprints) -> check_sequence_selection!(checkpoint,r,ids,frames,footprints)
            # Carried first guesses live in this run only; each footprint's
            # soundings are fitted in acquisition order by one task.
            function worker(fp)
                history, first_guess = footprint_sequence(r,checkpoint,fp)
                return function (scene)
                    results = measure(() -> retrieve_scene(r.recipe,scene,r.backend,history;first_guess),:retrieval)
                    remember_first_guess!(first_guess,r.recipe,(results,))
                    return (scene,results)
                end
            end
            ids = Int64[]
            prior_sources = Dict{String,UInt32}()
            scene_options = r.scene isa OCOInput ? (;cache_instrument_response) : (;)
            batch = effective_sounding_batch_size(r)
            # Device copies of read-only footprint responses serve the chunks of
            # this run only. One entry exists per cached footprint and window.
            responses = IdDict{Any,Any}()
            # Chunk fits report their own stages; an outer timer would count them twice.
            # One fitting task fits the chunks in order, so it alone uses this memory.
            chunk_first_guess = first_guess_memory(r.recipe)
            chunk = batch == 1 ? nothing : (; size=batch,
                fit=scenes -> retrieve_chunk(r.recipe,scenes,r.backend;responses,measure,batch_size=batch,precision=r.precision,
                                             first_guess=chunk_first_guess))
            try
                visit_scenes(r,r.scene;worker,measure,check_selection,chunk,scene_options...) do (scene,results)
                    push!(ids,scene.sounding_id)
                    i = length(ids)
                    parent = create_group(f,"soundings/$i")
                    try
                        measure(() -> write_sounding(parent,scene,results;prior_sources,recipe=r.recipe),:write_sounding)
                    finally
                        close(parent)
                    end
                    isnothing(checkpoint) || checkpoint_frame!(checkpoint,scene.frame,scene.footprint)
                end
            finally
                empty!(responses)
            end
            write_prior_index(f,r.recipe,ids,prior_sources)
            isnothing(checkpoint) || write_sequence_checkpoint(f,checkpoint)
        end
        mv(tmp,r.output)
    finally
        isfile(tmp) && rm(tmp)
    end
    r.output
end
"""Validate, inspect, or execute a versioned recipe/run file."""
function main(args=ARGS)
    length(args)==2 || throw(ArgumentError("usage: imap-doas {validate|inspect|run} FILE.toml"))
    action,path = args
    if action in ("validate","inspect")
        t = parsefile(path)
        if haskey(t,"run_version")
            r = read_run(path)
            action=="inspect" ? inspect(r.recipe) : validate(r)
        else
            r = read_recipe(path)
            action=="inspect" && inspect(r)
        end
        action=="validate" && println("Valid: ",path)
    elseif action=="run"
        println(run_retrieval(read_run(path)))
    else
        throw(ArgumentError("unknown action $action"))
    end
    nothing
end

function write_column_products(parent,recipe,groups;scene_status=:ready)
    isempty(recipe.column_ratios) && return
    function evaluate(r)
        counts = [length(g.fits) for g in groups if r.numerator in g.windows || r.denominator in g.windows]
        allequal(counts) || throw(DimensionMismatch("ratio $(r.id) requires equal measurement counts in both windows"))
        n = isempty(counts) ? 1 : first(counts)
        return [column_ratio(r,groups;column=i) for i in 1:n]
    end
    products = Dict(r.id=>evaluate(r) for r in recipe.column_ratios)
    function store_product(path,values)
        for key in propertynames(first(values))
            data = getproperty.(values,key)
            parent["$path/$key"] = eltype(data) <: Symbol ? String.(data) : data
        end
    end
    for (id,values) in products
        store_product("column_ratios/$id",values)
    end
    c = recipe.cloud_screen
    if !isnothing(c)
        ratios = (products[c.oxygen_ratio],products[c.co2_ratio],products[c.water_ratio])
        allequal(length,ratios) || throw(DimensionMismatch("cloud screen requires paired measurement columns"))
        flags = idp_cloud.(ratios...;scene_status)
        store_product("cloud_screen",flags)
    end
end
