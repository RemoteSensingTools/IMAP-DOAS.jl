# Science recipe TOML → `Recipe`: windows, states, priors, solver and spectroscopy.
# Labels become types here (`choice` with the tables of recipe_labels.jl).

# A legacy `mean`/`sigma` state may omit a value its kind's Gaussian default prior supplies.
legacy_mean(default::GaussianPrior,table,path) = get(table,"mean",default.center.value)
legacy_mean(default::AbstractStatePrior,table,path) = required(table,"mean",path)
legacy_sigma(default::GaussianPrior,table,path) = get(table,"sigma",default.uncertainty.value)
legacy_sigma(default::AbstractStatePrior,table,path) = required(table,"sigma",path)

function parse_state(id, table, directory=pwd())
    path = "states.$id"
    fields(table, ("kind", "order", "unit", "mean", "sigma", "lower", "upper", "species", "prior", "sequence",
                   "pressure_hpa", "walk_sigma", "accept_chi2", "step", "maximum_pressure_factor", "first_guess"), path)
    kind_type = choice(STATE_KINDS, required(table, "kind", path), "$path.kind")
    for (key,owner) in KIND_SPECIFIC_STATE_KEYS
        owner === kind_type || !haskey(table,key) ||
            throw(ArgumentError("$path.$key requires kind = \"$(kind_label(owner))\""))
    end
    kind = recipe_state_kind(kind_type, table, path)
    species, pressure = state_profile(kind,get(table,"species",nothing),get(table,"pressure_hpa",nothing),path)
    defaults = state_defaults(kind)
    unit = get(table,"unit",defaults.unit)
    lower = real_number(get(table,"lower",defaults.lower),"$path.lower")
    upper = real_number(get(table,"upper",Inf),"$path.upper")
    step = real_number(get(table,"step",defaults.step),"$path.step")

    legacy = !haskey(table,"prior")
    prior = if legacy
        default = default_state_prior(kind)
        mean = real_number(legacy_mean(default,table,path),"$path.mean")
        sigma = real_number(legacy_sigma(default,table,path),"$path.sigma")
        legacy_state_prior(mean,sigma)
    else
        any(key -> haskey(table,key), ("mean","sigma")) &&
            throw(ArgumentError("$path cannot combine prior with legacy mean or sigma"))
        parse_prior(table["prior"],"$path.prior",directory)
    end
    sequence = if haskey(table,"sequence")
        any(key -> haskey(table,key), ("walk_sigma","accept_chi2")) &&
            throw(ArgumentError("$path cannot combine sequence with legacy walk_sigma or accept_chi2"))
        parse_sequence(table["sequence"],"$path.sequence")
    else
        haskey(table,"accept_chi2") && !haskey(table,"walk_sigma") &&
            throw(ArgumentError("$path.accept_chi2 decides which fits a walking prior continues from, so it needs " *
                                "$path.walk_sigma; the fits a product accepts follow solver.acceptance"))
        walk_sigma = real_number(get(table,"walk_sigma",Inf),"$path.walk_sigma")
        accept_chi2 = real_number(get(table,"accept_chi2",Inf),"$path.accept_chi2")
        walk_sigma > 0 && accept_chi2 > 0 || throw(ArgumentError("invalid $path.walk_sigma or accept_chi2"))
        isinf(walk_sigma) ? Independent(accept_chi2,nothing) : PreviousAccepted(walk_sigma,accept_chi2)
    end
    return checked_state(id,kind,species,unit,pressure,prior,sequence,legacy,lower,upper,step,parse_first_guess(table,path))
end

function parse_potassium(table, path)
    fields(table, ("center_nm", "gaussian_hwhm_nm", "lorentz_hwhm_nm", "plane", "fire_only", "detection"), path)
    # The D1 line center is a vacuum wavelength in the telluric (Earth) rest frame.
    center = real_number(get(table,"center_nm",POTASSIUM_D1_VACUUM_NM),"$path.center_nm")
    g = real_number(required(table,"gaussian_hwhm_nm",path),"$path.gaussian_hwhm_nm")
    l = real_number(required(table,"lorentz_hwhm_nm",path),"$path.lorentz_hwhm_nm")
    plane = choice(EMISSION_PLANES, get(table,"plane","surface"), "$path.plane")
    fire_only = get(table,"fire_only",haskey(table,"detection"))
    fire_only isa Bool || throw(ArgumentError("$path.fire_only must be Boolean"))
    PotassiumLine(center,g,l,plane,fire_only)
end
function spike_pixels(ids, name)
    valid_spike_pixels(ids) || throw(ArgumentError("$name requires distinct positive native pixel IDs"))
    return sort!(Int.(ids))
end

function spike_policy(value, name)
    isnothing(value) && return nothing
    fields(value, ("protected_pixels","footprints","fire_only"), name)
    fire_only = get(value,"fire_only",false)
    fire_only isa Bool || throw(ArgumentError("$name.fire_only must be Boolean"))
    policy = Dict(0=>spike_pixels(get(value,"protected_pixels",Int[]),"$name.protected_pixels"))
    overrides = get(value,"footprints",Dict())
    overrides isa AbstractDict || throw(ArgumentError("$name.footprints must be a table"))
    for (key,ids) in overrides
        policy[footprint_key(key,"$name.footprints")] = spike_pixels(ids,"$name.footprints.$key")
    end
    return SpikeEOFPolicy(policy,fire_only)
end
function parse_window(id, table)
    path = "windows.$id"
    fields(table, ("range_nm", "range_cm1", "path", "reference_nm", "continuum_degree", "polynomial", "continuum", "emission", "fit_space",
                   "states", "fixed_gases", "instrument", "potassium", "spike_eof","sif_shape","detector_offsets"), path)
    haskey(table, "range_cm1") && haskey(table, "range_nm") &&
        throw(ArgumentError("$path must specify a single spectral interval"))
    key = haskey(table, "range_cm1") ? "range_cm1" : "range_nm"
    limits = required(table,key,path)
    bounds = key == "range_cm1" ? reverse(nm_to_cm1.(spectral_interval(limits,"$path.$key"))) : limits

    fit_space = choice(FIT_SPACES, get(table, "fit_space", "radiance"), "$path.fit_space")
    continuum = haskey(table,"continuum") ?
        choice(CONTINUUM_PLACEMENTS,table["continuum"],"$path.continuum") : default_continuum(fit_space)
    emission = choice(EMISSION_PLANES, get(table, "emission", "none"), "$path.emission")
    instrument = choice(RESPONSE_SOURCES, get(table, "instrument", "prepared"), "$path.instrument")
    geometry = choice(OPTICAL_PATHS, get(table, "path", "reflected_sun"), "$path.path")
    potassium = haskey(table,"potassium") ? parse_potassium(table["potassium"],"$path.potassium") : nothing
    polynomial = if haskey(table,"polynomial")
        spec = table["polynomial"]
        fields(spec,("basis","degree"),"$path.polynomial")
        basis = choice(POLYNOMIAL_BASES,required(spec,"basis","$path.polynomial"),"$path.polynomial.basis")
        Polynomial(basis,required(spec,"degree","$path.polynomial"))
    end
    reference_nm = haskey(table,"reference_nm") ? real_number(table["reference_nm"],"$path.reference_nm") : nothing
    return Window(id; range_nm=bounds, reference_nm,
                  continuum_degree=get(table,"continuum_degree",nothing), polynomial, continuum, emission, instrument,
                  states=get(table,"states",()), fixed_gases=get(table,"fixed_gases",()),
                  sif_shape=haskey(table,"sif_shape") ? parse_shape(table["sif_shape"],"$path.sif_shape") : nothing,
                  detector_offsets=parse_detector_offsets(get(table,"detector_offsets",[]),"$path.detector_offsets"),
                  path=geometry, potassium, spike_eof=spike_policy(get(table,"spike_eof",nothing),"$path.spike_eof"), fit_space)
end
parse_jacobian(table) = choice(NONLINEAR_JACOBIANS, get(table, "jacobian", "analytic"), "solver.jacobian")
parse_interpolation(table) = haskey(table,"spectral_interpolation") ?
    choice(SPECTRAL_INTERPOLANTS, table["spectral_interpolation"], "spectral_interpolation") : DEFAULT_SPECTRAL_INTERPOLANT
parse_absco_interpolation(table) = haskey(table,"absco_interpolation") ?
    choice(ABSCO_INTERPOLATIONS, table["absco_interpolation"], "absco_interpolation") : DEFAULT_ABSCO_INTERPOLATION

function parse_solver(table)
    fields(table, ("algorithm", "max_iter", "tolerance", "jacobian", "acceptance", "acceptance_decrement_bound", REDUCED_CHI2_CEILING_KEY), "solver")
    algorithm = choice(SOLVERS, get(table, "algorithm", "safeguarded_gauss_newton"), "solver.algorithm")
    iterations = get(table, "max_iter", DEFAULT_SOLVER_MAX_ITERATIONS)
    tolerance = real_number(get(table,"tolerance",DEFAULT_SOLVER_TOLERANCE),"solver.tolerance")
    iterations isa Integer && iterations > 0 && isfinite(tolerance) && tolerance > 0 ||
        throw(ArgumentError("invalid solver.max_iter or solver.tolerance"))
    return algorithm(max_iter=iterations, tol=tolerance)
end

Recipe(table::AbstractDict; directory=pwd()) = build_recipe(table,directory,nothing)

function dictionary_recipe_snapshot(table,directory)
    supported = true
    io = IOBuffer()
    TOML.print(io,table;sorted=true) do _
        # Custom Julia providers can accept values without a TOML representation.
        supported = false
        return ""
    end
    return supported ? RecipeSnapshot(String(take!(io)),directory,nothing) : nothing
end

function build_recipe(table,directory,snapshot)
    fields(table, ("recipe_version", "windows", "states", "profiles", "solver", "spectroscopy", "solar", "radiative_transfer", "column_ratios", "cloud_screen",
                   "spectral_interpolation", "absco_interpolation"), "recipe")
    get(table, "recipe_version", nothing) === 1 || throw(ArgumentError("expected recipe_version = 1"))
    window_tables = required(table, "windows", "recipe")
    isempty(window_tables) && throw(ArgumentError("recipe.windows is empty"))
    profiles = Dict(id=>parse_profile(id,value,directory) for (id,value) in get(table,"profiles",Dict()))
    windows = Tuple(parse_window(id,expand_profile_names(window_tables[id],profiles)) for id in sort!(collect(keys(window_tables))))

    state_tables = get(table, "states", Dict())
    base = abspath(directory)
    source = isnothing(snapshot) ? dictionary_recipe_snapshot(table,base) : snapshot
    isdisjoint(keys(state_tables),keys(profiles)) || throw(ArgumentError("duplicate profile and state ID"))
    states = (Tuple(parse_state(id,options,base) for (id,options) in state_tables)...,
              (s for profile in values(profiles) for s in profile.states)...)

    algorithm = parse_solver(get(table, "solver", Dict()))
    providers = spectroscopy_config(get(table, "spectroscopy", Dict()), base)
    solar = solar_config(get(table, "solar", Dict()), base)
    radiative_transfer = haskey(table,"radiative_transfer") ?
        radiative_transfer_config(table["radiative_transfer"],base) : NonScattering()
    detection = Dict{String,PotassiumDetection}()
    for w in windows
        line = get(window_tables[w.id],"potassium",nothing)
        if !isnothing(line) && haskey(line,"detection")
            detection[w.id] = potassium_detection(line["detection"],"windows.$(w.id).potassium.detection")
        end
    end
    ratios = ColumnRatio[parse_column_ratio(id,t) for (id,t) in sort!(collect(get(table,"column_ratios",Dict()));by=first)]
    cloud = haskey(table,"cloud_screen") ? parse_cloud_screen(table["cloud_screen"]) : nothing
    return assemble_model(windows,states,algorithm,providers,solar,detection,source,radiative_transfer,ratios,cloud;
                          nonlinear_jacobian=parse_jacobian(get(table, "solver", Dict())), spectral_interpolant=parse_interpolation(table),
                          absco_interpolation=parse_absco_interpolation(table),
                          acceptance=parse_acceptance(get(table, "solver", Dict())))
end

"""Read a version-1 recipe, resolving input paths relative to its TOML file. An error names the file."""
function read_recipe(path)
    absolute = abspath(path)
    isfile(absolute) || throw(ArgumentError("the recipe file $absolute does not exist"))
    text = read(absolute,String)
    table = TOML.tryparse(text)
    if table isa TOML.ParserError
        table.filepath = absolute
        throw(table)
    end
    directory = dirname(absolute)
    return reading_toml(() -> build_recipe(table,directory,RecipeSnapshot(text,directory,absolute)),absolute)
end
