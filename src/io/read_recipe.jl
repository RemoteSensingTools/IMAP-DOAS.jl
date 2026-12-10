function fields(table, allowed, path)
    table isa AbstractDict || throw(ArgumentError("$path must be a table"))
    for key in keys(table)
        key in allowed || throw(ArgumentError("unknown field $path.$key"))
    end
    return table
end

function required(table, key, path)
    get(table, key) do
        throw(ArgumentError("missing $path.$key"))
    end
end

function choice(options, key, path)
    get(options, key) do
        throw(ArgumentError("invalid $path = $(repr(key)); expected one of $(join(keys(options), ", "))"))
    end
end

function interval(values, path)
    values isa Union{Tuple,AbstractVector} && length(values) == 2 &&
        all(x -> x isa Real, values) ||
        throw(ArgumentError("$path must contain increasing lower and upper bounds"))
    lower, upper = Float64(values[1]), Float64(values[2])
    lower < upper || throw(ArgumentError("$path must contain increasing lower and upper bounds"))
    return lower, upper
end

function distinct_names(values, path)
    values isa Union{Tuple,AbstractVector} && all(x -> x isa Union{Symbol,AbstractString}, values) ||
        throw(ArgumentError("$path must contain distinct names"))
    names = String[String(value) for value in values]
    allunique(names) || throw(ArgumentError("$path must contain distinct names"))
    return names
end

const STATE_KINDS = Dict(
    "scale" => GasScale(),
    "log_scale" => GasLogScale(),
    "relative_sif" => RelativeSIF(),
    "shift" => Shift(),
    "wavelength_calibration" => WavelengthCalibration,
    "solar_stretch" => SolarStretch(),
    "residual_solar_velocity" => ResidualSolarVelocity(),
    "potassium_width" => PotassiumWidth(),
    "reflector_pressure" => ReflectorPressure(),
    "effective_oxygen_path_pressure" => EffectiveOxygenPath,
)
"""
    state_kind_label(kind)

Product label of a nonlinear state kind (the `kinds` dataset), in snake case:
the recipe `kind` name, or for kinds built from other recipe keys, the name of
that construction. Labels are defined per kind type by `kind_label`, so a new
state kind (including one defined outside the package) adds a
`kind_label(::Type{NewKind})` method; a kind without one is a `MethodError`.
"""
state_kind_label(kind::StateKind) = kind_label(typeof(kind))
kind_label(::Type{GasScale}) = "scale"
kind_label(::Type{GasLogScale}) = "log_scale"
kind_label(::Type{RelativeSIF}) = "relative_sif"
kind_label(::Type{Shift}) = "shift"
kind_label(::Type{WavelengthCalibration}) = "wavelength_calibration"
kind_label(::Type{SolarStretch}) = "solar_stretch"
kind_label(::Type{ResidualSolarVelocity}) = "residual_solar_velocity"
kind_label(::Type{PotassiumWidth}) = "potassium_width"
kind_label(::Type{ReflectorPressure{PhysicalReflectorPressure}}) = "reflector_pressure"
kind_label(::Type{ReflectorPressure{EffectiveOxygenPath}}) = "effective_oxygen_path_pressure"
kind_label(::Type{ProfileMode}) = "profile_mode"
kind_label(::Type{ArchivedOCOSubcolumn}) = "archived_oco_subcolumn"
const CONTINUUM_PLACEMENTS = Dict("pre_ils" => BeforeILS(), "post_ils" => AfterILS())
const FIT_SPACES = Dict("radiance" => RadianceSpace(), "log_radiance" => LogRadianceSpace())
const EMISSION_PLANES = Dict("none" => NoEmission(), "apparent" => ApparentSIF(), "surface" => SurfaceSIF())
const RESPONSE_SOURCES = Dict("prepared" => PreparedResponse(), "measured" => MeasuredResponse())
const OPTICAL_PATHS = Dict("reflected_sun" => ReflectedSun(), "direct_sun" => DirectSun())
const SOLVERS = Dict("safeguarded_gauss_newton" => OE.SafeguardedGaussNewton, "gauss_newton" => OE.GaussNewton)
const BACKENDS = Dict("cpu" => CPU(), "cuda" => NVIDIA(), "cuda_footprint" => NVIDIA(footprint_convolution=true))
const PRECISIONS = Dict("Float32" => Float32, "Float64" => Float64)
function parse_state(id, table, directory=pwd())
    path = "states.$id"
    fields(table, ("kind", "order", "unit", "mean", "sigma", "lower", "upper", "species", "prior", "sequence",
                   "pressure_hpa", "walk_sigma", "accept_chi2", "step", "maximum_pressure_factor", "first_guess"), path)
    kind = choice(STATE_KINDS, required(table, "kind", path), "$path.kind")
    if kind === EffectiveOxygenPath
        kind = ReflectorPressure(EffectiveOxygenPath(get(table,"maximum_pressure_factor",1.3)))
    elseif haskey(table,"maximum_pressure_factor")
        throw(ArgumentError("$path.maximum_pressure_factor requires kind = \"effective_oxygen_path_pressure\""))
    end
    if kind === WavelengthCalibration
        kind = WavelengthCalibration(required(table,"order",path))
    elseif haskey(table,"order")
        throw(ArgumentError("$path.order requires kind = \"wavelength_calibration\""))
    end
    species, pressure = state_profile(kind,get(table,"species",nothing),get(table,"pressure_hpa",nothing),path)
    defaults = state_defaults(kind)
    unit = get(table,"unit",defaults.unit)
    lower = Float64(get(table, "lower", defaults.lower))
    upper = Float64(get(table, "upper", Inf))
    step = get(table,"step",defaults.step)

    legacy = !haskey(table,"prior")
    prior = if legacy
        default = default_state_prior(kind)
        mean = Float64(default isa GaussianPrior ? get(table,"mean",default.center.value) : required(table,"mean",path))
        sigma = Float64(default isa GaussianPrior ? get(table,"sigma",default.uncertainty.value) : required(table,"sigma",path))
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
        walk_sigma = Float64(get(table,"walk_sigma",Inf))
        accept_chi2 = Float64(get(table,"accept_chi2",Inf))
        walk_sigma > 0 && accept_chi2 > 0 || throw(ArgumentError("invalid $path.walk_sigma or accept_chi2"))
        isinf(walk_sigma) ? Independent(accept_chi2,nothing) : PreviousAccepted(walk_sigma,accept_chi2)
    end
    return checked_state(id,kind,species,unit,pressure,prior,sequence,legacy,lower,upper,step,parse_first_guess(table,path))
end

function parse_potassium(table, path)
    fields(table, ("center_nm", "gaussian_hwhm_nm", "lorentz_hwhm_nm", "plane", "fire_only", "detection"), path)
    # The D1 line center is a vacuum wavelength in the terrestrial rest frame.
    center = Float64(get(table,"center_nm",770.108))
    g = Float64(required(table,"gaussian_hwhm_nm",path))
    l = Float64(required(table,"lorentz_hwhm_nm",path))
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
        fp = tryparse(Int,key)
        !isnothing(fp) && 1 <= fp <= 8 && string(fp) == key ||
            throw(ArgumentError("$name.footprints requires OCO footprint IDs 1 through 8"))
        policy[fp] = spike_pixels(ids,"$name.footprints.$key")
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
    return Window(id; range_nm=bounds, reference_nm=get(table,"reference_nm",nothing),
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
    iterations = get(table, "max_iter", 20)
    tolerance = Float64(get(table, "tolerance", 1e-4))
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

"""Read a version-1 recipe, resolving input paths relative to its TOML file."""
function read_recipe(path)
    absolute = abspath(path)
    text = read(absolute,String)
    table = TOML.tryparse(text)
    if table isa TOML.ParserError
        table.filepath = absolute
        throw(table)
    end
    directory = dirname(absolute)
    return build_recipe(table,directory,RecipeSnapshot(text,directory,absolute))
end
