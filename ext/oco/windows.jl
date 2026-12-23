# One native OCO sounding as the fields of a prepared window: detector pixels and noise,
# measured response, Doppler geometry, the native or archived atmosphere and gas priors.

# Native OCO L1B radiances are photons s⁻¹ m⁻² sr⁻¹ µm⁻¹. Met specific humidity
# is mass H₂O / mass moist air. The scene uses vertical molecules cm⁻² and
# separate geometric air masses, so each atmospheric path is applied once.
function native_atmosphere(::I.HydrostaticOCOAtmosphere, obs, coordinates)
    p = Float64.(obs.pressure_hpa)
    edges = Float64.(obs.pressure_edges_hpa)
    t = Float64.(obs.temperature_k)
    q = Float64.(obs.specific_humidity)
    n = length(p)
    n == length(t) == length(q) && length(edges) == n+1 ||
        throw(DimensionMismatch("OCO meteorology profiles and layer edges"))
    n > 0 && all(isfinite,edges) && first(edges) >= 0 && all(>(0),diff(edges)) &&
        all(i -> edges[i] <= p[i] <= edges[i+1], eachindex(p)) &&
        all(x -> isfinite(x) && first(I.MET_TEMPERATURE_LIMITS_K) < x < last(I.MET_TEMPERATURE_LIMITS_K), t) &&
        all(x -> 0 <= x < 1, q) ||
        throw(I.InvalidSounding(:invalid_meteorology))
    I.valid_location(coordinates.latitude,coordinates.altitude) || throw(I.InvalidSounding(:invalid_geometry))
    layer_mass = I.hydrostatic_moist_masses(edges,t,q,coordinates.latitude,coordinates.altitude)       # kg moist air m⁻²
    dry = I.dry_molecular_column.(layer_mass,q)
    water_mass = q .* layer_mass
    context = I.GasProfileContext(q,get(obs,:humidity_field,I.OCO_MET_HUMIDITY_FIELD);pressure_hpa=p)
    water_dry = I.native_gas_estimate(I.NATIVE_WATER_INPUT,I.GasVMR("H2O"),context).value
    full_level_pressure = get(obs,:oco_full_level_pressure_hpa,p)
    return (; p, edges, t, dry, context, water_dry, full_level_pressure, water_wet=water_dry ./ (1 .+ water_dry),
              water_kg_m2=sum(water_mass))
end

"""
    atmosphere_key(atmosphere, band)

The key under which a sounding's native atmosphere is built once and shared by
its windows: the band, since the hydrostatic atmosphere uses each band's Met
surface pressure, or one key for all bands, since the archive integrates one
atmosphere using the Met band-mean surface pressure.
"""
atmosphere_key(::I.HydrostaticOCOAtmosphere, band) = band
atmosphere_key(::I.ArchivedOCOAtmosphere, band) = 0

"""Whether the native atmosphere supplies the water profile (the archived v42_4 dry and wet mole fractions) instead of the H₂O binding's estimate."""
supplies_water(::I.HydrostaticOCOAtmosphere) = false
supplies_water(::I.ArchivedOCOAtmosphere) = true

function native_atmosphere(::I.ArchivedOCOAtmosphere, obs, coordinates)
    p, t, q = obs.pressure_hpa, obs.temperature_k, obs.specific_humidity
    n = length(p)
    latitude, altitude = coordinates.latitude, coordinates.altitude
    water_factor = I.ARCHIVE_WET_MOLE_FRACTION_PER_SPECIFIC_HUMIDITY
    I.valid_location(latitude,altitude) || throw(I.InvalidSounding(:invalid_geometry))
    all(x -> first(I.MET_TEMPERATURE_LIMITS_K) < x < last(I.MET_TEMPERATURE_LIMITS_K),t) &&
        all(x -> 0 <= x < inv(water_factor),q) ||
        throw(I.InvalidSounding(:invalid_meteorology))

    # CAtmosStateOCO.cpp reconstructs the interfaces from the Met centers.
    # It applies the top integration cutoff after evaluating the recurrence.
    edges = zeros(n+1)
    for k in 1:n-1
        edges[k+1] = 2p[k] - edges[k]
    end
    edges[1] = I.ARCHIVE_TOP_EDGE_HPA
    edges[end] = obs.surface_pressure_hpa
    all(x -> isfinite(x) && x > 0,edges) || throw(I.InvalidSounding(:invalid_meteorology))

    sin_lat_squared = sind(latitude)^2
    gravity_surface = I.ARCHIVE_EQUATORIAL_GRAVITY_M_S2 *
        (1 + I.ARCHIVE_GRAVITY_SIN2_LATITUDE * sin_lat_squared - I.ARCHIVE_GRAVITY_SIN2_TWICE_LATITUDE * sind(2latitude)^2)
    radius_a, radius_b = I.ARCHIVE_EARTH_RADIUS_DIVISOR
    earth_radius = I.ARCHIVE_EARTH_RADIUS_M / (radius_a - radius_b * sin_lat_squared)
    dry, water = zeros(n), zeros(n)
    water_wet = water_factor .* q
    height = altitude
    for k in n:-1:1
        gravity = gravity_surface * (earth_radius / (earth_radius + height))^2
        dz = (I.ARCHIVE_DRY_AIR_GAS_CONSTANT_J_KG_K * t[k] * (1 + I.ARCHIVE_VIRTUAL_TEMPERATURE_FACTOR*q[k]) / gravity) * log(edges[k+1] / edges[k])
        height += dz
        # Keep signed quadrature increments when a recursive interface reverses.
        molecules = (I.PASCAL_PER_HECTOPASCAL*p[k] * I.ARCHIVE_AVOGADRO_PER_MOL / (I.ARCHIVE_GAS_CONSTANT_J_MOL_K * t[k] * I.SQUARE_CM_PER_SQUARE_M)) * dz
        dry[k] = (1 - water_wet[k]) * molecules
        water[k] = water_wet[k] * molecules
    end
    all(isfinite,dry) && all(isfinite,water) && sum(dry)>0 && sum(water)>=0 ||
        throw(I.InvalidSounding(:invalid_meteorology))
    humidity_field = get(obs,:humidity_field,I.OCO_MET_HUMIDITY_FIELD)
    context = I.GasProfileContext(q,humidity_field;pressure_hpa=p)
    water_dry = water_wet ./ (1 .- water_wet)
    water_kg_m2 = sum(water) * (I.SQUARE_CM_PER_SQUARE_M * I.ARCHIVE_WATER_MOLAR_MASS_KG_MOL / I.ARCHIVE_AVOGADRO_PER_MOL)
    water_origin = I.archived_oco_water_origin(humidity_field)
    return (; p,edges,t,dry,context,water_dry,water_wet,water_kg_m2,water_origin,full_level_pressure=p)
end

function native_geometry(obs,model)
    s, v = obs.solar_zenith, obs.viewing_zenith
    0 <= s < 90 && 0 <= v < 90 || throw(I.InvalidSounding(:invalid_geometry))
    I.within_solar_range(model,s) || throw(I.InvalidSounding(:solar_zenith_limit))
    context = I.OCOGeometryContext(obs.spacecraft_velocity,obs.solar_velocity)
    earth, solar = I.SpacecraftLOSVelocity(), I.SolarRelativeVelocity()
    spacecraft_m_s = I.estimate(I.NATIVE_GEOMETRY_INPUT,earth,context).value
    solar_m_s = I.estimate(I.NATIVE_GEOMETRY_INPUT,solar,context).value
    abs(spacecraft_m_s) <= I.MAX_SPACECRAFT_LOS_VELOCITY_M_S && abs(solar_m_s) <= I.MAX_SOLAR_RELATIVE_VELOCITY_M_S ||
        throw(I.InvalidSounding(:invalid_velocity))
    return (; incident=I.slant_air_mass(model,s), viewing=I.slant_air_mass(model,v), telluric=I.doppler_factor(earth,spacecraft_m_s),
              solar=I.doppler_factor(solar,solar_m_s))
end

function native_band_number(window, read_band, bands)
    lo, hi = window.range_nm
    matches = filter(collect(bands)) do band
        wave = read_band(band).wave_nm
        first(wave) <= hi && lo <= last(wave)
    end
    length(matches) == 1 ||
        throw(ArgumentError("window $(window.id) overlaps $(length(matches)) available OCO detector bands"))
    return only(matches)
end

# The typed native window input (`NativeWindowInput`) and its prepared detector
# response serve the non-scattering design with a built-in solar source; any
# other combination receives the window as a generic scene `Dict`.
"""Whether `transport` uses the typed native window input; a cached detector response is shared only then."""
native_transport(::I.NonScattering) = true
native_transport(::I.AbstractRadiativeTransfer) = false
"""Whether a window's instrument response is one the native reader prepares and can cache: the scene matrix or a measured ILS."""
native_response(::Union{I.PreparedResponse,I.MeasuredResponse}) = true
native_response(instrument) = false
"""Whether a solar source is one of the package's own, which the typed native window input supports."""
native_solar(::Union{I.PreparedSolar,I.ToonSolar,I.TabulatedSolar,I.SolarBands,I.SolarSplineBands}) = true
native_solar(::I.SolarSource) = false
"""Whether `native_windows` returns a window as the typed `NativeWindowInput` rather than a generic `Dict`."""
typed_native_window(transport,solar,instrument) =
    native_transport(transport) && native_solar(solar) && native_response(instrument)

function native_detector(window, input, read_band, bands, footprint,precision;
                         cache_instrument_response=false,measure=I.unmeasured,backend=I.CPU())
    lo,hi = window.range_nm
    number = native_band_number(window,read_band,bands)
    b = read_band(number)
    mapped = get(input.detector_pixels, window.id, nothing)
    candidates = if isnothing(mapped)
        get(input.pixel_ranges, window.id, eachindex(b.wave_nm))
    else
        get(mapped,footprint) do
            mapped[0]
        end
    end
    checkbounds(Bool,b.wave_nm,candidates) || throw(ArgumentError("pixel range outside OCO band $number"))
    pixels = isnothing(mapped) ? [i for i in candidates if lo <= b.wave_nm[i] <= hi] : collect(candidates)
    if !isnothing(mapped) && !(b.wave_nm[first(pixels)] <= hi && lo <= b.wave_nm[last(pixels)])
        throw(ArgumentError("fixed pixels for $(window.id) do not overlap the nominal wavelength interval"))
    end
    isempty(pixels) && throw(ArgumentError("window $(window.id) contains no native detector centers"))
    detector_nm = Float64.(b.wave_nm[pixels])
    delta = Float64.(b.delta_nm[:,pixels])
    ils = Float64.(b.ils[:,pixels])
    # Compact ILS conservatively integrates the symmetric support implied by
    # each channel's measured offsets, even when the tabulated wings are asymmetric.
    widths = max.(abs.(delta[1,:]), abs.(delta[end,:]))
    step = I.grid_spacing(input,window)
    isfinite(step) && step > 0 || throw(ArgumentError("native OCO grid_step_nm must be finite and positive"))
    first_bin = floor(Int, minimum(detector_nm .- widths) / step) - 1
    last_bin = ceil(Int, maximum(detector_nm .+ widths) / step) + 1
    wavelength = collect(first_bin:last_bin) .* step
    op = IO.prepare_compact_ils(wavelength, detector_nm, ils, delta)
    normalized = I.NormalizedILS(precision.(I.response_matrix(op)))
    response = cache_instrument_response && native_response(window.instrument) ?
        cached_native_response(backend,window,normalized,wavelength,detector_nm,precision,measure) : normalized
    excluded = I.excluded(input.excluded_detector_pixels,number,footprint,pixels)
    return (; number, pixels, excluded, fixed_detector_pixels=!isnothing(mapped), detector_nm, wavelength, response)
end

"""
    cached_native_response(backend, window, normalized, wavelength, detector_nm, precision, measure)

The read-only response of one footprint and window that the run's soundings
share. A device backend convolves with its own copy of the matrix, made by
`backend_response` when a design first uses it; the CPU convolves with the
operator prepared here once.
"""
cached_native_response(backend,window,normalized,wavelength,detector_nm,precision,measure) =
    I.CachedNativeResponse(normalized.matrix,normalized.matrix)
function cached_native_response(::I.CPU,window,normalized,wavelength,detector_nm,precision,measure)
    measure(:prepare_instrument_operator) do
        ref = I.window_center_nm(window)
        λ, d = precision.(wavelength .- ref), precision.(detector_nm .- ref)
        ready = I.backend_response(I.CPU(),window.instrument,normalized.matrix,λ,d)
        I.CachedNativeResponse(normalized.matrix,ready)
    end
end

# Whether a detector pixel can carry weight: never one the run excludes, whatever its L1B flag.
# The archived early-A-band SIF window used nominal noise on spatial-flagged pixels.
native_pixel_eligible(excluded,flag,pixel,band,quality) = !excluded &&
    (iszero(flag) || (I.keeps_early_o2_spatial_flag(quality) && band == I.OCO_O2_BAND &&
                      pixel <= I.ARCHIVE_EARLY_O2_SPATIAL_PIXELS && flag == I.OCO_SPATIAL_ONLY_FLAG))

# Fixed native fields keep their types through the scene reader. String paths
# remain available to physical providers and to the dictionary adapter used by examples.
struct NativeWindowInput{F,V,B,O} <: AbstractDict{String,Any}
    fields::F
    vmr::V
    broadeners::B
    origins::O
    priors::Dict{String,Float64}
end

@inline function I.sample(g::NativeWindowInput,key::Symbol)
    value = getproperty(g.fields,key)
    isnothing(value) && throw(KeyError(key))
    return value
end
@inline I.has_sample(g::NativeWindowInput,key::Symbol) = hasproperty(g.fields,key) && !isnothing(getproperty(g.fields,key))
@inline function I.optional(g::NativeWindowInput,key::Symbol,default)
    value = get(g.fields,key,nothing)
    return isnothing(value) ? default : value
end
@inline I.quantity(g::NativeWindowInput,key::Symbol,default) = I.optional(g,key,default)

function Base.getindex(g::NativeWindowInput,key::AbstractString)
    name = Symbol(key)
    hasproperty(g.fields,name) && return I.sample(g,name)
    startswith(key,"prior_vmr/") && return g.vmr[chopprefix(key,"prior_vmr/")]
    startswith(key,"broadener_vmr/") && return g.broadeners[chopprefix(key,"broadener_vmr/")]
    startswith(key,"prior_vmr_origin/") && return g.origins[chopprefix(key,"prior_vmr_origin/")]
    return g.priors[key]
end
function Base.haskey(g::NativeWindowInput,key::AbstractString)
    name = Symbol(key)
    hasproperty(g.fields,name) && return I.has_sample(g,name)
    startswith(key,"prior_vmr/") && return haskey(g.vmr,chopprefix(key,"prior_vmr/"))
    startswith(key,"broadener_vmr/") && return haskey(g.broadeners,chopprefix(key,"broadener_vmr/"))
    startswith(key,"prior_vmr_origin/") && return haskey(g.origins,chopprefix(key,"prior_vmr_origin/"))
    return haskey(g.priors,key)
end

Base.get(g::NativeWindowInput,key::AbstractString,default) = haskey(g,key) ? g[key] : default
Base.get(default::Union{Function,Type},g::NativeWindowInput,key::AbstractString) = haskey(g,key) ? g[key] : default()

native_input_entries(g::NativeWindowInput) = Iterators.flatten((
    (String(k)=>v for (k,v) in pairs(g.fields) if !isnothing(v)),
    ("prior_vmr/"*k=>v for (k,v) in g.vmr),
    ("broadener_vmr/"*k=>v for (k,v) in g.broadeners),
    ("prior_vmr_origin/"*k=>v for (k,v) in g.origins),g.priors))
Base.iterate(g::NativeWindowInput,state...) = iterate(native_input_entries(g),state...)
Base.length(g::NativeWindowInput) = count(!isnothing,values(g.fields)) + length(g.vmr) + length(g.broadeners) + length(g.origins) + length(g.priors)
# The stored vector itself: `wavelength_nm` and `detector_nm` are shared by every sounding
# of a footprint and are only read. Preparation slots key the centered fine grid by this vector's
# identity (`FootprintGrid`), so writing to it would leave later scenes a stale grid.
I.grid(g::NativeWindowInput,key::Symbol; min_length=2) = I.checked_grid(I.sample(g,key)::Vector{Float64},key,min_length)
I.wavelength_grid_sharing(::NativeWindowInput) = I.FootprintGrid()
# Native OCO input carries no `optical_depth_quadratic`, so the layer
# curvature of its deferred reflector windows is zero and stays unstored.
function I.deferred_curvature(::Type{T},g::NativeWindowInput,gases,samples,layers,met) where T
    any(gas -> haskey(g,"optical_depth_quadratic/$gas"),gases) &&
        throw(ArgumentError("native OCO input has no optical_depth_quadratic; its deferred layer curvature is zero"))
    return I.ZeroLayerCurvature{T}(samples,layers)
end
I.scene_vmr_origin(g::NativeWindowInput,gas) = get(g.origins,gas,nothing)
I.scene_prior_field(g::NativeWindowInput,key) = g.priors[key]
I.scene_prior_field(g::NativeWindowInput,key,default) = get(g.priors,key,default)
I.response_input(g::NativeWindowInput) = g.fields.response
I.prepared_vmr(g::NativeWindowInput,gas) = g.vmr[gas]
I.has_prepared_vmr(g::NativeWindowInput,gas) = haskey(g.vmr,gas)
I.scene_broadener(g::NativeWindowInput,gas) = get(g.broadeners,gas,nothing)
I.window_spectroscopy(g::NativeWindowInput,sources,gas) = sources.spectroscopy[gas]

function I.use_float32_layer_depth(::I.CPU,::Type{Float32},
        provider::I.BuiltInCrossSectionModel,::NativeWindowInput)
    return provider.architecture isa I.AA.CPU
end
function I.prepared_doppler_factors(g::NativeWindowInput,n)
    earth = I.per_sounding(g.fields.telluric_doppler_factor,n,Float64)
    solar = I.per_sounding(g.fields.solar_doppler_factor,n,Float64)
    return earth, earth .* solar
end

native_window(args...;kwargs...) = Dict{String,Any}(native_window_input(args...;kwargs...))

# Built-in OCO priors supply Float64 layer vectors and text provenance.
# Custom providers can supply different arrays and structured provenance.
const NativeBuiltinGasSource = Union{I.Specified,I.PhysicalEstimate{I.OCOMeteorology},
    I.PhysicalEstimate{I.DefaultDryOxygen},I.PhysicalEstimate{I.PressureTableVMR}}

native_builtin_binding(gas) = gas.binding.source isa NativeBuiltinGasSource &&
    (isnothing(gas.parent) || gas.parent.binding.source isa NativeBuiltinGasSource)

native_gas_maps(::Val{true}) =
    (Dict{String,Vector{Float64}}(), Dict{String,Vector{Float64}}(), Dict{String,String}())
native_gas_maps(::Val{false}) =
    (Dict{String,AbstractVector}(), Dict{String,AbstractVector}(), Dict{String,Union{AbstractString,NamedTuple}}())

pack_native_gas_maps(::Val{true}, maps) = maps
pack_native_gas_maps(::Val{false}, maps) = map(I.concrete_values,maps)
native_water_origin(::Val{true},atm) = atm.water_origin::String
native_water_origin(::Val{false},atm) = atm.water_origin

native_absorbers(window,states) = union(window.fixed_gases, String[s.species for s in states if !isempty(s.species)])

"""Resolve this window’s fitted states and gas providers once. Profiles use each sounding’s meteorology."""
function native_window_metadata(recipe,input,window;typed_gas_maps=false)
    states = I.window_states(recipe,window)
    gases = native_absorbers(window,states)
    gas_bindings = Tuple(map(gases) do species
        provider = recipe.spectroscopy[species]
        target = I.GasVMR(species)
        binding = I.native_gas_input(input.gas_vmr,target)
        isotope = provider isa I.HitranLines ? I.isotope_for_id(species) : nothing
        parent = if isnothing(isotope)
            nothing
        else
            parent_target = I.GasVMR(I.gas_id(isotope.gas))
            (;target=parent_target, binding=I.native_gas_input(input.gas_vmr,parent_target))
        end
        (;species,provider,target,binding,parent)
    end)
    reflectors = filter(s -> s.kind isa I.ReflectorPressure,states)
    gas_storage = Val(typed_gas_maps && all(native_builtin_binding,gas_bindings))
    return (;states,reflectors,gas_bindings,gas_storage)
end

const NativeOptionalWindowFields = @NamedTuple{
    oco_atmosphere::Union{Nothing,String},
    oco_full_level_pressure_hpa::Union{Nothing,Vector{Float64}},
    spike_eof_score::Union{Nothing,Vector{Float64}}}
native_optional_fields(::Val{true},fields) = NativeOptionalWindowFields(fields)
native_optional_fields(::Val{false},fields) = NamedTuple{fieldnames(NativeOptionalWindowFields)}(fields)

# Wavelength bounds (nm) of the telluric absorption grid of `native_window_input`
# for the detector wavelengths `λ` over the Doppler factors `doppler`, padded by
# the interpolation stencil's nodes at the largest grid spacing.
function native_gas_bounds(recipe,input,window,states,λ,doppler,precision)
    lower,upper = I.absorption_spectral_support(λ,window,states,s->s.upper,doppler,precision)
    padding = I.solar_padding_nodes(recipe.spectral_interpolant) * I.grid_spacing(input,window)
    return lower-padding, upper+padding
end

# Extreme telluric Doppler factors of a footprint's selected soundings with an
# accepted spacecraft velocity, or `nothing` when there are none.
function native_doppler_bounds(velocity,footprint,frames)
    row = velocity[footprint,:]
    earth = I.SpacecraftLOSVelocity()
    factors = Float64[]
    for frame in frames
        v = Float64(coalesce(row[frame],NaN))
        isfinite(v) && abs(v) <= I.MAX_SPACECRAFT_LOS_VELOCITY_M_S && push!(factors,I.doppler_factor(earth,v))
    end
    return isempty(factors) ? nothing : extrema(factors)
end

"""
Check once per footprint and window, before any sounding is read, that every
spectroscopy table covers the widest telluric absorption grid of the selected
soundings: all permitted detector calibrations, the extreme accepted Doppler
factors and the interpolation padding, with the recipe's ABSCO lookup. A table
that is too narrow is then a configuration error at the start of the run,
not a failure part way through an orbit.
"""
function check_native_coverage(recipe,input,orbit,frames,footprints,cache,sources,metadata,precision;
                               cache_instrument_response,measure,backend)
    for fp in footprints
        doppler = native_doppler_bounds(orbit.variables.geometry.spacecraft_velocity,fp,frames)
        isnothing(doppler) && continue
        for (window,window_metadata) in zip(recipe.windows,metadata)
            detector = get!(cache,(fp,window.id)) do
                native_detector(window,input,b->native_calibration(orbit,b,fp),native_bands(orbit),fp,precision;
                                cache_instrument_response,measure,backend)
            end
            bounds = native_gas_bounds(recipe,input,window,window_metadata.states,detector.wavelength,doppler,precision)
            I.check_window_coverage(sources,window,window_metadata.states,collect(bounds))
        end
    end
    return nothing
end

function native_window_input(recipe,input,window,detector,band,atm,geometry;precision=Float64)
    return native_window_input(recipe,input,window,detector,band,atm,geometry,
                               native_window_metadata(recipe,input,window);precision)
end

function native_window_input(recipe,input,window,detector,band,atm,geometry,metadata;precision=Float64)
    (;states,reflectors,gas_bindings,gas_storage) = metadata
    scale = Float64(band.radiance_scale)
    isfinite(scale) && scale > 0 || throw(I.InvalidSounding(:invalid_continuum))
    pixels = detector.pixels
    flags = band.flags[pixels]
    radiance = Float64.(band.radiance[pixels]) ./ scale
    noise = Float64.(band.noise[pixels]) ./ scale
    # Dark gas-band channels can have negative calibrated radiance after background subtraction.
    signed = I.keeps_signed_gas_radiance(input.detector_quality) && detector.number in I.OCO_GAS_BANDS &&
        I.accepts_signed_radiance(window.fit_space)
    for i in eachindex(noise)
        if !native_pixel_eligible(detector.excluded[i],flags[i],pixels[i],detector.number,input.detector_quality) ||
                !isfinite(radiance[i]) || (!signed && radiance[i] <= 0) || !(0 < noise[i] < Inf)
            noise[i] = Inf
        end
    end
    # The telluric rest grid spans all permitted detector calibrations and a
    # residual atmospheric velocity; the solar source additionally pads for
    # solar-specific Doppler and stretch.
    λ = detector.wavelength
    first_gas,last_gas = I.absorption_spectral_support(λ,window,states,s->s.upper,(geometry.telluric,),precision)
    count = ceil(Int, (last_gas-first_gas) / I.grid_spacing(input,window)) + 1
    # Keep the nodes the interpolation stencil reads beyond the support, at
    # the spacing of the unpadded grid, so samples at the ends never read held values.
    padding = I.solar_padding_nodes(recipe.spectral_interpolant)
    spacing = (last_gas-first_gas)/(count-1)
    gas_grid = collect(range(first_gas-padding*spacing,last_gas+padding*spacing; length=count+2padding))
    gas_storage isa Val{true} && (gas_grid = gas_grid::Vector{Float64})
    vmr, broadeners, origins = native_gas_maps(gas_storage)
    priors = Dict{String,Float64}()
    archived = supplies_water(input.atmosphere)
    full_level_pressure = any(state -> state.kind isa I.ArchivedOCOSubcolumn,states) ? atm.full_level_pressure : nothing
    map(gas_bindings) do gas
        (;species,provider,target,binding,parent) = gas
        background = I.native_gas_estimate(binding,target,atm.context)
        archived_water = species == "H2O" && archived
        fraction = archived_water ? atm.water_dry : background.value
        vmr[species] = fraction
        origins[species] = archived_water ? native_water_origin(gas_storage,atm) : background.origin
        if provider isa I.AbscoTable
            broadeners[species] = atm.water_wet
        elseif provider isa I.HitranLines
            # The isotopologue uses its parent molecule for self broadening.
            bulk = isnothing(parent) ? fraction :
                I.native_gas_estimate(parent.binding,parent.target,atm.context).value
            broadeners[species] = bulk ./ (1 .+ atm.water_dry)
        end
        return nothing
    end
    foreach(state -> native_reflector_prior!(priors,state,atm),reflectors)
    fields = (; wavelength_nm=λ,detector_nm=detector.detector_nm,detector_pixel=pixels,detector_flag=flags,
        native_band=detector.number,fixed_detector_pixels=detector.fixed_detector_pixels,response=detector.response,
        radiance,noise_sigma=noise,radiance_scale_photons=scale,absorption_wavelength_nm=gas_grid,
        pressure_hpa=atm.p,temperature_k=atm.t,pressure_edges_hpa=atm.edges,dry_air_column=atm.dry,
        surface_pressure_hpa=last(atm.edges),incident_airmass=geometry.incident,viewing_airmass=geometry.viewing,
        telluric_doppler_factor=geometry.telluric,solar_doppler_factor=geometry.solar,
        h2o_anchor_kg_m2=atm.water_kg_m2*(geometry.incident+geometry.viewing),noise_sigma_nominal=copy(noise),
        detector_usable=isfinite.(noise))
    optional = native_optional_fields(gas_storage,(
        archived ? I.atmosphere_name(input.atmosphere) : nothing,
        full_level_pressure, isnothing(band.spike) ? nothing : band.spike[pixels]))
    fields = merge(fields,optional)
    gas_maps = pack_native_gas_maps(gas_storage,(vmr,broadeners,origins))
    return NativeWindowInput(fields,gas_maps...,priors)
end

function native_reflector_prior!(priors,state::I.State{<:I.ReflectorPressure},atm)
    surface = last(atm.edges)
    upper = min(state.upper,I.reflector_limit(state.kind,surface))
    upper > state.lower || throw(I.InvalidSounding(:incompatible_surface_pressure))
    priors["prior_upper/$(state.id)"] = upper
    if I.effective_oxygen_path(state.kind)
        surface < upper < Inf && state.lower <= surface ||
            throw(I.InvalidSounding(:incompatible_effective_oxygen_pressure))
        priors["prior_mean/$(state.id)"] = surface
        return nothing
    end
    priors["prior_mean/$(state.id)"] = state.legacy_prior ? min(state.mean,upper) : upper
    return nothing
end

const NativeDetector{R} = @NamedTuple{number::Int,pixels::Vector{Int},excluded::BitVector,
    fixed_detector_pixels::Bool,detector_nm::Vector{Float64},wavelength::Vector{Float64},response::R}
const NativeResponseMatrix{T} = SparseMatrixCSC{T,Int}
const EditableDetector{T} = NativeDetector{I.NormalizedILS{NativeResponseMatrix{T}}}
const CachedDetector{T} = Union{EditableDetector{T},
    NativeDetector{I.CachedNativeResponse{NativeResponseMatrix{T},NativeResponseMatrix{T}}},
    NativeDetector{I.CachedNativeResponse{NativeResponseMatrix{T},CompactCPUResponse{T,Int}}}}

native_detector_cache(::Type{T},::Val{false}) where T = Dict{Tuple{Int,String},EditableDetector{T}}()
native_detector_cache(::Type{T},::Val{true}) where T = Dict{Tuple{Int,String},CachedDetector{T}}()

const NativeAtmosphere = @NamedTuple{p::Vector{Float64},edges::Vector{Float64},
    t::Vector{Float64},dry::Vector{Float64},context::I.GasProfileContext{Vector{Float64},Vector{Float64}},
    water_dry::Vector{Float64},full_level_pressure::Vector{Float64},water_wet::Vector{Float64},
    water_kg_m2::Float64,water_origin::Union{Nothing,String}}

function normalize_native_atmosphere(a)
    (;p,edges,t,dry,context,water_dry,full_level_pressure,water_wet,water_kg_m2) = a
    NativeAtmosphere((p,edges,t,dry,context,water_dry,full_level_pressure,water_wet,water_kg_m2,
                      get(a,:water_origin,nothing)))
end

function native_windows(recipe,input,orbit::NativeOCOOrbit,obs,cache,metadata;
                        precision=Float64,cache_instrument_response=false,measure=I.unmeasured,backend=I.CPU())
    fp,frame = obs.footprint,obs.frame
    F = eltype(orbit.variables.ils.flags)
    sound_bands = Dict{Int,NativeBand{F}}()
    atmospheres = Dict{Int,NativeAtmosphere}()
    native_windows(recipe,input,obs,b->native_band(orbit,b,fp,frame),cache;
        bands=native_bands(orbit),calibration_reader=b->native_calibration(orbit,b,fp),
        observation_reader=b->native_profile(orbit,fp,frame;band=b,atmosphere=input.atmosphere),
        precision,cache_instrument_response,measure,sound_bands,atmospheres,
        build_atmosphere=normalize_native_atmosphere,metadata,backend)
end

"""Build per-window inputs for one OCO sounding. The cache is local to this orbit/recipe."""
function native_windows(recipe, input, obs, band_reader, cache; bands=1:3,
                        calibration_reader=band_reader, observation_reader=(_ -> obs),precision=Float64,
                        cache_instrument_response=false,measure=I.unmeasured,backend=I.CPU(),
                        sound_bands=Dict{Int,Any}(),atmospheres=Dict{Int,NamedTuple}(),
                        build_atmosphere=identity,
                        metadata=map(w -> native_window_metadata(recipe,input,w),recipe.windows))
    geometry = native_geometry(obs,input.geometry)
    # A sounding can use several windows in one band. Read its radiance only once.
    read_band(n) = get!(() -> band_reader(n), sound_bands, n)
    return map(recipe.windows,metadata) do window,window_metadata
        detector = get!(cache, (obs.footprint, window.id)) do
            native_detector(window,input,calibration_reader,bands,obs.footprint,precision;
                            cache_instrument_response,measure,backend)
        end
        atm = get!(atmospheres,atmosphere_key(input.atmosphere,detector.number)) do
            build_atmosphere(native_atmosphere(input.atmosphere,observation_reader(detector.number),obs))
        end
        input_window = native_window_input(recipe,input,window,detector,read_band(detector.number),atm,geometry,
                                           window_metadata;precision)
        return typed_native_window(recipe.radiative_transfer,recipe.solar,window.instrument) ?
            input_window : Dict{String,Any}(input_window)
    end
end
