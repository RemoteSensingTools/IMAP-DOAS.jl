# Solar sources (prepared, Toon line list, tabulated) and the solar table of a window on
# its rest-wavelength grid.

abstract type SolarSource end

"""Use the solar spectrum supplied with the scene."""
struct PreparedSolar <: SolarSource end

"""Synthesize the solar spectrum from a Toon line list with AtmosphericAbsorption.jl."""
struct ToonSolar <: SolarSource
    path::String
    disk_fraction::Float64
    line_margin_cm1::Float64
    function ToonSolar(path, disk_fraction, line_margin_cm1)
        0 <= disk_fraction <= 1 || throw(ArgumentError("solar.disk_fraction must be in [0, 1]"))
        line_margin_cm1 > 0 || throw(ArgumentError("solar.line_margin_cm1 must be positive"))
        return new(abspath(path),disk_fraction,line_margin_cm1)
    end
end
ToonSolar(path; disk_fraction=1, line_margin_cm1=Inf) = ToonSolar(path,disk_fraction,line_margin_cm1)

"""Read wavelength in nm and solar transmission from a two-column text file."""
struct TabulatedSolar <: SolarSource
    path::String
    sha256::String
    wavelength_nm::Vector{Float64}
    transmission::Vector{Float64}
end

"""A disk spectrum supplied in separate wavelength bands. Each file must cover a complete buffered fit window."""
struct SolarBands <: SolarSource
    tables::Vector{TabulatedSolar}
    function SolarBands(tables::AbstractVector{TabulatedSolar})
        isempty(tables) && throw(ArgumentError("solar.files requires at least one spectrum"))
        bands = sort(tables; by=t -> first(t.wavelength_nm))
        all(i -> last(bands[i-1].wavelength_nm) < first(bands[i].wavelength_nm), 2:length(bands)) ||
            throw(ArgumentError("solar bands must have disjoint wavelength ranges"))
        return new(bands)
    end
end

"""Spectral axis of an AtmosphericAbsorption solar spline file, parsed once when it is loaded."""
abstract type SolarSplineAxis end
struct WavelengthAxis <: SolarSplineAxis end
struct WavenumberAxis <: SolarSplineAxis end
const SOLAR_SPLINE_AXES = Dict(:wavelength_nm => WavelengthAxis(), :wavenumber_cm1 => WavenumberAxis())
solar_spline_axis(coordinate::Symbol) =
    get(() -> throw(ArgumentError("solar spline coordinate must be wavelength_nm or wavenumber_cm1")),SOLAR_SPLINE_AXES,coordinate)

# Wavelength bounds in nm of a spline band spanning `lo`–`hi` on its axis.
solar_bounds_nm(::WavelengthAxis,lo,hi) = (lo,hi)
solar_bounds_nm(::WavenumberAxis,lo,hi) = (nm_to_cm1(hi),nm_to_cm1(lo))
# Spline samples at wavelengths in nm. A reciprocal round trip at a closed
# endpoint can differ by one ulp, so wavenumbers are clamped to the spline grid.
solar_spline_coordinates(::WavelengthAxis,s,wavelength) = wavelength
solar_spline_coordinates(::WavenumberAxis,s,wavelength) =
    (clamp(nm_to_cm1(x),first(s.grid),last(s.grid)) for x in wavelength)

function solar_spline_samples(axis,s,wavelength,::Type{T}) where T
    coordinates = solar_spline_coordinates(axis,s,wavelength)
    return AA.solar_transmittance!(Vector{T}(undef,length(wavelength)),s,coordinates)
end

"""Load one or more disjoint AtmosphericAbsorption solar spline files for reuse across soundings."""
struct SolarSplineBands{B} <: SolarSource
    bands::Vector{B}
    function SolarSplineBands(paths::AbstractVector{<:AbstractString})
        isempty(paths) && throw(ArgumentError("solar.files requires at least one spectrum"))
        bands = map(paths) do path
            bytes = read(path)
            spectrum = AA.load_solar_transmission(IOBuffer(bytes))
            axis = solar_spline_axis(spectrum.coordinate)
            (; path=abspath(path), sha256=bytes2hex(sha256(bytes)), spectrum, axis, bounds_nm=solar_bounds_nm(axis,extrema(spectrum.grid)...))
        end
        sort!(bands; by=b -> first(b.bounds_nm))
        identity_fields = (:version, :source_sha256, :source_hash_kind, :disk_fraction, :line_margin, :interpolation)
        provenance(b) = map(k -> b.spectrum.metadata[k], identity_fields)
        all(b -> provenance(b) == provenance(first(bands)), bands) ||
            throw(ArgumentError("solar spline bands must share source provenance and disk parameters"))
        all(i -> last(bands[i-1].bounds_nm) < first(bands[i].bounds_nm), 2:length(bands)) ||
            throw(ArgumentError("solar spline bands must have disjoint wavelength ranges"))
        return new{eltype(bands)}(bands)
    end
end
SolarSplineBands(path::AbstractString) = SolarSplineBands([path])

struct ToonSpectrum{L}
    lines::L
    config::ToonSolar
end

solar_source_name(::SolarSplineBands) = "solar_spline"
solar_source_name(::PreparedSolar) = "prepared"
solar_source_name(::ToonSolar) = "toon"
solar_source_name(::Union{TabulatedSolar,SolarBands}) = "tabulated"

TabulatedSolar(path::AbstractString) = read_tabulated_solar(abspath(path))

function read_tabulated_solar(path)
    bytes = read(path)
    wavelength = Float64[]
    transmission = Float64[]
    for (index,line) in enumerate(eachline(IOBuffer(bytes)))
        columns = split(first(split(line, '#'; limit=2)))
        isempty(columns) && continue
        length(columns) == 2 || throw(ArgumentError("$path:$index requires wavelength_nm and transmission"))
        λ = tryparse(Float64, columns[1])
        t = tryparse(Float64, columns[2])
        if isnothing(λ) || !isfinite(λ) || λ <= 0 || (!isempty(wavelength) && λ <= last(wavelength))
            throw(ArgumentError("$path:$index requires finite, positive, strictly increasing wavelengths in nm"))
        end
        if isnothing(t) || !isfinite(t) || t < 0
            throw(ArgumentError("$path:$index requires finite, nonnegative solar transmission"))
        end
        push!(wavelength, λ)
        push!(transmission, t)
    end
    length(wavelength) >= 2 || throw(ArgumentError("$path requires at least two solar samples"))
    return TabulatedSolar(path, bytes2hex(sha256(bytes)), wavelength, transmission)
end

function solar_config(table, directory)
    fields(table, ("source", "file", "files", "disk_fraction", "line_margin_cm1"), "solar")
    source = get(table, "source", "prepared")
    if source == "prepared"
        any(key -> key != "source", keys(table)) &&
            throw(ArgumentError("solar file options require source = \"toon\" or \"tabulated\" or \"solar_spline\""))
        return PreparedSolar()
    end
    source in ("toon","tabulated","solar_spline") ||
        throw(ArgumentError("solar.source must be \"prepared\", \"toon\" or \"tabulated\" or \"solar_spline\""))
    if source in ("tabulated","solar_spline") && haskey(table,"files")
        fields(table, ("source", "files"), "solar")
        files = table["files"]
        files isa AbstractVector && all(p -> p isa AbstractString,files) ||
            throw(ArgumentError("solar.files requires an array of paths"))
        paths = String[joinpath(directory,p) for p in files]
        return source == "solar_spline" ? SolarSplineBands(paths) : SolarBands(TabulatedSolar.(paths))
    end
    haskey(table,"files") && throw(ArgumentError("solar.files requires a tabulated solar source"))
    path = normpath(joinpath(directory, required_text(table, "file", "solar")))
    if source in ("tabulated","solar_spline")
        fields(table, ("source", "file"), "solar")
        return source == "solar_spline" ? SolarSplineBands(path) : TabulatedSolar(path)
    end
    disk_fraction = real_number(get(table,"disk_fraction",1),"solar.disk_fraction")
    margin = real_number(get(table,"line_margin_cm1",Inf),"solar.line_margin_cm1")
    return ToonSolar(path, disk_fraction, margin)
end

prepare_solar(source::Union{PreparedSolar,TabulatedSolar,SolarBands,SolarSplineBands}) = source
prepare_solar(source::ToonSolar) = ToonSpectrum(AA.ToonLineList(source.path), source)

function solar_table(::PreparedSolar, data, window, wavelength, states, priors, doppler, ::Type{T}; interpolant=DEFAULT_SPECTRAL_INTERPOLANT,
                     scratch=nothing) where T
    solar_wavelength = has_sample(data,:solar_wavelength_nm) ? grid(data,:solar_wavelength_nm) : wavelength
    solar = scene_vector(T,sample(data,:solar))
    length(solar) == length(solar_wavelength) && all(isfinite, solar) ||
        throw(ArgumentError("solar table does not match its grid"))
    if any(s -> moves_solar_support(s.kind),states)
        if all(==(first(solar)),solar)
            # The table is constant for all queries, but fitted solar coordinates
            # must still be representable in the forward kernel's precision.
            solar_scale_limits(states,priors,T)
        else
            lower, upper = solar_spectral_support(wavelength,window,states,priors,doppler,T)
            first(solar_wavelength) <= lower && upper <= last(solar_wavelength) ||
                throw(ArgumentError("solar_wavelength_nm must cover the ILS grid over Doppler, wavelength calibration and solar stretch bounds"))
            check_spectral_support(solar_wavelength,(lower,upper),"solar_wavelength_nm";
                                   fixed=false,reach=stencil_reach(interpolant))
        end
    end
    return solar_wavelength, solar
end

function power_bounds(lo, hi, order)
    order == 0 && return (1.0,1.0)
    lower, upper = minmax(lo^order,hi^order)
    return iseven(order) && lo <= 0 <= hi ? (0.0,upper) : (lower,upper)
end

function product_bounds(a, b, f, g)
    return extrema((a*f,a*g,b*f,b*g))
end

# `calibration_term_bounds` (state_kinds.jl, after the state kind types) gives the
# bounds of each state's detector calibration term by its `detector_wavelength_role`.
function detector_calibration_bounds_nm(wavelength, window, states, upper_bound, ::Type{T}) where T
    center = window_center_nm(window)
    half = window_half_width_nm(window)
    left, right = first(wavelength)-center, last(wavelength)-center
    xlo = min(left/half,T(left)/T(half))
    xhi = max(right/half,T(right)/T(half))
    lower, upper = 0.0, 0.0
    min_slope, magnitude = 1.0, 0.0
    terms = 0
    for state in states
        term = calibration_term_bounds(detector_wavelength_role(state.kind),state,upper_bound,xlo,xhi,half,T)
        isnothing(term) && continue
        (; lo, hi) = term
        min_slope += term.slope
        terms += term.terms
        lower += lo
        upper += hi
        magnitude += max(abs(lo),abs(hi))
    end
    isfinite(lower) && isfinite(upper) ||
        throw(ArgumentError("wavelength calibration must be finite over the ILS grid for $(window.id)"))
    min_slope > 0 ||
        throw(ArgumentError("wavelength calibration bounds for $(window.id) must keep the mapping strictly monotonic over the fine ILS grid"))
    # Allow for signed products and summation, including cancellation across terms.
    margin = iszero(terms) || T === Float64 ? 0.0 : (terms+CALIBRATION_BOUND_EXTRA_ULPS)*eps(T)*magnitude
    return pm_to_nm(lower-margin), pm_to_nm(upper+margin)
end

function rest_support_margin(lower, upper, window, ::Type{T}) where T
    T === Float64 && return lower, upper
    center = window_center_nm(window)
    padding = REST_SUPPORT_ULPS*eps(T) * max(abs(lower-center),abs(upper-center))
    return lower-padding, upper+padding
end

function spectral_support(wavelength, window, states, upper_bound, doppler, ::Type{T}) where T
    # Each coefficient can reach either bound. Sum their individual extrema
    # over the full ILS grid before applying the fixed Doppler factors.
    shift_lower, shift_upper = detector_calibration_bounds_nm(wavelength,window,states,upper_bound,T)
    doppler_min, doppler_max = extrema(doppler)
    lower = (first(wavelength) + shift_lower) / doppler_max
    upper = (last(wavelength) + shift_upper) / doppler_min
    if calibrates_detector_grid(states)
        lower, upper = rest_support_margin(lower,upper,window,T)
    end
    0 < lower < upper && isfinite(upper) ||
        throw(ArgumentError("spectral support requires a finite positive wavelength grid"))

    return lower,upper
end

"""Whether a state of `states` moves the absorption wavelength (`moves_absorption_wavelength`)."""
shifts_absorption_wavelength(states) = any(state -> moves_absorption_wavelength(state.kind), states)

"""
    absorption_scale_limits(states, upper_bound, T) -> (lo, hi)

Bounds of the scale from the geometric telluric wavelength to the wavelength
at which the gas optical depths are sampled: those of the window's state that
moves the absorption wavelength (`moves_absorption_wavelength`), with upper bound
`upper_bound(state)`, or `(1, 1)` without one.
"""
function absorption_scale_limits(states,upper_bound,::Type{T}) where T
    for state in states
        moves_absorption_wavelength(state.kind) || continue
        return absorption_scale_limits(state.kind,state.lower,upper_bound(state),T)
    end
    return (1.0,1.0)
end

"""
    absorption_spectral_support(wavelength, window, states, upper_bound, doppler, T) -> (lower, upper)

Absolute wavelength interval (nm) at which the gas optical depths of the
window are sampled: the telluric `spectral_support` over the Doppler factors
`doppler`, scaled by the bounds of a residual atmospheric velocity
(`absorption_scale_limits`) and then padded for reduced precision. Without such
a state it is the telluric `spectral_support`.
"""
function absorption_spectral_support(wavelength, window, states, upper_bound, doppler, ::Type{T}) where T
    lower, upper = spectral_support(wavelength,window,states,upper_bound,doppler,T)
    lo, hi = absorption_scale_limits(states,upper_bound,T)
    isone(lo) && isone(hi) && return lower, upper
    return rest_support_margin(lo*lower,hi*upper,window,T)
end

function solar_scale_limits(states,priors,::Type{T}) where T
    for state in states
        state.kind isa SolarWavelengthState || continue
        return solar_scale_limits(state.kind,state.lower,priors[state.id].upper,T)
    end
    return (1.0,1.0)
end

function solar_spectral_support(wavelength, window, states, priors, doppler, ::Type{T}) where T
    lower, upper = spectral_support(wavelength,window,states,s->priors[s.id].upper,doppler,T)
    lo, hi = solar_scale_limits(states,priors,T)
    if !(isone(lo) && isone(hi))
        lower, upper = rest_support_margin(lo*lower,hi*upper,window,T)
    end
    0 < lower < upper < Inf ||
        throw(ArgumentError("solar spectral support requires finite positive solar stretch bounds"))
    return lower, upper
end

"""
    solar_padding_nodes(interpolant)

Solar nodes kept beyond the Float64 spectral support on each side: the reach
of the interpolation stencil, so samples inside the support never read the
clamped grid ends. A lower working precision widens the support only by
rounding margins of a few units in the last place, far below one node
spacing, so its support stays inside a solar grid that does not depend on the
working precision.
"""
solar_padding_nodes(interpolant) = maximum(stencil_reach(interpolant))

"""
    solar_grid_support(wavelength, window, states, priors, doppler, T) -> (lower, upper, working)

Float64 solar spectral support, independent of the working precision `T`,
and the support `working` that the forward kernel needs in `T`, which also
validates the state bounds in `T`. Solar grids are chosen from the first and
checked to cover the second, so Float32 and Float64 scenes share their solar
nodes.
"""
function solar_grid_support(wavelength, window, states, priors, doppler, ::Type{T}) where T
    lower, upper = solar_spectral_support(wavelength,window,states,priors,doppler,Float64)
    return lower, upper, solar_spectral_support(wavelength,window,states,priors,doppler,T)
end

function check_solar_grid_support(grid, working)
    first(grid) <= first(working) && last(working) <= last(grid) ||
        throw(ArgumentError("the solar grid does not cover the working-precision support $(working) nm"))
    return grid
end

function solar_table(source::Union{TabulatedSolar,SolarBands}, _data, window, wavelength, states, priors, doppler, ::Type{T};
                     interpolant=DEFAULT_SPECTRAL_INTERPOLANT,scratch=nothing) where T
    lower, upper, working = solar_grid_support(wavelength,window,states,priors,doppler,T)
    solar_wavelength, transmission = read_solar_band(source,lower,upper,T;padding=solar_padding_nodes(interpolant))
    check_solar_grid_support(solar_wavelength,working)
    return solar_wavelength, transmission
end

function read_solar_band(source::SolarBands,lower,upper,T;padding=solar_padding_nodes(DEFAULT_SPECTRAL_INTERPOLANT))
    for band in source.tables
        first(band.wavelength_nm) <= lower && upper <= last(band.wavelength_nm) &&
            return read_solar_band(band,lower,upper,T;padding)
    end
    throw(ArgumentError("no solar band covers the complete buffered interval $(lower)–$(upper) nm"))
end

function read_solar_band(source::TabulatedSolar,lower,upper,::Type{T};padding=solar_padding_nodes(DEFAULT_SPECTRAL_INTERPOLANT)) where T
    samples = source.wavelength_nm
    first(samples) <= lower && upper <= last(samples) ||
        throw(ArgumentError("tabulated solar spectrum $(source.path) must cover the ILS grid over Doppler, wavelength calibration and solar stretch bounds ($(lower)–$(upper) nm)"))
    # Keep `padding` samples beyond each bound: the interpolation scheme reads
    # them near the support, and a held end value in their place would bias it.
    left = searchsortedfirst(samples,lower)-padding
    right = searchsortedlast(samples,upper)+padding
    1 <= left && right <= length(samples) ||
        throw(ArgumentError("tabulated solar spectrum $(source.path) needs $padding samples beyond the buffered interval " *
                            "$(lower)–$(upper) nm for the spectral interpolation; extend the table"))
    transmission = T.(view(source.transmission,left:right))
    all(isfinite,transmission) ||
        throw(ArgumentError("tabulated solar transmission must be finite in $T precision"))
    return samples[left:right], transmission
end

check_centered_solar_grid(source, wavelength) = nothing
function check_centered_solar_grid(source::Union{TabulatedSolar,SolarBands}, wavelength)
    all(isfinite,wavelength) && all(i -> wavelength[i-1] < wavelength[i],2:length(wavelength)) ||
        throw(ArgumentError("tabulated solar wavelengths must be finite and strictly increasing in $(eltype(wavelength)) precision"))
    return nothing
end

function solar_table(source::Union{ToonSpectrum,SolarSplineBands}, data, window, wavelength, states, priors, doppler, ::Type{T};
                     interpolant=DEFAULT_SPECTRAL_INTERPOLANT,scratch=nothing) where T
    lower, upper, working = solar_grid_support(wavelength,window,states,priors,doppler,T)
    solar_wavelength = if has_sample(data,:solar_wavelength_nm)
        wavelengths = grid(data,:solar_wavelength_nm)
        0 < first(wavelengths) <= first(working) && last(wavelengths) >= last(working) ||
            throw(ArgumentError("solar_wavelength_nm must cover the ILS grid over Doppler, wavelength calibration and solar stretch bounds"))
        check_spectral_support(wavelengths,(first(working),last(working)),"solar_wavelength_nm";
                               fixed=false,reach=stencil_reach(interpolant))
        wavelengths
    else
        # Host Float64 nodes from the precision-independent support.
        step = Float64(minimum_grid_spacing(wavelength) / maximum(doppler))
        lower -= solar_padding_nodes(interpolant)*step
        upper += solar_padding_nodes(interpolant)*step
        count = ceil(Int, (upper - lower) / step) + 1
        check_solar_grid_support(solar_grid_nodes(scratch,range(lower, upper; length=count)),working)
    end
    return solar_wavelength, solar_samples(source,solar_wavelength,T)
end

function solar_samples(source::ToonSpectrum, solar_wavelength, ::Type{T}) where T
    wavenumber = reverse(nm_to_cm1.(solar_wavelength))
    transmission = AA.solar_transmittance(source.lines, wavenumber; disk_fraction=source.config.disk_fraction,
                                            line_margin=source.config.line_margin_cm1)
    return reverse(T.(transmission))
end

function solar_samples(source::SolarSplineBands, wavelength, ::Type{T}) where T
    lower, upper = first(wavelength), last(wavelength)
    for band in source.bands
        lo, hi = band.bounds_nm
        if lo <= lower && upper <= hi
            samples = solar_spline_samples(band.axis,band.spectrum,wavelength,T)
            all(isfinite,samples) || throw(ArgumentError("solar spline transmission must be finite in $T precision"))
            return samples
        end
    end
    throw(ArgumentError("no solar spline band covers the complete buffered interval $(lower)–$(upper) nm"))
end
