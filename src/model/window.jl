# The `Window` type: a spectral interval with its optical path, instrument, fit space,
# continuum, emission, K I line and states, and the checks of its options.

"""Midpoint (nm) of a wavelength interval `(lower, upper)`."""
interval_center_nm(range_nm) = sum(range_nm)/2
"""Half width (nm) of a wavelength interval `(lower, upper)`."""
interval_half_width_nm(range_nm) = (range_nm[2]-range_nm[1])/2
"""
Midpoint of a window's `range_nm` (nm): the center of its prepared wavelength
grids (`center_nm` of a prepared window) and the default reporting wavelength.
"""
window_center_nm(window) = interval_center_nm(window.range_nm)
"""Half width of a window's `range_nm` (nm): the scale of its continuum polynomial coordinate."""
window_half_width_nm(window) = interval_half_width_nm(window.range_nm)

"""A spectral fit interval with its own optical path, continuum and optional emission."""
struct Window{C<:ContinuumPlacement,E<:EmissionPlane,I,P<:OpticalPath,K,F<:FitSpace,B<:Polynomial,S,O<:Tuple}
    id::String
    range_nm::Tuple{Float64,Float64}
    reference_nm::Float64
    polynomial::B
    continuum::C
    emission::E
    states::Vector{String}
    fixed_gases::Vector{String}
    instrument::I
    path::P
    potassium::K
    spike_eof::Union{Nothing,SpikeEOFPolicy}
    fit_space::F
    sif_shape::S
    detector_offsets::O
end

# Preserve the public degree accessor and the original positional construction.
Base.getproperty(w::Window,k::Symbol) = k === :degree ? getfield(w,:polynomial).degree : getfield(w,k)
Base.propertynames(w::Window,private::Bool=false) = (fieldnames(typeof(w))...,:degree)
default_basis(::RadianceSpace) = Legendre()
default_basis(::LogRadianceSpace) = DetectorPolynomial()
Window(id,range_nm,reference_nm,p::Polynomial,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof,fit_space) =
    Window(id,range_nm,reference_nm,p,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof,fit_space,nothing,())

Window(id,range_nm,reference_nm,degree::Integer,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof,fit_space) =
    Window(id,range_nm,reference_nm,Polynomial(default_basis(fit_space),degree),continuum,emission,states,fixed_gases,
           instrument,path,potassium,spike_eof,fit_space)

Window(id, range_nm, reference_nm, degree, continuum, emission, states, fixed_gases, instrument) =
    Window(id, range_nm, reference_nm, degree, continuum, emission, states, fixed_gases, instrument, ReflectedSun(), nothing)
Window(id, range_nm, reference_nm, degree, continuum, emission, states, fixed_gases, instrument, path) =
    Window(id, range_nm, reference_nm, degree, continuum, emission, states, fixed_gases, instrument, path, nothing)
Window(id,range_nm,reference_nm,degree,continuum,emission,states,fixed_gases,instrument,path,potassium) =
    Window(id,range_nm,reference_nm,degree,continuum,emission,states,fixed_gases,instrument,path,potassium,nothing)
Window(id,range_nm,reference_nm,degree,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof) =
    Window(id,range_nm,reference_nm,degree,continuum,emission,states,fixed_gases,instrument,path,potassium,spike_eof,RadianceSpace())

valid_spike_pixels(ids) = ids isa AbstractVector && all(x -> x isa Int && x > 0,ids) && allunique(ids)
default_continuum(::FitSpace) = BeforeILS()
default_continuum(::LogRadianceSpace) = AfterILS()

function spectral_interval(values, path)
    bounds = interval(values,path)
    all(isfinite,bounds) && first(bounds) > 0 || throw(ArgumentError("$path must be positive and finite"))
    return bounds
end

"""
    Window(id; range_nm, states=(), fixed_gases=(), continuum_degree=0,
           fit_space=RadianceSpace(), continuum, emission=NoEmission(),
           path=ReflectedSun(), reference_nm=nothing, instrument=PreparedResponse(),
           potassium=nothing, spike_eof=nothing)

Define a spectral fit window. State and gas names may be strings or symbols.
The midpoint is the default reporting wavelength. The default continuum is
`BeforeILS()` in radiance and `AfterILS()` in log radiance.
"""
function Window(id::Union{Symbol,AbstractString}; range_nm, states=(), fixed_gases=(),
                continuum_degree=nothing, polynomial::Union{Nothing,Polynomial}=nothing, fit_space::FitSpace=RadianceSpace(),
                continuum::ContinuumPlacement=default_continuum(fit_space), emission::EmissionPlane=NoEmission(),
                path::OpticalPath=ReflectedSun(), reference_nm=nothing, instrument=PreparedResponse(),
                sif_shape::Union{Nothing,FlatShape,TabulatedShape}=nothing, detector_offsets=(),
                potassium::Union{Nothing,PotassiumLine}=nothing,
                spike_eof::Union{Nothing,SpikeEOFPolicy}=nothing)
    name = "windows.$id"
    bounds = interval(range_nm,"$name.range_nm")
    reference = isnothing(reference_nm) ? interval_center_nm(bounds) : Float64(reference_nm)
    if isnothing(polynomial)
        polynomial = Polynomial(default_basis(fit_space),something(continuum_degree,0))
    elseif !isnothing(continuum_degree)
        throw(ArgumentError("$name specifies both polynomial and continuum_degree"))
    end
    state_ids = component_state_names(states,"$name.states")
    fixed_gases isa Union{Tuple,AbstractVector} || throw(ArgumentError("$name.fixed_gases must be an array"))
    gases = String[gas_id(gas) for gas in fixed_gases]
    w = Window(String(id),bounds,reference,polynomial,continuum,emission,
               state_ids,gases,instrument,path,potassium,spike_eof,fit_space,sif_shape,Tuple(detector_offsets))
    validate_window_options(w)
    return w
end

function validate_window_options(window::Window)
    path = "windows.$(window.id)"
    spectral_interval(window.range_nm,"$path.range_nm")
    isfinite(window.reference_nm) && window.reference_nm > 0 ||
        throw(ArgumentError("$path.reference_nm must be positive and finite"))
    lower, upper = window.range_nm
    tabulated_shape(window.sif_shape) || lower-MAX_REFERENCE_DISTANCE_NM <= window.reference_nm <= upper+MAX_REFERENCE_DISTANCE_NM ||
        throw(ArgumentError("$path.reference_nm = $(window.reference_nm) lies more than $MAX_REFERENCE_DISTANCE_NM nm from the window " *
                            "($lower to $upper nm); correct it, or give a tabulated sif_shape that covers it"))
    window.degree >= 0 || throw(ArgumentError("$path.continuum_degree must be a nonnegative integer"))
    allunique(window.states) || throw(ArgumentError("$path.states must contain distinct names"))
    allunique(window.fixed_gases) || throw(ArgumentError("$path.fixed_gases must contain distinct names"))
    all(id -> gas_id(id) == id,window.fixed_gases) ||
        throw(ArgumentError("$path.fixed_gases must use canonical gas IDs"))
    window.polynomial.basis isa DetectorPolynomial && !(window.continuum isa AfterILS) &&
        throw(ArgumentError("$path detector polynomial requires post_ils placement"))
    all(o->o isa DetectorOffset,window.detector_offsets) && allunique(o->o.id,window.detector_offsets) ||
        throw(ArgumentError("$path requires separately named detector offsets"))
    !isempty(window.detector_offsets) && window.fit_space isa LogRadianceSpace &&
        throw(ArgumentError("$path detector offsets require a radiance-space likelihood"))
    !isnothing(window.sif_shape) && window.emission isa NoEmission &&
        throw(ArgumentError("$path sif_shape requires fluorescence emission"))
    if window.sif_shape isa TabulatedShape
        # Its normalization depends on the interpolation scheme and is checked with the scene.
        first(window.sif_shape.wavelength_nm) <= window.reference_nm <= last(window.sif_shape.wavelength_nm) ||
            throw(ArgumentError("$path SIF shape does not cover reference_nm"))
        window.fit_space isa LogRadianceSpace && !all(isone,window.sif_shape.values) &&
            throw(ArgumentError("$path log_radiance needs a flat unit SIF shape"))
    end
    if window.path isa DirectSun
        window.emission isa NoEmission || throw(ArgumentError("$path.direct_sun requires emission = \"none\""))
        isnothing(window.potassium) || throw(ArgumentError("$path.direct_sun cannot fit fire emission"))
    end
    if window.fit_space isa LogRadianceSpace
        window.continuum isa AfterILS || throw(ArgumentError("$path.log_radiance requires continuum = \"post_ils\""))
        isnothing(window.potassium) || throw(ArgumentError("$path.log_radiance does not support potassium emission"))
        window.emission isa SurfaceSIF && throw(ArgumentError("$path.log_radiance requires apparent or no emission"))
    end
    line = window.potassium
    if !isnothing(line)
        lo, hi = window.range_nm
        lo <= line.center_nm <= hi || throw(ArgumentError("$path.potassium.center_nm must lie in the window"))
        g, l = line.gaussian_hwhm_nm, line.lorentz_hwhm_nm
        isfinite(g) && g > 0 && isfinite(l) && l >= 0 ||
            throw(ArgumentError("$path.potassium requires positive Gaussian and nonnegative Lorentz HWHM"))
        line.plane isa NoEmission && throw(ArgumentError("$path.potassium.plane must be surface or apparent"))
    end
    policy = window.spike_eof
    if !isnothing(policy)
        all(p -> 0 <= first(p) <= OCO_FOOTPRINTS && valid_spike_pixels(last(p)),policy.pixels) ||
            throw(ArgumentError("$path.spike_eof requires OCO footprints and distinct positive native pixel IDs"))
    end
    return nothing
end
