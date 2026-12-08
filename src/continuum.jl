# Reconstruction of a fitted continuum at any wavelength, from an in-memory
# fit and its prepared window or from a product fit group. The polynomial
# family, the fit space, the coordinate mapping and the fluorescence term are
# types, so a new family or term adds methods rather than branches.

"""Terms of a reconstructed continuum; see [`fitted_continuum`](@ref)."""
abstract type ContinuumTerms end
"""
    ContinuumOnly()

The continuum polynomial alone: the modeled radiance at zero optical depth,
without gas absorption, Fraunhofer lines, emission, potassium line or detector
offsets.
"""
struct ContinuumOnly <: ContinuumTerms end
"""
    WithFluorescence()

The continuum with the fitted fluorescence added at zero optical depth: the
level outside absorption lines that a measurement sees. Radiance-space fits add
the SIF coefficient times the SIF shape, `P(x) + F·shape(λ)`; log-radiance
fits with relative SIF `f` give `exp(P(x))·(1 + f)`. Windows without
fluorescence return the continuum alone.
"""
struct WithFluorescence <: ContinuumTerms end

"""Treatment of wavelengths outside the fitted window; see [`fitted_continuum`](@ref)."""
abstract type ContinuumExtrapolation end
"""Reject wavelengths outside the window's `range_nm` (the default)."""
struct WithinWindow <: ContinuumExtrapolation end
"""Evaluate the polynomial beyond the window. Its value there is not constrained by the fit."""
struct Extrapolate <: ContinuumExtrapolation end

"""Mapping from wavelength to the coordinate of a continuum polynomial."""
abstract type ContinuumCoordinate end
"""
    WavelengthCoordinate(center_nm, half_width_nm)

`x = (λ - center_nm) / half_width_nm`, the coordinate of the Legendre,
Chebyshev and monomial families: zero at the window midpoint and ±1 at the
ends of `range_nm`.
"""
struct WavelengthCoordinate <: ContinuumCoordinate
    center_nm::Float64
    half_width_nm::Float64
end
"""
    DetectorCoordinate(detector_nm, detector_id, reference_id)

`x = id(λ) - reference_id`, the coordinate of archived detector polynomials:
the detector index, interpolated linearly between the sounding's detector
wavelengths `detector_nm` (and continued linearly beyond them), relative to the
reference detector. Here a wavelength is the detector (L1B dispersion)
wavelength of the sounding.
"""
struct DetectorCoordinate <: ContinuumCoordinate
    detector_nm::Vector{Float64}
    detector_id::Vector{Float64}
    reference_id::Float64
    function DetectorCoordinate(detector_nm,detector_id,reference_id)
        λ, id = collect(Float64,detector_nm), collect(Float64,detector_id)
        order = sortperm(λ)
        length(λ) == length(id) >= 2 && all(>(0),diff(λ[order])) ||
            throw(ArgumentError("a detector coordinate needs distinct wavelengths, one per detector"))
        new(λ[order],id[order],Float64(reference_id))
    end
end
polynomial_coordinate(c::WavelengthCoordinate,λ) = (Float64(λ) - c.center_nm) / c.half_width_nm
function polynomial_coordinate(c::DetectorCoordinate,λ)
    k, _ = bracket(c.detector_nm,Float64(λ))
    slope = (c.detector_id[k+1] - c.detector_id[k]) / (c.detector_nm[k+1] - c.detector_nm[k])
    return muladd(slope,Float64(λ) - c.detector_nm[k],c.detector_id[k]) - c.reference_id
end
"""Wavelength where the polynomial coordinate is zero."""
reference_wavelength(c::WavelengthCoordinate) = c.center_nm
function reference_wavelength(c::DetectorCoordinate)
    k = findfirst(==(c.reference_id),c.detector_id)
    k === nothing && throw(ArgumentError("the reference detector is not among the detector samples"))
    return c.detector_nm[k]
end

"""Spectral shape of additive fluorescence in a radiance-space window."""
abstract type FluorescenceShape end
"""A shape of one at every wavelength."""
struct FlatFluorescenceShape <: FluorescenceShape end
"""
    TabulatedFluorescenceShape(offset_nm, values, interpolant, center_nm)

Shape samples at `center_nm + offset_nm`, interpolated with the recipe's
spectral interpolation scheme as the forward model does. The samples are held
in Float64 and prepared once for the scheme (`prepare_interpolant`), so an
in-memory model and one read from a product give the same shape. The prepared
form is whatever the scheme returns: the samples themselves for linear and
Catmull–Rom, or, for an external scheme, any structure it prepares (a spline
keeps its curvatures).
"""
struct TabulatedFluorescenceShape{I<:SpectralInterpolant,P} <: FluorescenceShape
    offset_nm::Vector{Float64}
    prepared::P
    interpolant::I
    center_nm::Float64
    function TabulatedFluorescenceShape(offset_nm,values,interpolant::I,center_nm) where {I<:SpectralInterpolant}
        grid, v = collect(Float64,offset_nm), collect(Float64,values)
        length(grid) == length(v) >= 2 || throw(ArgumentError("a SIF shape needs at least two samples, one per wavelength"))
        prepared = prepare_interpolant(interpolant,grid,nothing,v)
        new{I,typeof(prepared)}(grid,prepared,interpolant,Float64(center_nm))
    end
end
shape_value(::FlatFluorescenceShape,λ) = 1.0
function shape_value(s::TabulatedFluorescenceShape,λ)
    k, f = bracket(s.offset_nm,Float64(λ) - s.center_nm)
    return Float64(interpolant_value(s.interpolant,s.offset_nm,s.prepared,k,f,1))
end

"""Fitted fluorescence of a window, as the continuum reconstruction adds it."""
abstract type FluorescenceTerm end
"""No fluorescence is fitted in the window."""
struct NoFluorescence <: FluorescenceTerm end
"""Radiance-space fluorescence: the SIF coefficient times its spectral shape."""
struct AdditiveFluorescence{S<:FluorescenceShape} <: FluorescenceTerm
    shape::S
end
"""Log-radiance relative fluorescence `f`: the level is `exp(P)·(1 + f)`."""
struct RelativeFluorescence <: FluorescenceTerm end
fluorescence_count(::NoFluorescence) = 0
fluorescence_count(::FluorescenceTerm) = 1

"""
    ContinuumModel(basis, space, coordinate, fluorescence, coefficients, covariance, radiance_scale, range_nm)

Everything needed to evaluate a window's fitted continuum: the polynomial
family and fit space, the wavelength-to-coordinate mapping, the fluorescence
term, the coefficients `P₀ … P_deg` followed by the fluorescence coefficient
(when there is one) in reported coordinates, their posterior covariance, the
factor from fit units to scene radiance (the fit's `continuum_radiance_scale`) and
the window's `range_nm`. Build it with [`continuum_model`](@ref).
"""
struct ContinuumModel{B<:PolynomialBasis,S<:FitSpace,X<:ContinuumCoordinate,F<:FluorescenceTerm}
    basis::B
    space::S
    coordinate::X
    fluorescence::F
    coefficients::Vector{Float64}
    covariance::Matrix{Float64}
    radiance_scale::Float64
    range_nm::Tuple{Float64,Float64}
    function ContinuumModel(basis::B,space::S,coordinate::X,fluorescence::F,coefficients,covariance,
                            radiance_scale,range_nm) where {B<:PolynomialBasis,S<:FitSpace,X<:ContinuumCoordinate,F<:FluorescenceTerm}
        c, C = collect(Float64,coefficients), Matrix{Float64}(covariance)
        length(c) > fluorescence_count(fluorescence) && size(C) == (length(c),length(c)) ||
            throw(DimensionMismatch("continuum coefficients and covariance must match"))
        new{B,S,X,F}(basis,space,coordinate,fluorescence,c,C,Float64(radiance_scale),
                     (Float64(range_nm[1]),Float64(range_nm[2])))
    end
end
polynomial_degree(m::ContinuumModel) = length(m.coefficients) - 1 - fluorescence_count(m.fluorescence)

check_continuum_wavelength(::Extrapolate,m,λ) = nothing
function check_continuum_wavelength(::WithinWindow,m,λ)
    m.range_nm[1] <= λ <= m.range_nm[2] ||
        throw(ArgumentError("$λ nm lies outside the fitted window $(m.range_nm); pass Extrapolate() to evaluate there"))
    return nothing
end

# The level in fit units at λ and its gradient with respect to the coefficients.
function continuum_level(m::ContinuumModel,λ::Real,terms::ContinuumTerms,extrapolation::ContinuumExtrapolation)
    check_continuum_wavelength(extrapolation,m,λ)
    x = polynomial_coordinate(m.coordinate,λ)
    n = polynomial_degree(m) + 1
    φ = [basis_value(m.basis,k,x) for k in 0:n-1]
    P = dot(φ,view(m.coefficients,1:n))
    return level_terms(m.space,m.fluorescence,terms,m,λ,φ,P)
end
padded(m,φ) = [φ; zeros(fluorescence_count(m.fluorescence))]
level_terms(::RadianceSpace,::FluorescenceTerm,::ContinuumOnly,m,λ,φ,P) = (P, padded(m,φ))
level_terms(::RadianceSpace,::NoFluorescence,::WithFluorescence,m,λ,φ,P) = (P, padded(m,φ))
function level_terms(::RadianceSpace,f::AdditiveFluorescence,::WithFluorescence,m,λ,φ,P)
    s = shape_value(f.shape,λ)
    return (P + s*m.coefficients[end], [φ; s])
end
function level_terms(::LogRadianceSpace,::FluorescenceTerm,::ContinuumOnly,m,λ,φ,P)
    level = exp(P)
    return (level, padded(m,level .* φ))
end
level_terms(space::LogRadianceSpace,f::NoFluorescence,::WithFluorescence,m,λ,φ,P) =
    level_terms(space,f,ContinuumOnly(),m,λ,φ,P)
function level_terms(::LogRadianceSpace,::RelativeFluorescence,::WithFluorescence,m,λ,φ,P)
    continuum = exp(P)
    level = continuum*(1 + m.coefficients[end])
    # ∂/∂Pₖ = level φₖ and ∂/∂f = exp(P).
    return (level, [level .* φ; continuum])
end

"""
    fitted_continuum(model, λ, terms=ContinuumOnly(), extrapolation=WithinWindow())

Fitted continuum of one window at the wavelengths `λ` in nm (a number or a
vector), in scene radiance units: `radiance_scale_photons` units for native OCO
products, the scene's own units otherwise. With `x` the polynomial coordinate
of `λ` (see [`WavelengthCoordinate`](@ref) and [`DetectorCoordinate`](@ref))
and `φₖ` the polynomial family,

- radiance space: `scale · Σₖ cₖ φₖ(x)`,
- log-radiance space: `scale · exp(Σₖ cₖ φₖ(x))`.

`terms` selects [`ContinuumOnly`](@ref) or [`WithFluorescence`](@ref).
Wavelengths outside the window's `range_nm` throw unless `extrapolation` is
[`Extrapolate`](@ref). Pre-ILS wavelength families are polynomials of the
atmospheric-frame wavelength, after the sounding's Doppler and shift mapping;
post-ILS families and detector polynomials of the detector wavelength. The two
frames differ by the fitted shift and the Doppler mapping, a few to a few tens
of pm; with a continuum slope of about 0.6 % per nm (capped 771 nm window) that
changes the level by 10⁻⁵ to 2 × 10⁻⁴ of itself.

See [`fitted_continuum_sigma`](@ref) for the uncertainty and
[`continuum_model`](@ref) to build `model` from a fit or a product.
"""
fitted_continuum(m::ContinuumModel,λ::Real,terms::ContinuumTerms=ContinuumOnly(),
                 extrapolation::ContinuumExtrapolation=WithinWindow()) =
    m.radiance_scale * first(continuum_level(m,λ,terms,extrapolation))
fitted_continuum(m::ContinuumModel,λ::AbstractVector,terms::ContinuumTerms=ContinuumOnly(),
                 extrapolation::ContinuumExtrapolation=WithinWindow()) =
    [fitted_continuum(m,x,terms,extrapolation) for x in λ]

"""
    fitted_continuum_sigma(model, λ, terms=ContinuumOnly(), extrapolation=WithinWindow())

Posterior 1σ of [`fitted_continuum`](@ref) at `λ`, in the same units:
`scale · √(gᵀ C g)` with `C` the posterior covariance of the window's continuum
(and fluorescence) coefficients and `g` the gradient of the level. In radiance
space `g = φ(x)` (and the SIF shape); in log space, to first order,
`g = level · φ(x)` (and `exp(P)` for relative SIF).
"""
function fitted_continuum_sigma(m::ContinuumModel,λ::Real,terms::ContinuumTerms=ContinuumOnly(),
                                extrapolation::ContinuumExtrapolation=WithinWindow())
    _, g = continuum_level(m,λ,terms,extrapolation)
    return m.radiance_scale * sqrt(max(zero(Float64),dot(g,m.covariance,g)))
end
fitted_continuum_sigma(m::ContinuumModel,λ::AbstractVector,terms::ContinuumTerms=ContinuumOnly(),
                       extrapolation::ContinuumExtrapolation=WithinWindow()) =
    [fitted_continuum_sigma(m,x,terms,extrapolation) for x in λ]

"""
The level at the polynomial reference in fit units and in scene radiance, with
1σ, for the stored `continuum_*` datasets.
"""
function reference_level(m::ContinuumModel,terms::ContinuumTerms)
    λ = reference_wavelength(m.coordinate)
    level, g = continuum_level(m,λ,terms,Extrapolate())
    sigma = sqrt(max(zero(Float64),dot(g,m.covariance,g)))
    return (; normalized=level, normalized_sigma=sigma, radiance=m.radiance_scale*level,
              radiance_sigma=m.radiance_scale*sigma, wavelength_nm=λ)
end

# --- From an in-memory fit and its prepared window --------------------------

"""
    continuum_model(fit, window)

The [`ContinuumModel`](@ref) of a prepared `window` (an element of
`scene.groups[g]`) from `fit`, one of the fits `retrieve` returns for its group.
"""
function continuum_model(fit,w)
    names = fit.names
    id = w.w.id
    polynomial = [only(findall(==(id*".P$k"),names)) for k in 0:w.w.degree]
    fluorescence, extra = fluorescence_term(w,names)
    indices = [polynomial; extra]
    return ContinuumModel(w.w.polynomial.basis,w.w.fit_space,window_coordinate(w.w.polynomial.basis,w),fluorescence,
                          Float64.(fit.product_state[indices]),Float64.(fit.covariance[indices,indices]),
                          scene_radiance_scale(w.radiance_scale),w.w.range_nm)
end
window_coordinate(::PolynomialBasis,w) =
    WavelengthCoordinate(Float64(w.ref),(Float64(w.w.range_nm[2]) - Float64(w.w.range_nm[1]))/2)
window_coordinate(::DetectorPolynomial,w) =
    DetectorCoordinate(Float64(w.ref) .+ Float64.(w.d),w.detector_ids,middle_detector_id(w.detector_ids))

# The fitted fluorescence follows from the prepared window's emission plane and
# fit space: a radiance-space window with emission fits a `.sif` coefficient, a
# log-radiance window with apparent emission one relative SIF state.
fluorescence_term(w,names) = fluorescence_term(w.w.fit_space,w.w.emission,w,names)
fluorescence_term(space,::NoEmission,w,names) = NoFluorescence(), Int[]
function fluorescence_term(::RadianceSpace,::Union{ApparentSIF,SurfaceSIF},w,names)
    return AdditiveFluorescence(window_sif_shape(w.w.sif_shape,w)), [only(findall(==(w.w.id*".sif"),names))]
end
# The same shape types a product records: flat, the recipe table, or the scene's
# shape (flat when the scene supplies ones, as `write_fit_sif_shape` stores none).
window_sif_shape(::FlatShape,w) = FlatFluorescenceShape()
window_sif_shape(::TabulatedShape,w) = tabulated_window_shape(w)
window_sif_shape(::Nothing,w) = all(isone,w.emission) ? FlatFluorescenceShape() : tabulated_window_shape(w)
tabulated_window_shape(w) = TabulatedFluorescenceShape(w.emission_wl,w.emission,w.interpolant,Float64(w.ref))
function fluorescence_term(::LogRadianceSpace,::Union{ApparentSIF,SurfaceSIF},w,names)
    ids = String[s.id for s in w.states if relative_fluorescence(s.kind)]
    return RelativeFluorescence(), [only(findall(==(only(ids)),names))]
end
relative_fluorescence(::StateKind) = false
relative_fluorescence(::RelativeSIF) = true

# --- Product metadata --------------------------------------------------------

placement_name(::BeforeILS) = "pre_ils"
placement_name(::AfterILS) = "post_ils"
emission_name(::NoEmission) = "none"
emission_name(::ApparentSIF) = "apparent"
emission_name(::SurfaceSIF) = "surface"

"""What a wavelength means for the continuum of a window, by placement and family."""
continuum_frame(::BeforeILS,::PolynomialBasis) =
    "atmospheric-frame vacuum wavelength: the detector wavelength after the fitted shift, wavelength calibration and Doppler mapping"
continuum_frame(::AfterILS,::PolynomialBasis) = "detector vacuum wavelength of the sounding"
const DETECTOR_POLYNOMIAL_FRAME =
    "detector vacuum wavelength of the sounding, mapped to a detector index by linear interpolation between its detector samples"
continuum_frame(::BeforeILS,::DetectorPolynomial) = DETECTOR_POLYNOMIAL_FRAME
continuum_frame(::AfterILS,::DetectorPolynomial) = DETECTOR_POLYNOMIAL_FRAME
continuum_coordinate_description(::PolynomialBasis) = "x = (wavelength - center_nm) / half_width_nm"
continuum_coordinate_description(::DetectorPolynomial) =
    "x = detector index at the wavelength - reference detector (continuum_detector/<window>)"

# The SIF shape a product records per window: none, flat, a recipe table, or per fit for scene-supplied shapes.
sif_shape_kind(::NoEmission,shape) = "none"
sif_shape_kind(plane,::FlatShape) = "flat"
sif_shape_kind(plane,::TabulatedShape) = "tabulated"
sif_shape_kind(plane,::Nothing) = "scene"
sif_shape_kind(::NoEmission,::Nothing) = "none"
sif_shape_kind(::NoEmission,::FlatShape) = "none"
sif_shape_kind(::NoEmission,::TabulatedShape) = "none"

"""
    write_continuum_windows(file, recipe)

Per-window continuum metadata, written once per product under
`continuum_windows/<window>`: what the polynomial and its coordinate are,
which frame a wavelength refers to, and the SIF shape when the recipe fixes it.
"""
function write_continuum_windows(f,recipe)
    for w in recipe.windows
        g = create_group(f,"continuum_windows/$(w.id)")
        a = attributes(g)
        a["basis"] = basis_name(w.polynomial.basis)
        a["degree"] = w.degree
        a["fit_space"] = fit_space_name(w.fit_space)
        a["placement"] = placement_name(w.continuum)
        a["emission"] = emission_name(w.emission)
        a["range_nm"] = collect(Float64,w.range_nm)
        a["center_nm"] = sum(w.range_nm)/2
        a["half_width_nm"] = (w.range_nm[2] - w.range_nm[1])/2
        a["coordinate"] = continuum_coordinate_description(w.polynomial.basis)
        a["frame"] = continuum_frame(w.continuum,w.polynomial.basis)
        a["sif_shape"] = sif_shape_kind(w.emission,w.sif_shape)
        a["sif_reference_nm"] = Float64(w.reference_nm)
        write_recipe_sif_shape(g,w.emission,w.sif_shape,w.range_nm)
    end
    return nothing
end
write_recipe_sif_shape(g,plane,shape,range_nm) = nothing
function write_recipe_sif_shape(g,plane::Union{ApparentSIF,SurfaceSIF},shape::TabulatedShape,range_nm)
    g["sif_shape_offset_nm"] = shape.wavelength_nm .- sum(range_nm)/2
    g["sif_shape_values"] = shape.values
    return nothing
end

"""
Per-fit continuum data of a fit over `windows`: the factor from fit units to
scene radiance per window (`continuum_radiance_scale`, one when the scene has
no scale), the detector samples and reference detector of detector
polynomials, and scene-supplied SIF shapes that are not flat. Wavelength
families need no per-fit coordinate data.
"""
function write_fit_continuum(g,windows)
    g["continuum_radiance_scale"] = [scene_radiance_scale(w.radiance_scale) for w in windows]
    for w in windows
        write_fit_coordinate(g,w.w.polynomial.basis,w)
        write_fit_sif_shape(g,w.w.emission,w.w.sif_shape,w)
    end
    return nothing
end
write_fit_coordinate(g,::PolynomialBasis,w) = nothing
function write_fit_coordinate(g,::DetectorPolynomial,w)
    c = window_coordinate(DetectorPolynomial(),w)
    path = "continuum_detector/$(w.w.id)/"
    g[path * "detector_nm"] = Float64(w.ref) .+ Float64.(w.d)
    g[path * "detector_id"] = Float64.(w.detector_ids)
    g[path * "reference_id"] = c.reference_id
    return nothing
end
write_fit_sif_shape(g,plane,shape,w) = nothing
function write_fit_sif_shape(g,plane::Union{ApparentSIF,SurfaceSIF},::Nothing,w)
    all(isone,w.emission) && return nothing
    path = "continuum_sif_shape/$(w.w.id)/"
    g[path * "offset_nm"] = Float64.(w.emission_wl)
    g[path * "values"] = Float64.(w.emission)
    return nothing
end

# --- From a product ----------------------------------------------------------

"""
    continuum_model(fit_group::HDF5.Group, window; spectral_interpolant=nothing)

The [`ContinuumModel`](@ref) of `window` from a fit group of an IMAP-DOAS
product (`soundings/<sounding>/<windows>/<slot>`). The polynomial family, fit
space and coordinate come from the product's `continuum_windows/<window>`
metadata, the coefficients and covariance from the fit's `names`, `kinds`,
`state_window`, `state` and `covariance`.

A tabulated SIF shape is interpolated with the product's recorded
`spectral_interpolation`. A built-in scheme is found by that name. A product
written with a scheme defined outside IMAPDOAS records only the scheme's type
name: pass the scheme as `spectral_interpolant` (its name must match the
recorded one), and the shape is prepared again from the stored samples.
"""
function continuum_model(g::Group,window::AbstractString;spectral_interpolant::Union{Nothing,SpectralInterpolant}=nothing)
    meta = HDF5.file(g)["continuum_windows/$window"]
    a = attributes(meta)
    basis = choice(POLYNOMIAL_BASES,read(a["basis"]),"continuum_windows/$window basis")
    space = choice(FIT_SPACES,read(a["fit_space"]),"continuum_windows/$window fit_space")
    degree = read(a["degree"])
    names, kinds, owners = read_product(g,"names"), read_product(g,"kinds"), read_product(g,"state_window")
    polynomial = [only(findall(==("$window.P$k"),names)) for k in 0:degree]
    fluorescence, extra = product_fluorescence(space,g,meta,window,names,kinds,owners,spectral_interpolant)
    indices = [polynomial; extra]
    # Fit groups are soundings/<sounding>/<window>[+<window>…]/<slot>.
    windows = split(split(HDF5.name(g),"/")[end-1],"+")
    position = only(findall(==(window),windows))
    scale = read_product(g,"continuum_radiance_scale")[position]
    range_nm = read(a["range_nm"])
    return ContinuumModel(basis,space,product_coordinate(basis,g,a,window),fluorescence,
                          read_product(g,"state")[indices],Float64.(read_product(g,"covariance"))[indices,indices],scale,(range_nm[1],range_nm[2]))
end
# A dataset of a product group; groups and named datatypes are not read here.
read_product(g,name) = read(g[name]::Dataset)
product_coordinate(::PolynomialBasis,g,a,window) = WavelengthCoordinate(read(a["center_nm"]),read(a["half_width_nm"]))
function product_coordinate(::DetectorPolynomial,g,a,window)
    path = "continuum_detector/$window/"
    return DetectorCoordinate(read_product(g,path * "detector_nm"),read_product(g,path * "detector_id"),read_product(g,path * "reference_id"))
end
function product_fluorescence(::RadianceSpace,g,meta,window,names,kinds,owners,scheme)
    i = findfirst(==("$window.sif"),names)
    isnothing(i) && return NoFluorescence(), Int[]
    return AdditiveFluorescence(product_sif_shape(g,meta,window,scheme)), [i]
end
function product_fluorescence(::LogRadianceSpace,g,meta,window,names,kinds,owners,scheme)
    i = findall(k -> kinds[k] == kind_label(RelativeSIF) && window in split(owners[k],","),eachindex(kinds))
    isempty(i) && return NoFluorescence(), Int[]
    return RelativeFluorescence(), [only(i)]
end
# The product's recorded SIF shape (`sif_shape` attribute), parsed once into a type.
struct RecordedFlatShape end
struct RecordedTableShape end
struct RecordedSceneShape end
const RECORDED_SIF_SHAPES = Dict("flat"=>RecordedFlatShape(),"tabulated"=>RecordedTableShape(),"scene"=>RecordedSceneShape())
function product_sif_shape(g,meta,window,scheme)
    recorded = choice(RECORDED_SIF_SHAPES,read(attributes(meta)["sif_shape"]),"continuum_windows/$window sif_shape")
    return product_sif_shape(recorded,g,meta,window,scheme)
end
product_sif_shape(::RecordedFlatShape,g,meta,window,scheme) = FlatFluorescenceShape()
product_sif_shape(::RecordedTableShape,g,meta,window,scheme) =
    product_table_shape(g,meta["sif_shape_offset_nm"],meta["sif_shape_values"],meta,scheme)
# A scene shape that is flat for this fit stores no samples.
function product_sif_shape(::RecordedSceneShape,g,meta,window,scheme)
    haskey(g,"continuum_sif_shape/$window") || return FlatFluorescenceShape()
    path = "continuum_sif_shape/$window/"
    return product_table_shape(g,g[path * "offset_nm"]::Dataset,g[path * "values"]::Dataset,meta,scheme)
end
function product_table_shape(g,offset_nm,values,meta,scheme)
    interpolant = product_interpolant(read(attributes(HDF5.file(g))["spectral_interpolation"]),scheme)
    return TabulatedFluorescenceShape(read(offset_nm),read(values),interpolant,read(attributes(meta)["center_nm"]))
end
# The recorded interpolation scheme: a built-in one by name, or the scheme the
# caller passes, which must carry the recorded name.
function product_interpolant(recorded::AbstractString,::Nothing)
    haskey(SPECTRAL_INTERPOLANTS,recorded) ||
        throw(ArgumentError("the product's tabulated SIF shape was interpolated with the scheme $(repr(recorded)), which is " *
                            "not built into IMAPDOAS; pass it as continuum_model(group, window; spectral_interpolant=...)"))
    return SPECTRAL_INTERPOLANTS[recorded]
end
function product_interpolant(recorded::AbstractString,scheme::SpectralInterpolant)
    interpolation_name(scheme) == recorded ||
        throw(ArgumentError("spectral_interpolant $(repr(interpolation_name(scheme))) does not match the product's " *
                            "recorded spectral_interpolation $(repr(recorded))"))
    return scheme
end
