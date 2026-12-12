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
        a["center_nm"] = window_center_nm(w)
        a["half_width_nm"] = window_half_width_nm(w)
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
    g["sif_shape_offset_nm"] = shape.wavelength_nm .- interval_center_nm(range_nm)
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
        write_fit_coordinate(g,w.window.polynomial.basis,w)
        write_fit_sif_shape(g,w.window.emission,w.window.sif_shape,w)
    end
    return nothing
end
write_fit_coordinate(g,::PolynomialBasis,w) = nothing
function write_fit_coordinate(g,::DetectorPolynomial,w)
    c = window_coordinate(DetectorPolynomial(),w)
    path = "continuum_detector/$(w.window.id)/"
    g[path * "detector_nm"] = Float64(w.center_nm) .+ Float64.(w.detector_offset_nm)
    g[path * "detector_id"] = Float64.(w.detector_ids)
    g[path * "reference_id"] = c.reference_id
    return nothing
end
write_fit_sif_shape(g,plane,shape,w) = nothing
function write_fit_sif_shape(g,plane::Union{ApparentSIF,SurfaceSIF},::Nothing,w)
    all(isone,w.emission) && return nothing
    path = "continuum_sif_shape/$(w.window.id)/"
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
