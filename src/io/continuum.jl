# Continuum and SIF-shape metadata that a product records per window
# (`continuum_windows_toml`), and what `continuum_model` needs to read it back
# (`writers/readers.jl`).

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
    "x = detector index at the wavelength - reference detector (<group>__continuum_detector_reference_id)"

# The SIF shape a product records per window: none, flat, a recipe table, or per fit for scene-supplied shapes.
sif_shape_kind(::NoEmission,shape) = "none"
sif_shape_kind(plane,::FlatShape) = "flat"
sif_shape_kind(plane,::TabulatedShape) = "tabulated"
sif_shape_kind(plane,::Nothing) = "scene"
sif_shape_kind(::NoEmission,::Nothing) = "none"
sif_shape_kind(::NoEmission,::FlatShape) = "none"
sif_shape_kind(::NoEmission,::TabulatedShape) = "none"

"""
Per-window continuum metadata as TOML, one table per window: what the
polynomial and its coordinate are, which frame a wavelength refers to, and
the SIF shape when the recipe fixes it (`sif_shape_offset_nm` and
`sif_shape_values` for a recipe table).
"""
function continuum_windows_toml(recipe)
    windows = Dict{String,Any}()
    for w in recipe.windows
        t = Dict{String,Any}("basis" => basis_name(w.polynomial.basis), "degree" => w.degree,
            "fit_space" => fit_space_name(w.fit_space), "placement" => placement_name(w.continuum),
            "emission" => emission_name(w.emission), "range_nm" => collect(Float64, w.range_nm),
            "center_nm" => window_center_nm(w), "half_width_nm" => window_half_width_nm(w),
            "coordinate" => continuum_coordinate_description(w.polynomial.basis),
            "frame" => continuum_frame(w.continuum, w.polynomial.basis),
            "sif_shape" => sif_shape_kind(w.emission, w.sif_shape), "sif_reference_nm" => Float64(w.reference_nm))
        recipe_sif_shape!(t, w.emission, w.sif_shape, w.range_nm)
        windows[w.id] = t
    end
    return sprint(io -> TOML.print(io, windows; sorted=true))
end
recipe_sif_shape!(t, plane, shape, range_nm) = t
function recipe_sif_shape!(t, plane::Union{ApparentSIF,SurfaceSIF}, shape::TabulatedShape, range_nm)
    t["sif_shape_offset_nm"] = collect(Float64, shape.wavelength_nm .- interval_center_nm(range_nm))
    t["sif_shape_values"] = collect(Float64, shape.values)
    return t
end

# The product's recorded SIF shape (`sif_shape` of the window), parsed once into a type.
struct RecordedFlatShape end
struct RecordedTableShape end
struct RecordedSceneShape end
const RECORDED_SIF_SHAPES = Dict("flat"=>RecordedFlatShape(),"tabulated"=>RecordedTableShape(),"scene"=>RecordedSceneShape())
# The recorded interpolation scheme: a built-in one by name, or the scheme the
# caller passes, which must carry the recorded name.
function product_interpolant(recorded::AbstractString,::Nothing)
    haskey(SPECTRAL_INTERPOLANTS,recorded) ||
        throw(ArgumentError("the product's tabulated SIF shape was interpolated with the scheme $(repr(recorded)), which is " *
                            "not built into IMAPDOAS; pass it as continuum_model(format, path, row, window; spectral_interpolant=...)"))
    return SPECTRAL_INTERPOLANTS[recorded]
end
function product_interpolant(recorded::AbstractString,scheme::SpectralInterpolant)
    interpolation_name(scheme) == recorded ||
        throw(ArgumentError("spectral_interpolant $(repr(interpolation_name(scheme))) does not match the product's " *
                            "recorded spectral_interpolation $(repr(recorded))"))
    return scheme
end
