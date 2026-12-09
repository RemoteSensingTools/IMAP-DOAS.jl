"""A dimensionless unit spectral template at every wavelength."""
struct FlatShape end

"""
Dimensionless template samples on increasing vacuum wavelengths in nm. As a SIF
shape it is interpolated with the recipe's `spectral_interpolation` scheme and
must equal one at the window's `reference_nm` under that scheme; as a detector
offset shape it is interpolated linearly at the detector wavelengths.
"""
struct TabulatedShape
    wavelength_nm::Vector{Float64}
    values::Vector{Float64}
    function TabulatedShape(wavelength_nm,values)
        λ, y = collect(Float64,wavelength_nm),collect(Float64,values)
        length(λ)==length(y)>=2 && first(λ)>0 && all(isfinite,λ) && all(>(0),diff(λ)) && all(isfinite,y) ||
            throw(ArgumentError("a spectral shape needs matching finite samples on increasing positive wavelengths"))
        new(λ,y)
    end
end

"""Relative tolerance of a SIF shape's unit value at the reporting wavelength."""
const SIF_SHAPE_NORMALIZATION_RTOL = 1e-8

shape_at(::FlatShape,λ) = one(λ)
function shape_at(shape::TabulatedShape,λ)
    first(shape.wavelength_nm)<=λ<=last(shape.wavelength_nm) || throw(ArgumentError("spectral shape does not cover $λ nm"))
    i,f = bracket(shape.wavelength_nm,λ)
    return lerp(shape.values[i],shape.values[i+1],f)
end
"""
Multiple of the sample precision's `eps` accepted around unit SIF-shape
amplitude, for scene-file templates stored in single precision.
"""
const SIF_SHAPE_NORMALIZATION_ULPS = 64

# The shape as the forward model evaluates it with `scheme`.
shape_at(shape::TabulatedShape,λ,scheme::SpectralInterpolant) = shape_at(shape.wavelength_nm,shape.values,λ,scheme)
function shape_at(grid::AbstractVector,values::AbstractVector,λ,scheme::SpectralInterpolant)
    first(grid)<=λ<=last(grid) || throw(ArgumentError("spectral shape does not cover $λ nm"))
    i,f = bracket(grid,λ)
    return interpolant_value(scheme,grid,prepare_interpolant(scheme,grid,nothing,values),i,f,1)
end


"""
    DetectorOffset(id, shape=FlatShape())

Fit a signed additive **detector radiance** amplitude after convolution.
`shape` gives the relative channel response at nominal detector wavelengths.
Its scale sets the amplitude convention. A flat apparent SIF and a flat
detector offset in the same window have indistinguishable spectral signatures.
"""
struct DetectorOffset{S<:Union{FlatShape,TabulatedShape}}
    id::String
    shape::S
    function DetectorOffset(id,shape::S=FlatShape()) where {S<:Union{FlatShape,TabulatedShape}}
        name = String(id)
        occursin(r"^[A-Za-z][A-Za-z0-9_]*$",name) && !(name in ("sif","potassium_area")) &&
            !occursin(r"^P\d+$",name) || throw(ArgumentError("invalid or reserved detector offset ID $id"))
        new{S}(name,shape)
    end
end

function parse_shape(spec,path)
    fields(spec,("kind","wavelength_nm","values"),path)
    kind = required(spec,"kind",path)
    kind=="flat" && length(spec)==1 && return FlatShape()
    kind=="tabulated" || throw(ArgumentError("$path requires flat or tabulated shape"))
    return TabulatedShape(required(spec,"wavelength_nm",path),required(spec,"values",path))
end

function parse_detector_offsets(entries,path)
    entries isa AbstractVector || throw(ArgumentError("$path must be an array of tables"))
    return Tuple(map(entries) do table
        fields(table,("id","shape"),path)
        shape = haskey(table,"shape") ? parse_shape(table["shape"],"$path.shape") : FlatShape()
        DetectorOffset(required(table,"id",path),shape)
    end)
end
