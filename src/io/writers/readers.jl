# Julia readers of columnar products: per-row matrices as Julia-indexed arrays
# `M[i, j, row]` whatever the on-disk orientation, the fit of a row and the
# continuum model of a row.

#### A product on disk

"""
A columnar product on disk: its global attributes, its variable names and the
variables read so far (each read whole, once); `spectra` is its spectra
table, opened when first needed.
"""
mutable struct ColumnarProduct{F<:RetrievalIO.ProductFormat}
    const format::F
    const path::String
    const attributes::Dict{String,Any}
    const names::Set{String}
    const variables::Dict{String,Any}
    spectra::Union{Nothing,ColumnarProduct{F}}
end
ColumnarProduct(format::RetrievalIO.ProductFormat, path::AbstractString) =
    ColumnarProduct(format, String(path), RetrievalIO.read_attributes(format, path),
                    Set{String}(RetrievalIO.variable_names(format, path)), Dict{String,Any}(), nothing)
stored(p::ColumnarProduct, name) = get!(() -> RetrievalIO.read_variable(p.format, p.path, name), p.variables, name)
function stored(p::ColumnarProduct, name, missing_reason)
    name in p.names || throw(ArgumentError("$(basename(p.path)) has no variable $name: $missing_reason"))
    return stored(p, name)
end
function product_attribute(p::ColumnarProduct, key)
    haskey(p.attributes, key) || throw(ArgumentError("$(basename(p.path)) has no global attribute $key; is it an IMAP-DOAS columnar product?"))
    return p.attributes[key]
end
# A list attribute as read back: a list (Zarr, netCDF-4), one text (a one-element list) or, in CDF-5,
# one newline-separated text.
text_list(x::AbstractString) = isempty(x) ? String[] : split(x, '\n')
text_list(x::AbstractVector) = x

#### Per-row matrices

"""
    read_averaging_kernel(format, path, group) -> Array{Float32,3}

The averaging kernels of fit group `group` as `A[i, j, row] = ∂x̂ᵢ/∂xⱼ`
over the group's declared states (coordinate `<group>__states`). On disk the
variable has Julia dimensions `(<group>__states_true, <group>__states, sounding)`,
so that C/NumPy order reads `[sounding, i, j]`; this reader undoes that transpose.
"""
function read_averaging_kernel(format::RetrievalIO.ProductFormat, path::AbstractString, group::AbstractString)
    stored = RetrievalIO.read_variable(format, path, string(group, COLUMNAR_NAME_SEPARATOR, "averaging_kernel"))
    return permutedims(stored, (2, 1, 3))
end

"""
    read_covariance(format, path, group) -> Array{Float32,3}

The posterior covariances of fit group `group` as full symmetric matrices
`S[i, j, row]`, from either storage (packed lower triangle or full).
"""
function read_covariance(format::RetrievalIO.ProductFormat, path::AbstractString, group::AbstractString)
    stored = RetrievalIO.read_variable(format, path, string(group, COLUMNAR_NAME_SEPARATOR, "covariance"))
    return covariance_matrices(stored, Val(ndims(stored)))
end
covariance_matrices(stored, ::Val{3}) = permutedims(stored, (2, 1, 3))
function covariance_matrices(stored, ::Val{2})
    rows = size(stored, 2)
    n = round(Int, (sqrt(8 * size(stored, 1) + 1) - 1) / 2)
    rows == 0 && return similar(stored, n, n, 0)
    first_matrix = RetrievalIO.unpack_lower(stored[:, 1])
    out = similar(first_matrix, size(first_matrix)..., rows)
    for r in 1:rows
        out[:, :, r] = RetrievalIO.unpack_lower(view(stored, :, r))
    end
    return out
end

#### The fit of a row

"""
    read_fit(format, path, row, group)
    read_fit(format, path, rows::AbstractVector, group)

The fit of fit group `group` in row `row` (1-based along `$COLUMNAR_ROW_DIMENSION`)
of a columnar product, over the states that row fitted in the group's declared
order, or `nothing` where the row has no fit of the group. A NamedTuple of

- `names`, `units`, `kinds`, `state_window`: the fitted states and the windows
  owning each (comma separated);
- `state`, `prior_mean`, `prior_sigma` (Float64) and `posterior_sigma` (Float32);
- `covariance`: the full posterior covariance (Float32), and `averaging_kernel`
  `A[i, j] = ∂x̂ᵢ/∂xⱼ` (Float32, `nothing` when the product leaves it out);
- `nonlinear`, `nonlinear_prior_mean`, `nonlinear_prior_sigma`,
  `nonlinear_initial`: the fitted nonlinear states;
- `status`, `stop_criterion` (labels), `accepted`, `chi2`, `dof`, `iterations`;
- `spectra`: `nothing` where the product keeps no spectra of the row, else a
  NamedTuple of `detector_nm`, `radiance`, `noise_sigma`, `modeled`,
  `residual` and `mask`, each the selected detectors of the group's windows in
  window order (from the main table, or from the spectra table of sampled
  spectra).

Labels are read with this version's enumerations. Every call reads the
variables it needs whole, so pass all the rows you need in one call.
"""
read_fit(format::RetrievalIO.ProductFormat, path::AbstractString, row::Integer, group::AbstractString) =
    only(read_fit(format, path, [row], group))
function read_fit(format::RetrievalIO.ProductFormat, path::AbstractString, rows::AbstractVector{<:Integer}, group::AbstractString)
    p = ColumnarProduct(format, path)
    group in text_list(product_attribute(p, FIT_GROUPS_ATTRIBUTE)) || throw(ArgumentError("$(basename(path)) has no fit group $group"))
    return [row_fit(p, Int(row), String(group)) for row in rows]
end

function row_fit(p::ColumnarProduct, row, g)
    n(x) = group_column(g, x)
    stored(p, n("fit_present"))[row] == 1 || return nothing
    on_states(name) = view(stored(p, name), :, row)
    fitted = findall(==(1), on_states(n("state_fitted")))
    names = stored(p, n(STATE_SUFFIX))[fitted]
    declared_nonlinear = n(NONLINEAR_SUFFIX) in p.names ? stored(p, n(NONLINEAR_SUFFIX)) : String[]
    nonlinear = [k for k in eachindex(declared_nonlinear) if declared_nonlinear[k] in names]
    # A group without nonlinear states declares no nonlinear variables.
    on_nonlinear(name) = isempty(declared_nonlinear) ? Float64[] : stored(p, name)[nonlinear, row]
    kernel = n("averaging_kernel") in p.names ? permutedims(stored(p, n("averaging_kernel"))[:, :, row])[fitted, fitted] : nothing
    labels(e, name) = e.meanings[Int(stored(p, n(name))[row]) + 1]
    return (; names, units=stored(p, n("state_units"))[fitted], kinds=stored(p, n("state_kind"))[fitted],
            state_window=stored(p, n("state_window"))[fitted],
            state=on_states(n("state"))[fitted], prior_mean=on_states(n("prior_mean"))[fitted],
            prior_sigma=on_states(n("prior_sigma"))[fitted], posterior_sigma=on_states(n("posterior_sigma"))[fitted],
            covariance=row_covariance(stored(p, n("covariance")), row)[fitted, fitted], averaging_kernel=kernel,
            nonlinear=declared_nonlinear[nonlinear], nonlinear_prior_mean=on_nonlinear(n("nonlinear_prior_mean")),
            nonlinear_prior_sigma=on_nonlinear(n("nonlinear_prior_sigma")), nonlinear_initial=on_nonlinear(n("nonlinear_initial")),
            status=labels(fit_status_enumeration(), "status"), stop_criterion=labels(stop_criterion_enumeration(), "stop_criterion"),
            accepted=stored(p, n("accepted"))[row] == 1, chi2=stored(p, n("chi2"))[row], dof=stored(p, n("dof"))[row],
            iterations=Int(stored(p, n("iterations"))[row]), spectra=row_spectra(p, g, row))
end
"""The spectra of a row's fit, each window's selected detectors in window order; `nothing` without stored spectra."""
function row_spectra(p::ColumnarProduct, g, row)
    found = spectra_table_row(p, g, row)
    isnothing(found) && return nothing
    table, r = found
    pixels(name) = reduce(vcat, (window_pixels(table, g, name, k, r) for k in eachindex(stored(table, group_column(g, "window_pixel_start")))))
    return (; detector_nm=pixels("detector_nm"), radiance=pixels("radiance"), noise_sigma=pixels("noise_sigma"),
            modeled=pixels("modeled"), residual=pixels("residual"), mask=pixels("mask"))
end

#### The continuum of a row

"""
    continuum_model(format, path, row, window; spectral_interpolant=nothing)
    continuum_model(format, path, rows::AbstractVector, window; spectral_interpolant=nothing)

The [`ContinuumModel`](@ref) of `window` in row `row` (1-based along
`$COLUMNAR_ROW_DIMENSION`) of a columnar product: the model that
`continuum_model(fit, window)` gives for the fit in memory. The fit is the one of the fit group that fitted `window` in that row
(`<group>__fit_present`). The polynomial family, fit space, coordinate and
recipe SIF shape come from the product's `$CONTINUUM_WINDOWS_ATTRIBUTE`
attribute, the coefficients from `<group>__state` and their covariance from
`<group>__covariance`. Products store the covariance in Float32, so
uncertainties agree with those of the fit in memory to Float32 precision.

A tabulated SIF shape is interpolated with the product's recorded
`spectral_interpolation`. A built-in scheme is found by name. For a scheme defined outside IMAPDOAS, pass it as
`spectral_interpolant`; its name must match the recorded one.

Some models cannot be rebuilt from a columnar product, and the reader throws an
`ArgumentError` for them:

- A detector-polynomial coordinate is stored with the spectra: in the main
  table when it holds all spectra, or in the spectra table (`spectra_file`)
  when it holds this row. Without stored spectra for the row, the reader
  throws.
- A tabulated SIF shape that came from the scene input is not stored
  (`<group>__continuum_scene_sif_shape`). For such a window, rebuild the
  model from the fit in memory (`continuum_model(fit, window)`).

Every call reads the variables it needs whole, so pass all the rows you need
in one call.
"""
continuum_model(format::RetrievalIO.ProductFormat, path::AbstractString, row::Integer, window::AbstractString;
                spectral_interpolant::Union{Nothing,SpectralInterpolant}=nothing) =
    only(continuum_model(format, path, [row], window; spectral_interpolant))
function continuum_model(format::RetrievalIO.ProductFormat, path::AbstractString, rows::AbstractVector{<:Integer},
                         window::AbstractString; spectral_interpolant::Union{Nothing,SpectralInterpolant}=nothing)
    p = ColumnarProduct(format, path)
    windows = TOML.parse(product_attribute(p, CONTINUUM_WINDOWS_ATTRIBUTE))
    haskey(windows, window) || throw(ArgumentError("$(basename(path)) has no continuum window $window"))
    return [row_continuum_model(p, windows[window], Int(row), String(window), spectral_interpolant) for row in rows]
end

"""The fit group that fitted `window` in `row`."""
function fitted_group(p::ColumnarProduct, row, window)
    groups = [String(g) for g in text_list(product_attribute(p, FIT_GROUPS_ATTRIBUTE)) if window in split(g, FIT_GROUP_SEPARATOR)]
    present = filter(g -> stored(p, group_column(g, "fit_present"))[row] == 1, groups)
    isempty(present) && throw(ArgumentError("row $row of $(basename(p.path)) has no fit of window $window"))
    length(present) == 1 || throw(ArgumentError("row $row of $(basename(p.path)) has fits of window $window in several groups: $present"))
    return only(present)
end

function row_continuum_model(p::ColumnarProduct, meta, row, window, scheme)
    g = fitted_group(p, row, window)
    n(x) = group_column(g, x)
    basis = choice(POLYNOMIAL_BASES, meta["basis"], "$CONTINUUM_WINDOWS_ATTRIBUTE $window basis")
    space = choice(FIT_SPACES, meta["fit_space"], "$CONTINUUM_WINDOWS_ATTRIBUTE $window fit_space")
    names, kinds, owners = stored(p, n(STATE_SUFFIX)), stored(p, n("state_kind")), stored(p, n("state_window"))
    fitted = view(stored(p, n("state_fitted")), :, row) .== 1
    polynomial = [fitted_state(names, fitted, continuum_term_name(window, k), row) for k in 0:meta["degree"]]
    position = only(findall(==(window), stored(p, n(WINDOW_SUFFIX))))
    fluorescence, extra = columnar_fluorescence(space, p, g, meta, window, position, row, names, kinds, owners, fitted, scheme)
    scale = stored(p, n("continuum_radiance_scale"), "the product leaves out the continuum content")[position, row]
    covariance = Float64.(row_covariance(stored(p, n("covariance")), row))
    range_nm = meta["range_nm"]
    return assemble_continuum_model(basis, space, columnar_coordinate(basis, p, g, meta, position, row), fluorescence, extra, polynomial,
                                    view(stored(p, n("state")), :, row), covariance, scale, (range_nm[1], range_nm[2]))
end
function fitted_state(names, fitted, name, row)
    i = findfirst(==(name), names)
    (isnothing(i) || !fitted[i]) && throw(ArgumentError("row $row did not fit state $name"))
    return i
end
# One row's covariance as a full matrix, from either storage.
row_covariance(stored::AbstractMatrix, row) = RetrievalIO.unpack_lower(view(stored, :, row))
row_covariance(stored::AbstractArray{<:Any,3}, row) = permutedims(stored[:, :, row])

function columnar_fluorescence(::RadianceSpace, p, g, meta, window, position, row, names, kinds, owners, fitted, scheme)
    i = findfirst(==(sif_term_name(window)), names)
    (isnothing(i) || !fitted[i]) && return NoFluorescence(), Int[]
    return AdditiveFluorescence(columnar_sif_shape(p, g, meta, window, position, row, scheme)), [i]
end
function columnar_fluorescence(::LogRadianceSpace, p, g, meta, window, position, row, names, kinds, owners, fitted, scheme)
    i = findall(k -> fitted[k] && kinds[k] == kind_label(RelativeSIF) && window in split(owners[k], ","), eachindex(kinds))
    isempty(i) && return NoFluorescence(), Int[]
    return RelativeFluorescence(), [only(i)]
end

columnar_sif_shape(p, g, meta, window, position, row, scheme) =
    columnar_sif_shape(choice(RECORDED_SIF_SHAPES, meta["sif_shape"], "$CONTINUUM_WINDOWS_ATTRIBUTE $window sif_shape"),
                       p, g, meta, window, position, row, scheme)
columnar_sif_shape(::RecordedFlatShape, p, g, meta, window, position, row, scheme) = FlatFluorescenceShape()
columnar_sif_shape(::RecordedTableShape, p, g, meta, window, position, row, scheme) =
    TabulatedFluorescenceShape(meta["sif_shape_offset_nm"], meta["sif_shape_values"],
                               product_interpolant(product_attribute(p, "spectral_interpolation"), scheme), meta["center_nm"])
function columnar_sif_shape(::RecordedSceneShape, p, g, meta, window, position, row, scheme)
    code = stored(p, group_column(g, "continuum_scene_sif_shape"), "the product leaves out the continuum content")[position, row]
    code == SCENE_SIF_SHAPE_NONE && return FlatFluorescenceShape()
    throw(ArgumentError("row $row: window $window was fitted with the scene's tabulated SIF shape, which columnar products " *
                        "do not store; rebuild it from the fit and the scene input"))
end

columnar_coordinate(::PolynomialBasis, p, g, meta, position, row) = WavelengthCoordinate(meta["center_nm"], meta["half_width_nm"])
function columnar_coordinate(::DetectorPolynomial, p, g, meta, position, row)
    reference = stored(p, group_column(g, "continuum_detector_reference_id"), "the product leaves out the continuum content")[position, row]
    table, r = spectra_row(p, g, row)
    return DetectorCoordinate(window_pixels(table, g, "continuum_detector_nm", position, r),
                              window_pixels(table, g, "continuum_detector_id", position, r), reference)
end

"""
The table holding the spectra of fit group `g` in main-product row `row`, and
the row there: the main table when it holds all spectra, else the spectra
table where it holds this row; `nothing` without stored spectra.
"""
function spectra_table_row(p::ColumnarProduct, g, row)
    group_column(g, "modeled") in p.names && return p, row
    haskey(p.attributes, "spectra_file") || return nothing
    isnothing(p.spectra) && (p.spectra = ColumnarProduct(p.format, joinpath(dirname(p.path), p.attributes["spectra_file"])))
    r = findfirst(==(row - 1), stored(p.spectra, SPECTRA_ROW_INDEX_VARIABLE))
    return isnothing(r) ? nothing : (p.spectra, r)
end
function spectra_row(p::ColumnarProduct, g, row)
    found = spectra_table_row(p, g, row)
    isnothing(found) && throw(ArgumentError("row $row of $(basename(p.path)) has no stored spectra; a detector-polynomial " *
                                            "continuum needs the detector samples stored with them"))
    return found
end
function window_pixels(table::ColumnarProduct, g, name, position, row)
    start = stored(table, group_column(g, "window_pixel_start"))[position]
    count = stored(table, group_column(g, "window_channel_count"))[position, row]
    return stored(table, group_column(g, name))[start+1:start+count, row]
end
