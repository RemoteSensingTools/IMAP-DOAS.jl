# The declared columnar product: every variable, its axes, element type,
# units and meaning, built from the run (recipe, input and product options)
# before the first sounding is fitted. Nothing is inferred from the values.
#
#   describe_product(run, output) -> ProductDescription
#
# A fit group (windows joined by shared states, `a+b`) contributes columns
# `a+b__<field>` on its own axes: the full state in the recipe's solver order
# (`linear_terms`, then `ordered_states`), the nonlinear states, its windows,
# window-blocked detector pixels and its column products. A sounding row
# whose fit lacks a state, a window value or a whole group (fire split,
# potassium candidates, relative SIF, …) keeps the fill there. A value that
# does not fit its declaration (unknown state, too many pixels, an integer
# out of range, an unknown status label) is a schema violation: counted,
# reported in the product and fatal for the run's QA (see `Violations`).
#
# New content is a new `column(...)` entry in `fit_columns` or
# `sounding_columns` (name, element type, placement, getter, units,
# long_name); a new axis is a new `Placement` with `placement_dims` and
# `place!` methods.

#### Axes of a fit group

"""Where the values of a column go within one row."""
abstract type Placement end
"""One value."""
struct Scalar <: Placement end
"""A vector over the fit's full state (`fit.names` order), stored at each state's declared position."""
struct OnStates <: Placement end
"""0/1 over the declared states: 1 at the states this row fitted, 0 elsewhere (never fill in a fitted row)."""
struct StateMask <: Placement end
"""A vector over the fit's nonlinear states, stored at each state's declared position."""
struct OnNonlinear <: Placement end
"""A symmetric state × state matrix stored as its packed lower triangle (`RetrievalIO.pack_lower!` order)."""
struct PackedStates <: Placement end
"""A full state × state matrix `M[i, j]` stored so that C/NumPy order reads `[row, i, j]`."""
struct StateMatrix <: Placement end
"""A vector over the group's windows, in the group's window order."""
struct OnWindows <: Placement end
"""Detector pixels concatenated over the group's windows; window `k` occupies its own declared block."""
struct OnPixels <: Placement end
"""A vector over the fit's column products (`fit.columns` ids), stored at each product's declared position."""
struct OnColumns <: Placement end
"""Column averaging kernels: per column product a vector over the full state (stored `[row, column, state_true]`)."""
struct ColumnKernels <: Placement end

"""Element encoding: numbers stored as the declared type."""
struct Plain end
"""
    Enumeration(meanings)

Labels stored as UInt8 codes `0:n-1` with CF `flag_values`/`flag_meanings`;
an unknown label is a schema violation.
"""
struct Enumeration
    meanings::Vector{String}
    codes::Dict{String,UInt8}
    symbols::Dict{Symbol,UInt8}    # the same codes, for labels that arrive as Symbols (no String conversion per row)
end
function Enumeration(meanings)
    m = collect(String, meanings)
    allunique(m) || throw(ArgumentError("enumeration meanings repeat: $m"))
    length(m) < RetrievalIO.default_fill(UInt8) || throw(ArgumentError("too many enumeration meanings"))
    any(x -> occursin(' ', x) || isempty(x), m) && throw(ArgumentError("flag meanings must be single non-empty words: $m"))
    return Enumeration(m, Dict(x => UInt8(i - 1) for (i, x) in enumerate(m)), Dict(Symbol(x) => UInt8(i - 1) for (i, x) in enumerate(m)))
end
"""
    CloudClasses()

Cloud classes stored as UInt8 codes, one meaning each (CF `flag_values`/
`flag_meanings`), from an `idp_cloud` result: its outcome, or for classified
soundings its category (`CLOUD_UNCLASSIFIED_CATEGORIES`,
`CLOUD_CLASSIFIED_CLASSES`). `idp_category_values` gives the IDP category of
each code.
"""
struct CloudClasses
    outcomes::Dict{Symbol,UInt8}     # code of each unclassified outcome
    classified::Dict{Int8,UInt8}     # code of a classified sounding, by category
    meanings::Vector{String}
    categories::Vector{Int8}         # IDP category of each code
end
function CloudClasses()
    outcomes = keys(CLOUD_UNCLASSIFIED_CATEGORIES)
    n = length(outcomes)
    return CloudClasses(Dict(o => UInt8(i - 1) for (i, o) in enumerate(outcomes)),
        Dict(Int8(last(c)) => UInt8(n + i - 1) for (i, c) in enumerate(CLOUD_CLASSIFIED_CLASSES)),
        vcat(String.(collect(outcomes)), String[first(c) for c in CLOUD_CLASSIFIED_CLASSES]),
        Int8.(vcat(collect(values(CLOUD_UNCLASSIFIED_CATEGORIES)), [last(c) for c in CLOUD_CLASSIFIED_CLASSES])))
end
encoding_attributes(e::CloudClasses) = Pair{String,Any}["flag_values" => UInt8.(0:length(e.meanings)-1),
    "flag_meanings" => join(e.meanings, " "), "idp_category_values" => e.categories]

encoding_attributes(::Plain) = Pair{String,Any}[]
encoding_attributes(e::Enumeration) = Pair{String,Any}["flag_values" => UInt8.(0:length(e.meanings)-1),
                                                     "flag_meanings" => join(e.meanings, " ")]


# Enumerations whose labels come from the solver tables in `src/retrieval/solve.jl`.
solver_labels(table) = [String(table[k]) for k in sort!(collect(keys(table)); by=Int)]
fit_status_enumeration() = Enumeration(solver_labels(batch_status_names))
stop_criterion_enumeration() = Enumeration(solver_labels(batch_criterion_names))
sif_reason_enumeration() = Enumeration(vcat(collect(SIF_REASON_MEANINGS), solver_labels(batch_status_names)))
operand_enumeration() = Enumeration(vcat(collect(RATIO_OPERAND_MEANINGS), solver_labels(batch_status_names)))

#### Columns

abstract type AbstractColumn end

"""
One declared variable: `name`, element type `T`, `placement` (its axes),
`encoding`, `get` (view -> value, `nothing` when absent in this row), its
attributes and the HDF5 sounding-product `path` it corresponds to ("" for
product-only variables). `content` is the `Content` it belongs to.
"""
struct Column{T,P<:Placement,E,G,M<:RetrievalIO.FillMarking,C<:Content} <: AbstractColumn
    name::String
    path::String
    placement::P
    encoding::E
    get::G
    attributes::Dict{String,Any}
    content::C
    marking::M
end
column_eltype(::Column{T}) where {T} = T
column_fill(::Column{T}) where {T} = RetrievalIO.default_fill(T)

function column(name, ::Type{T}, placement, get; units, long_name, path=name, content::Content=CoreContent(),
                encoding=Plain(), marking=RetrievalIO.MarkedFill(), extra...) where {T}
    attributes = Dict{String,Any}("units" => units, "long_name" => long_name)
    isempty(path) || (attributes[COLUMNAR_PATH_ATTRIBUTE] = path)
    for (k, v) in encoding_attributes(encoding)
        attributes[k] = v
    end
    for (k, v) in extra
        attributes[String(k)] = v
    end
    return Column{T,typeof(placement),typeof(encoding),typeof(get),typeof(marking),typeof(content)}(
        String(name), String(path), placement, encoding, get, attributes, content, marking)
end
flag_column(name, get; long_name, path=name, content=CoreContent(), placement=Scalar()) =
    column(name, UInt8, placement, get; units="1", long_name, path, content, encoding=Plain(),
           flag_values=UInt8[0, 1], flag_meanings=join(BOOLEAN_FLAG_MEANINGS, " "))

#### Fit groups

"""What the recipe and input declare about one fit group."""
struct GroupDescription
    name::String
    windows::Vector{String}
    fit_space::Vector{String}
    basis::Vector{String}
    degree::Vector{Int}
    sif_reference_nm::Vector{Float64}
    sif_to_mw_m2_sr_nm::Vector{Float64}
    states::Vector{String}
    units::Vector{String}
    kinds::Vector{String}
    owners::Vector{String}
    nonlinear::Vector{String}
    columns::Vector{String}
    pixel_capacity::Vector{Int}
    reflector_policy::Vector{String}
    fields::Vector{AbstractColumn}
end
pixel_start(g::GroupDescription) = cumsum(vcat(0, g.pixel_capacity[1:end-1]))
dimension(g::GroupDescription, suffix) = string(g.name, COLUMNAR_NAME_SEPARATOR, suffix)
group_column(g::GroupDescription, field) = group_column(g.name, field)
group_column(group::AbstractString, field) = string(group, COLUMNAR_NAME_SEPARATOR, field)

placement_dims(::Scalar, g) = String[]
placement_dims(::Union{OnStates,StateMask}, g) = [dimension(g, STATE_SUFFIX)]
placement_dims(::OnNonlinear, g) = [dimension(g, NONLINEAR_SUFFIX)]
placement_dims(::PackedStates, g) = [dimension(g, STATE_PAIR_SUFFIX)]
placement_dims(::StateMatrix, g) = [dimension(g, STATE_TRUE_SUFFIX), dimension(g, STATE_SUFFIX)]
placement_dims(::OnWindows, g) = [dimension(g, WINDOW_SUFFIX)]
placement_dims(::OnPixels, g) = [dimension(g, PIXEL_SUFFIX)]
placement_dims(::OnColumns, g) = [dimension(g, COLUMN_PRODUCT_SUFFIX)]
placement_dims(::ColumnKernels, g) = [dimension(g, STATE_TRUE_SUFFIX), dimension(g, COLUMN_PRODUCT_SUFFIX)]

axis_length(g::GroupDescription, ::Scalar) = 1
axis_length(g::GroupDescription, ::Union{OnStates,StateMask,PackedStates,StateMatrix}) = length(g.states)
axis_length(g::GroupDescription, ::OnNonlinear) = length(g.nonlinear)
axis_length(g::GroupDescription, ::OnWindows) = length(g.windows)
axis_length(g::GroupDescription, ::OnPixels) = sum(g.pixel_capacity; init=0)
axis_length(g::GroupDescription, ::Union{OnColumns,ColumnKernels}) = length(g.columns)
"""A column is declared only where its axes exist (no nonlinear states: no nonlinear columns)."""
declared(g::GroupDescription, c::Column) = axis_length(g, c.placement) > 0

group_dimensions(g::GroupDescription) = [dimension(g, STATE_SUFFIX) => length(g.states),
    dimension(g, STATE_TRUE_SUFFIX) => length(g.states),
    dimension(g, STATE_PAIR_SUFFIX) => RetrievalIO.packed_length(length(g.states)),
    dimension(g, NONLINEAR_SUFFIX) => length(g.nonlinear), dimension(g, WINDOW_SUFFIX) => length(g.windows),
    dimension(g, PIXEL_SUFFIX) => sum(g.pixel_capacity; init=0), dimension(g, COLUMN_PRODUCT_SUFFIX) => length(g.columns)]

#### The product

"""Row variable `k` of a table, filled by `column`."""
struct Slot{C<:AbstractColumn}
    k::Int
    column::C
end
"""The slots of one table part, held by reference so that they pass a function barrier without a copy."""
mutable struct Slots{T<:Tuple}
    const slots::T
end

"""
A table of the product: its schema and which column fills which variable.
The slots are tuples of concretely typed columns, so that filling a row
compiles to one static call per column: `sounding` for the sounding-level
columns, `groups[i]` for the columns of `ProductDescription.groups[i]`
(no slots where this table holds none of them).
"""
struct TableDescription{S<:Slots,G<:Tuple}
    schema::RetrievalIO.ProductSchema
    sounding::S
    groups::G
end

"""
The declared columnar product of a run: its fit groups, the main table and
(for sampled spectra) the spectra table. `schema_sha256` is the
`RetrievalIO.schema_fingerprint` of the main table.
"""
struct ProductDescription{M<:TableDescription,S<:TableDescription}
    groups::Vector{GroupDescription}
    sounding::Vector{AbstractColumn}
    main::M
    spectra::S
    schema_sha256::String
    omitted::Vector{String}
end

"""IDs must not contain the name separator (they would make column names ambiguous)."""
function check_id(id, what)
    occursin(COLUMNAR_NAME_SEPARATOR, id) &&
        throw(ArgumentError("$what $(repr(id)) contains $(repr(COLUMNAR_NAME_SEPARATOR)), the columnar name separator"))
    return id
end

# A window as one sounding sees it: fire soundings fit no emission; other
# soundings drop fire-only potassium lines (`scene_window`, `select_potassium_model`).
active_state_ids(recipe, w, fire) = (a = scene_window(w, fire);
    [s.id for s in window_states(recipe, w) if emission_state_enabled(s, a.emission, !isnothing(a.potassium))])

"""The windows of each fit group a sounding can have, fire and non-fire."""
function possible_groups(recipe)
    windows = collect(recipe.windows)
    groups = Dict{String,Vector{Int}}()
    for fire in (false, true)
        linked = connected_windows([(; states=active_state_ids(recipe, w, fire)) for w in windows])
        for ix in linked
            groups[join([windows[i].id for i in ix], FIT_GROUP_SEPARATOR)] = ix
        end
    end
    return sort!(collect(groups); by=p -> (first(last(p)), length(last(p)), first(p)))
end

# The maximal state of a group (every term any of its soundings can fit),
# in solver order: each window's linear terms, then the nonlinear states.
function group_states(recipe, ws)
    terms = linear_terms([(; window=w) for w in ws])
    states = ordered_states([(; states=window_states(recipe, w)) for w in ws])
    any(s -> s.id in (t.name for t in terms), states) &&
        throw(ArgumentError("a state ID collides with a generated continuum or emission coefficient"))
    return terms, states
end


# Gases with a column product per window: native OCO windows report fitted
# profile gases only; scene files report every absorber with a prepared VMR.
profile_species(::GasProfileState, s) = (s.species,)
profile_species(::StateKind, s) = ()
fitted_species(recipe, w) = unique!([g for s in window_states(recipe, w) for g in profile_species(s.kind, s)])
column_species(::OCOInput, recipe, w) = fitted_species(recipe, w)
column_species(::AbstractString, recipe, w) = unique!(vcat(w.fixed_gases, fitted_species(recipe, w)))

effective_oxygen(recipe, w) = any(s -> effective_oxygen_path(s.kind), window_states(recipe, w))

"""
Unit of a window's radiance × `radiance_scale_photons`, as the run input
declares it (`radiance_units`). The product converts SIF to mW m-2 sr-1 nm-1
only for `PhotonRadiance`.
"""
abstract type RadianceUnits end
"""Photon spectral radiance in photons s-1 m-2 sr-1 um-1: the OCO L1B unit."""
struct PhotonRadiance <: RadianceUnits end
"""A unit the input does not state; the product keeps the scene's radiance units."""
struct UndeclaredRadianceUnits <: RadianceUnits end
"""
    radiance_units(input, window) -> RadianceUnits

Native OCO input is photon radiance. A scene file declares photon radiance for
a window by giving it `radiance_scale_photons` (dataset or attribute) in every
sounding, as the scene contract requires (docs/scene.md); otherwise its unit
is undeclared.
"""
radiance_units(::OCOInput, w) = PhotonRadiance()
radiance_units(path::AbstractString, w) = h5open(path, "r") do f
    all(node -> declares_photon_radiance(node, "windows/$(w.id)"), scene_nodes(f)) ?
        PhotonRadiance() : UndeclaredRadianceUnits()
end
function declares_photon_radiance(node, path)
    haskey(node, path) || return false
    return with_subgroup(g -> haskey(g, "radiance_scale_photons") || haskey(attributes(g), "radiance_scale_photons"),
                         node, path)
end
"""
    sif_to_mw_m2_sr_nm(units, emission, reference_nm)

Factor from SIF in photon radiance to mW m-2 sr-1 nm-1 at the window's
`reference_nm` (`photon_to_mw_m2_sr_nm`), or NaN where it means nothing: a
window without emission, or radiance in undeclared units.
"""
sif_to_mw_m2_sr_nm(::PhotonRadiance, ::Union{ApparentSIF,SurfaceSIF}, reference_nm) = photon_to_mw_m2_sr_nm(reference_nm)
sif_to_mw_m2_sr_nm(::PhotonRadiance, ::NoEmission, reference_nm) = NaN
sif_to_mw_m2_sr_nm(::UndeclaredRadianceUnits, emission, reference_nm) = NaN
"""Whether a fit group has a window whose SIF converts to mW m-2 sr-1 nm-1 (the conversion table is written)."""
converts_sif_to_energy(g) = any(isfinite, g.sif_to_mw_m2_sr_nm)

"""
    describe_product(run, output) -> ProductDescription

Declare the columnar product of `run` from its recipe, input and product
options, before any sounding is read.
"""
function describe_product(r, o::ColumnarOutput)
    recipe = r.recipe
    foreach(w -> check_id(w.id, "window ID"), recipe.windows)
    foreach(s -> check_id(s.id, "state ID"), recipe.states)
    unknown = setdiff(keys(o.pixel_capacity), [w.id for w in recipe.windows])
    isempty(unknown) || throw(ArgumentError("product.pixel_capacity names unknown windows $(collect(unknown))"))
    spectra_kept = keeps_spectra(o.spectra)
    units = Dict(w.id => radiance_units(r.scene, w) for w in recipe.windows)
    groups = map(possible_groups(recipe)) do (name, ix)
        ws = [recipe.windows[i] for i in ix]
        terms, states = group_states(recipe, ws)
        owners(id) = join([w.id for w in ws if id in w.states], ",")
        g = GroupDescription(name, [w.id for w in ws], [fit_space_name(w.fit_space) for w in ws],
            [basis_name(w.polynomial.basis) for w in ws], [w.degree for w in ws],
            [Float64(w.reference_nm) for w in ws],
            [sif_to_mw_m2_sr_nm(units[w.id], w.emission, Float64(w.reference_nm)) for w in ws],
            vcat([t.name for t in terms], [s.id for s in states]),
            vcat([t.unit for t in terms], [s.unit for s in states]),
            vcat([t.kind for t in terms], [state_kind_label(s.kind) for s in states]),
            vcat([t.window for t in terms], [owners(s.id) for s in states]),
            [s.id for s in states],
            [string(w.id, ".", gas) for w in ws for gas in column_species(r.scene, recipe, w)],
            spectra_kept ? [pixel_capacity(o, r.scene, w) for w in ws] : Int[],
            any(w -> effective_oxygen(recipe, w), ws) ?
                [effective_oxygen(recipe, w) ? "effective_oxygen_path" : "" for w in ws] : String[],
            AbstractColumn[])
        allunique(g.states) || throw(ArgumentError("fit group $name repeats a state name"))
        candidates = fit_columns(g, recipe, ws, o.covariance)
        append!(g.fields, filter(c -> declared(g, c) && declared_content(o, c.content), candidates))
        g, String[c.path for c in candidates if !(c in g.fields)]
    end
    omitted = sort!(unique!(reduce(vcat, last.(groups); init=String[])))
    groups = first.(groups)
    fields = l1b_fields(r.scene)
    sounding = filter(c -> declared_content(o, c.content),
                      vcat(sounding_columns(recipe, fields; emission_screen=r.emission_screen), l1b_columns(fields), fit_present_columns(groups)))
    main_content = main_table_content(o.spectra)
    main = table_description(COLUMNAR_ROW_DIMENSION, sounding, groups, main_content)
    add_coordinates!(fields, main.schema)
    spectra = spectra_table_description(groups)
    # HDF5 paths the main table does not hold: optional content left out, axes this recipe lacks, spectra by policy.
    append!(omitted, String[c.path for g in groups for c in g.fields if !main_content(c)])
    return ProductDescription(groups, sounding, main, spectra, RetrievalIO.schema_fingerprint(main.schema),
                              sort!(unique!(filter(!isempty, omitted))))
end

keeps_spectra(::NoSpectra) = false
keeps_spectra(::Union{AllSpectra,SampledSpectra}) = true
"""Which columns go to the main table (`in_main_table`)."""
main_table_content(p::SpectraPolicy) = c -> in_main_table(p, c.content)

#### Detector pixel capacity

# Window `w`'s pixel block holds this many detectors in every row. It must not
# depend on the orbit (headers of one recipe are identical), so it comes from
# the product options or a fixed detector selection, never from L1B dispersion.
function pixel_capacity(o::ColumnarOutput, input, w)
    haskey(o.pixel_capacity, w.id) && return o.pixel_capacity[w.id]
    return input_pixel_capacity(input, w)
end
function input_pixel_capacity(input::OCOInput, w)
    mapped = get(input.detector_pixels, w.id, nothing)
    isnothing(mapped) || return maximum(length, values(mapped))
    haskey(input.pixel_ranges, w.id) && return length(input.pixel_ranges[w.id])
    throw(ArgumentError("columnar spectra need a declared pixel capacity for window $(w.id): give " *
                        "oco.detector_pixel_map, oco.pixel_ranges.$(w.id) or product.pixel_capacity.$(w.id)"))
end
# Scene files: the longest detector grid any sounding has for the window.
input_pixel_capacity(path::AbstractString, w) = h5open(f -> maximum(node -> scene_detector_count(node, w.id), scene_nodes(f)), path, "r")
"""The sounding groups of a scene file: each `soundings/<id>`, or the file itself for one sounding."""
scene_nodes(f) = haskey(f, "soundings") ? [f["soundings/$k"] for k in keys(f["soundings"]::Group)] : [f]
function scene_detector_count(node, id)
    key = "windows/$id/detector_nm"
    haskey(node, key) || throw(ArgumentError("scene lacks $key; give product.pixel_capacity.$id"))
    return length(node[key])
end

#### Static coordinates and tables

text_static(name, values, dims; attributes...) = RetrievalIO.StaticVariable(name,
    RetrievalIO.FixedText{max(1, maximum(ncodeunits, values; init=0))}.(values), dims;
    attributes=Dict{String,Any}(String(k) => v for (k, v) in attributes))

function group_statics(g::GroupDescription, pixels::Bool)
    state, window = dimension(g, STATE_SUFFIX), dimension(g, WINDOW_SUFFIX)
    statics = [
        text_static(state, g.states, [state]; long_name="state names of fit group $(g.name) in solver order",
                    hdf5_path="names", units="1"),
        text_static(dimension(g, STATE_TRUE_SUFFIX), g.states, [dimension(g, STATE_TRUE_SUFFIX)];
                    long_name="state names along the true-state axis of averaging kernels", units="1"),
        text_static(group_column(g, "state_units"), g.units, [state]; long_name="units of each state", hdf5_path="units", units="1"),
        text_static(group_column(g, "state_kind"), g.kinds, [state]; long_name="kind of each state", hdf5_path="kinds", units="1"),
        text_static(group_column(g, "state_window"), g.owners, [state];
                    long_name="windows owning each state (comma separated)", hdf5_path="state_window", units="1"),
        text_static(window, g.windows, [window]; long_name="window IDs of fit group $(g.name)", units="1"),
        text_static(group_column(g, "polynomial_basis"), g.basis, [window]; long_name="continuum polynomial basis",
                    hdf5_path="polynomial_basis", units="1"),
        RetrievalIO.StaticVariable(group_column(g, "polynomial_degree"), Int16.(g.degree), [window];
            attributes=Dict{String,Any}("long_name" => "continuum polynomial degree", "units" => "1",
                                        COLUMNAR_PATH_ATTRIBUTE => "polynomial_degree")),
        text_static(group_column(g, "fit_space"), g.fit_space, [window]; long_name="space the window is fitted in",
                    hdf5_path="fit_space", units="1"),
        RetrievalIO.StaticVariable(group_column(g, "sif_reference_nm"), g.sif_reference_nm, [window];
            attributes=Dict{String,Any}("long_name" => "SIF label and photon-energy wavelength. Radiance-space windows: " *
                "SIF is at this wavelength under the window's SIF shape. log_radiance windows: the amplitude is " *
                "continuum x relative SIF at the reported detector pixel, converted with h c / this wavelength " *
                "(heritage label convention).", "units" => "nm"))]
    converts_sif_to_energy(g) && push!(statics, RetrievalIO.StaticVariable(
        group_column(g, "sif_to_mw_m2_sr_nm_per_photon_radiance"), g.sif_to_mw_m2_sr_nm, [window];
        attributes=Dict{String,Any}("long_name" => "h c / sif_reference_nm: converts SIF in photons s-1 m-2 sr-1 um-1 " *
                                                   "to mW m-2 sr-1 nm-1 (the W to mW and um-1 to nm-1 factors cancel); " *
                                                   "NaN for a window without emission. " * POLARIZATION_NOTE,
                                    "units" => "mW m-2 sr-1 nm-1 per (photons s-1 m-2 sr-1 um-1)")))
    isempty(g.nonlinear) || push!(statics, text_static(dimension(g, NONLINEAR_SUFFIX), g.nonlinear,
        [dimension(g, NONLINEAR_SUFFIX)]; long_name="nonlinear state names of fit group $(g.name)", units="1"))
    isempty(g.columns) || push!(statics, text_static(dimension(g, COLUMN_PRODUCT_SUFFIX), g.columns,
        [dimension(g, COLUMN_PRODUCT_SUFFIX)]; long_name="column product IDs (<window>.<gas>)", units="1"))
    isempty(g.reflector_policy) || push!(statics, text_static(group_column(g, "reflector_pressure_policy"),
        g.reflector_policy, [window]; long_name="reflector pressure policy of each window",
        hdf5_path="reflector_pressure_policy", units="1"))
    if pixels
        push!(statics, RetrievalIO.StaticVariable(group_column(g, "window_pixel_start"), Int32.(pixel_start(g)), [window];
            attributes=Dict{String,Any}("long_name" => "0-based start of each window's block on the pixel axis",
                                        "units" => "1", "index_base" => Int32(0))))
        push!(statics, RetrievalIO.StaticVariable(group_column(g, "window_pixel_capacity"), Int32.(g.pixel_capacity), [window];
            attributes=Dict{String,Any}("long_name" => "length of each window's block on the pixel axis; " *
                "the first window_channel_count entries are valid", "units" => "1")))
    end
    return statics
end

function table_description(row_dimension, sounding, groups, keep; leading=AbstractColumn[])
    vars = RetrievalIO.Variable[]
    sounding_slots = Slot[]
    dims = RetrievalIO.Dimension[]
    for c in vcat(leading, filter(keep, sounding))
        push!(vars, variable(c, nothing))
        push!(sounding_slots, Slot(length(vars), c))
        for (name, n) in sounding_dimensions(c.placement)
            any(d -> d.name == name, dims) || push!(dims, RetrievalIO.Dimension(name, n))
        end
    end
    statics = RetrievalIO.StaticVariable[]
    group_slots = map(groups) do g
        fields = filter(keep, g.fields)
        isempty(fields) && return Slots(())
        list = Slot[]
        for c in fields
            push!(vars, variable(c, g))
            push!(list, Slot(length(vars), c))
        end
        used = Set(d for v in vars[[x.k for x in list]] for d in v.dims)
        pixels = dimension(g, PIXEL_SUFFIX) in used
        # Coordinates of the axes this table uses (no state names in a table without state variables).
        append!(statics, filter(st -> all(in(used), st.dims), group_statics(g, pixels)))
        for (name, n) in group_dimensions(g)
            name in used && push!(dims, RetrievalIO.Dimension(name, n))
        end
        return Slots(Tuple(list))
    end
    schema = RetrievalIO.ProductSchema(row_dimension, dims, vars; statics)
    return TableDescription(schema, Slots(Tuple(sounding_slots)), Tuple(group_slots))
end

variable(c::Column, g) = RetrievalIO.Variable(c.name, column_eltype(c), placement_dims(c.placement, g);
                                               attributes=c.attributes, marking=c.marking)

"""The spectra table: identifiers, the main row, why it was kept, every per-pixel column and the channel counts."""
function spectra_table_description(groups)
    leading = AbstractColumn[
        column(SPECTRA_ROW_INDEX_VARIABLE, Int32, Scalar(), v -> nothing; units="1", path="",
               long_name="0-based row of this spectrum's sounding along the main product's sounding dimension",
               marking=RetrievalIO.UnmarkedFill(), index_base=Int32(0)),
        column(SPECTRA_SELECTION_VARIABLE, UInt8, Scalar(), v -> nothing; units="1", path="",
               long_name="why the spectrum was kept (bitmask)", flag_masks=UInt8[b for b in SPECTRA_SELECTION_BITS],
               flag_meanings=join(string.(keys(SPECTRA_SELECTION_BITS)), " "))]
    keep(c) = in_spectra_table(c.content)
    ids = filter(keep, sounding_columns_identifiers())
    return table_description(SPECTRA_ROW_DIMENSION, ids, groups, keep; leading)
end

#### Lookups used by tests

group_description(d::ProductDescription, name) = d.groups[findfirst(g -> g.name == name, d.groups)]
