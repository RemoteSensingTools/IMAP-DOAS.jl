# Check a columnar product against the HDF5 sounding product of the same
# run, independently of the writer's placement code: every value the HDF5
# product holds must be declared (or be a listed duplicate) and equal the
# columnar value at the position its own state names, window IDs and column
# IDs give. Positions the HDF5 product does not fill must hold fill.
#
# One module that each process loads once, like fixtures.jl. A test file starts with
#
#     isdefined(Main, :ColumnarEquivalence) || Base.include(Main, joinpath(@__DIR__, "columnar_equivalence.jl"))
#     using Main.ColumnarEquivalence
module ColumnarEquivalence

using IMAPDOAS, HDF5, Test, JET
# Loading the native OCO extension later would invalidate the run code compiled before it;
# load it with the helpers, before any run of this process compiles.
import InstrumentOperator
const IMC = IMAPDOAS
const RIO = IMAPDOAS.RetrievalIO

export compare_with_hdf5, ColumnarReader, check_equivalence, columnar_and_hdf5, product_extension,
       check_row_assembly, delivered_soundings

"""Every dataset and attribute below `g`, as `relative path => value`."""
function hdf5_values(g, prefix="")
    out = Dict{String,Any}()
    for k in keys(attributes(g))
        out[prefix * k] = read(attributes(g)[k])
    end
    for k in keys(g)
        node = g[k]
        if node isa HDF5.Group
            merge!(out, hdf5_values(node, prefix * k * "/"))
        else
            value = read(node)
            if eltype(value) <: NamedTuple                      # compound (prior trace): one entry per member
                for f in fieldnames(eltype(value))
                    out[prefix * k * "/" * String(f)] = [getfield(x, f) for x in value]
                end
            else
                out[prefix * k] = value
            end
        end
        close(node)
    end
    return out
end

"""Columns and statics by HDF5 path template, and a matcher for concrete paths."""
function path_index(cols)
    index = Dict{String,Any}()
    for c in cols
        isempty(c.path) || (index[c.path] = c)
    end
    return index
end
# The template and the window/column ID a concrete path matches.
function match_path(index, path)
    haskey(index, path) && return index[path], nothing
    parts = split(path, "/")
    length(parts) >= 3 || return nothing, nothing
    for placeholder in ("{window}", "{column}")
        template = join(vcat(parts[1], placeholder, parts[3:end]), "/")
        haskey(index, template) && return index[template], String(parts[2])
    end
    return nothing, nothing
end

struct ColumnarReader
    format::RIO.ProductFormat
    path::String
    cache::Dict{String,Any}
end
ColumnarReader(format, path) = ColumnarReader(format, path, Dict{String,Any}())
column(r::ColumnarReader, name) = get!(() -> RIO.read_variable(r.format, r.path, name), r.cache, name)

expected(c, x) = IMC.encode(c.encoding, IMC.column_eltype(c), x)
expected(c, x::AbstractArray) = expected.(Ref(c), x)
same(a, b) = isequal(a, b)
"""Whether a stored value holds the HDF5 value `x`."""
matches(encoding, c, got, x) = same(got, expected(c, x))
# A cloud class holds the HDF5 category through `idp_category_values`.
matches(e::IMC.CloudClasses, c, got, x) = got < length(e.categories) && same(e.categories[got+1], x)

"""Compare; returns (values compared, mismatches, undeclared HDF5 paths)."""
function compare_with_hdf5(description, h5path, reader::ColumnarReader; table=description.main, rows=nothing, rowmap=identity)
    mismatches, undeclared = String[], Set{String}()
    present = Set(v.name for v in table.schema.variables)
    # Paths the description leaves out on purpose (template form), for the main table only.
    omitted = Dict{String,Any}(p => true for p in (table === description.main ? description.omitted : String[]))
    compared = 0
    sounding_index = path_index(description.sounding)
    static_paths = Set(["names", "units", "kinds", "state_window", "polynomial_basis", "polynomial_degree", "fit_space",
                        "reflector_pressure_policy"])
    h5open(h5path) do f
        keys_sorted = sort!(parse.(Int, keys(f["soundings"])))
        for i in something(rows, keys_sorted)
            node = f["soundings/$i"]
            values = hdf5_values(node)
            fits = Dict{String,Dict{String,Any}}()
            for (p, x) in values
                parts = split(p, "/")
                if length(parts) >= 3 && parts[2] == "1" && any(g -> g.name == parts[1], description.groups)
                    get!(fits, String(parts[1]), Dict{String,Any}())[join(parts[3:end], "/")] = x
                    continue
                end
                c, id = match_path(sounding_index, p)
                if isnothing(c)
                    push!(undeclared, p)
                    continue
                end
                c.name in present || continue
                compared += 1
                got = column(reader, c.name)[rowmap(i)]
                want = x isa AbstractVector ? only(x) : x
                matches(c.encoding, c, got, want) || push!(mismatches, "row $i $(c.name): $got != $want")
            end
            # Groups this row did not fit: fit_present 0 and fill throughout their states.
            if table === description.main
                for g in description.groups
                    flag = column(reader, IMC.group_column(g, "fit_present"))[rowmap(i)]
                    same(flag, UInt8(haskey(fits, g.name))) || push!(mismatches, "row $i $(g.name): fit_present $flag")
                    haskey(fits, g.name) && continue
                    all(isnan, column(reader, IMC.group_column(g, "state"))[:, rowmap(i)]) ||
                        push!(mismatches, "row $i $(g.name): state of an absent group not fill")
                    compared += 1
                end
            end
            for (gname, fv) in fits
                g = IMC.group_description(description, gname)
                index = path_index(g.fields)
                names = String.(fv["names"])
                pos = [findfirst(==(n), g.states) for n in names]
                any(isnothing, pos) && (push!(mismatches, "row $i $gname: undeclared states $names"); continue)
                nonlinear = names[end-length(fv["nonlinear_initial"])+1:end]
                npos = [findfirst(==(n), g.nonlinear) for n in nonlinear]
                counts = Int.(fv["window_channel_count"])
                for (p, x) in fv
                    (p in static_paths || p in IMC.DUPLICATED_FIT_PATHS || hdf5_only(p) ||
                     !isnothing(first(match_path(omitted, p)))) && continue
                    c, id = match_path(index, p)
                    if isnothing(c)
                        push!(undeclared, "<group>/1/" * p)
                        continue
                    end
                    c.name in present || continue
                    stored = column(reader, c.name)
                    n = compare_value(c.placement, c, stored, rowmap(i), x, id, g, pos, npos, counts, mismatches)
                    compared += n
                end
                r = rowmap(i)
                compared += check_scene_sif_shape(reader, g, fv, r, present, mismatches)
                IMC.group_column(g, "state_fitted") in present || continue
                # States this row did not fit keep fill; state_fitted marks the fitted ones.
                fitted = column(reader, IMC.group_column(g, "state_fitted"))[:, r]
                same(findall(==(1), fitted), sort(pos)) && all(in((0, 1)), fitted) ||
                    push!(mismatches, "row $i $gname: state_fitted $fitted")
                state = column(reader, IMC.group_column(g, "state"))[:, r]
                all(isnan, state[setdiff(eachindex(g.states), pos)]) || push!(mismatches, "row $i $gname: unfitted state not fill")
                # Static descriptions agree with what the fit wrote.
                for (p, static) in (("units", "state_units"), ("kinds", "state_kind"), ("state_window", "state_window"))
                    haskey(fv, p) || continue
                    same(column(reader, IMC.group_column(g, static))[pos], String.(fv[p])) ||
                        push!(mismatches, "row $i $gname: static $static differs from HDF5 $p")
                end
            end
            close(node)
        end
    end
    return (; compared, mismatches, undeclared)
end

hdf5_only(p) = first(split(p, "/")) in IMC.HDF5_ONLY_FIT_PATHS
"""The scene SIF shape flag of each window says whether the HDF5 fit stores a scene shape."""
function check_scene_sif_shape(reader, g, fv, r, present, mismatches)
    name = IMC.group_column(g, "continuum_scene_sif_shape")
    name in present || return 0
    for (k, w) in enumerate(g.windows)
        stored = any(p -> startswith(p, "continuum_sif_shape/$w/"), keys(fv))
        same(column(reader, name)[k, r], stored ? IMC.SCENE_SIF_SHAPE_TABULATED : IMC.SCENE_SIF_SHAPE_NONE) ||
            push!(mismatches, "row $r $(g.name): continuum_scene_sif_shape of $w")
    end
    return length(g.windows)
end

compare_value(::IMC.Scalar, c, stored, i, x, id, g, pos, npos, counts, mm) =
    record(mm, same(stored[i], expected(c, x isa AbstractArray ? only(x) : x)), "$(c.name) row $i")
compare_value(::IMC.OnStates, c, stored, i, x, id, g, pos, npos, counts, mm) =
    record(mm, same(stored[pos, i], expected(c, x)), "$(c.name) row $i")
compare_value(::IMC.OnNonlinear, c, stored, i, x, id, g, pos, npos, counts, mm) =
    record(mm, same(stored[npos, i], expected(c, x)), "$(c.name) row $i")
function compare_value(::IMC.PackedStates, c, stored, i, x, id, g, pos, npos, counts, mm)
    ok = all(same(stored[RIO.packed_index(max(pos[a], pos[b]), min(pos[a], pos[b])), i], expected(c, x[a, b]))
             for a in eachindex(pos), b in eachindex(pos))
    return record(mm, ok, "$(c.name) row $i")
end
# stored Julia (state_true, state, row): NumPy reads [row, i, j] = M[i, j].
compare_value(::IMC.StateMatrix, c, stored, i, x, id, g, pos, npos, counts, mm) =
    record(mm, all(same(stored[pos[b], pos[a], i], expected(c, x[a, b])) for a in eachindex(pos), b in eachindex(pos)),
           "$(c.name) row $i")
function compare_value(::IMC.OnWindows, c, stored, i, x, id, g, pos, npos, counts, mm)
    isnothing(id) && return record(mm, same(stored[:, i], expected(c, x)), "$(c.name) row $i")
    k = findfirst(==(id), g.windows)
    return record(mm, same(stored[k, i], expected(c, x)), "$(c.name) window $id row $i")
end
function compare_value(::IMC.OnColumns, c, stored, i, x, id, g, pos, npos, counts, mm)
    k = findfirst(==(id), g.columns)
    return record(mm, !isnothing(k) && same(stored[k, i], expected(c, x)), "$(c.name) column $id row $i")
end
function compare_value(::IMC.ColumnKernels, c, stored, i, x, id, g, pos, npos, counts, mm)
    k = findfirst(==(id), g.columns)
    return record(mm, !isnothing(k) && same(stored[pos, k, i], expected(c, x)), "$(c.name) column $id row $i")
end
# A path without a window holds the pixels of every window in turn; a path naming a window, that window's.
function compare_value(::IMC.OnPixels, c, stored, i, x, id, g, pos, npos, counts, mm)
    start = IMC.pixel_start(g)
    parts = cumsum(vcat(0, counts))
    windows = isnothing(id) ? eachindex(counts) : (findfirst(==(id), g.windows),)
    values(k) = isnothing(id) ? x[parts[k]+1:parts[k+1]] : x
    ok = all(same(stored[start[k]+1:start[k]+counts[k], i], expected(c, values(k))) for k in windows)
    # Padding after each window's pixels keeps the fill.
    padding = (stored[start[k]+counts[k]+1:start[k]+g.pixel_capacity[k], i] for k in windows)
    ok &= all(p -> all(y -> same(y, IMC.column_fill(c)), p), padding)
    return record(mm, ok, "$(c.name) row $i")
end
record(mm, ok, what) = (ok || push!(mm, what); 1)

"""
Check the columnar product at `path` written by `run` against the HDF5 product
`h5` of the same soundings: every HDF5 value declared and equal. Returns the check.
"""
function check_equivalence(run, h5, path)
    check = compare_with_hdf5(IMC.describe_product(run, run.product), h5, ColumnarReader(run.product.format, path))
    @test isempty(check.undeclared)
    @test isempty(check.mismatches)
    @test check.compared > 0
    isempty(check.mismatches) || foreach(println, first(check.mismatches, 10))
    isempty(check.undeclared) || println("undeclared: ", sort!(collect(check.undeclared)))
    return check
end

product_extension(::RIO.ZarrStore) = "zarr"
product_extension(::RIO.ProductFormat) = "nc"

"""
Run `recipe` on `scene` into an HDF5 sounding product `<stem>.h5` and into
`product`, and check that they agree. Returns the columnar run, both paths and the check.
"""
function columnar_and_hdf5(recipe, scene, stem, product)
    h5 = IMC.run_retrieval(IMC.Run(recipe; scene, output=stem * ".h5"))
    run = IMC.Run(recipe; scene, output=stem * "." * product_extension(product.format), product)
    path = IMC.run_retrieval(run)
    return (; run, h5, path, check=check_equivalence(run, h5, path))
end

#### Row assembly: no dynamic dispatch below the per-group barrier, no per-row allocation

"""A product that keeps every delivered sounding (its scene and fit results)."""
struct Delivered <: IMC.ProductOutput
    soundings::Vector{Any}
end
IMC.with_product(f, c::Delivered, r) = (f(c); r.output)
IMC.product_attributes(c::Delivered) = Dict{String,Any}()
IMC.write_sounding!(c::Delivered, i, scene, results; prior_sources, recipe, products) = push!(c.soundings, (scene, results))
IMC.finish_product!(c::Delivered, recipe, ids, prior_sources, checkpoint, late_attributes) = nothing

"""The soundings `run` delivers to its product."""
function delivered_soundings(run)
    c = Delivered(Any[])
    IMC.run_retrieval(IMC.with_fields(run; output=run.output * ".unused", product=c))
    return c.soundings
end

"""One batch of `soundings`, queued the way `write_sounding!` queues them."""
function pending_batch(recipe, soundings; l1b=nothing)
    p = IMC.PendingRows(1, length(soundings))
    sources = Dict{String,UInt32}()
    for (scene, results) in soundings
        start = length(p.codes)
        IMC.register_codes!(p.codes, sources, results)
        push!(p.soundings, IMC.PendingSounding(IMC.sounding_record(scene, l1b), IMC.window_records(scene), results,
                                               IMC.sounding_products(recipe, scene, results), start))
    end
    return p
end

function assemble_rows!(a, c, p)
    for (j, s) in enumerate(p.soundings)
        c.j, c.row = j, j
        IMC.assemble_row!(a, c, s)
    end
    return c
end

"""
Check the row assembly of `soundings` for `product`: heap bytes per row
within `COLUMNAR_ROW_ALLOCATION_BOUND_BYTES`, and no runtime dispatch below
the per-row and per-group function barriers (JET). Returns the bytes per row.
"""
function check_row_assembly(run, product, soundings)
    d = IMC.describe_product(run, product)
    a = IMC.Assembler(d, product.spectra, product.violations, IMC.BatchOutcomes())
    p = pending_batch(run.recipe, soundings; l1b=IMC.read_l1b(run))
    b = RIO.RowBatch(d.main.schema, 1:length(p.soundings))
    c = IMC.FillContext(d, IMC.RowWorkspace(d), IMC.Violations(), p.codes, b, d.main.schema)
    assemble_rows!(a, c, p)
    per_row = @allocated(assemble_rows!(a, c, p)) / length(p.soundings)
    @test per_row <= IMC.COLUMNAR_ROW_ALLOCATION_BOUND_BYTES
    @test IMC.violation_count(c.violations) == 0
    s = first(p.soundings)
    c.j, c.row = 1, 1
    JET.@test_opt target_modules=(IMC,) IMC.store_slots!(b, d.main.schema, 1, d.main.sounding.slots,
        IMC.SoundingView(s.scene, s.results, s.products), nothing, c.violations, 1)
    for (k, result) in enumerate(s.results)
        isempty(result.fits) && continue
        c.group = findfirst(g -> g.windows == result.windows, d.groups)
        JET.@test_opt target_modules=(IMC,) IMC.fill_group!(c, d.main.groups[c.group], result.fits, s.windows[k])
    end
    return per_row
end

end # module ColumnarEquivalence
