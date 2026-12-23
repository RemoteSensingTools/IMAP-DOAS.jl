# Checks of the retrieval product shared by the writer tests: the fits a run
# delivers to its product, the product read back against them (by the state
# names, window IDs and fit groups it stores, independently of the writer's
# placement code), and typed, allocation-free row assembly.
#
# One module that each process loads once, like fixtures.jl. A test file starts with
#
#     isdefined(Main, :ProductChecks) || Base.include(Main, joinpath(@__DIR__, "product_checks.jl"))
#     using Main.ProductChecks
module ProductChecks

using IMAPDOAS, Test, JET
# Loading the native OCO extension later would invalidate the run code compiled before it;
# load it with the helpers, before any run of this process compiles.
import InstrumentOperator
const IMC = IMAPDOAS
const RIO = IMAPDOAS.RetrievalIO

export product_extension, delivered_soundings, check_product_fits, check_units, check_row_assembly

product_extension(::RIO.ZarrStore) = "zarr"
product_extension(::RIO.ProductFormat) = "nc"

#### The delivered fits

"""A product that keeps every delivered sounding: its scene, fit results and derived products."""
struct Delivered <: IMC.ProductOutput
    soundings::Vector{Any}
end
IMC.with_product(f, c::Delivered, r) = (f(c); r.output)
IMC.product_attributes(c::Delivered) = Dict{String,Any}()
IMC.write_sounding!(c::Delivered, i, scene, results; prior_sources, recipe, products) = push!(c.soundings, (scene, results, products))
IMC.finish_product!(c::Delivered, recipe, ids, prior_sources, checkpoint, late_attributes) = nothing

"""The soundings `run` delivers to its product, as `(scene, results, products)` in delivery order."""
function delivered_soundings(run)
    c = Delivered(Any[])
    IMC.run_retrieval(IMC.with_fields(run; output=run.output * ".unused", product=c))
    return c.soundings
end

"""
Check the product at `path` written by `run` against the fits `run` delivers:
row `i` holds the `i`-th delivered sounding, and the first fit of each of its
fit groups, read back by `read_fit` (placed by the product's own state
names), equals the delivered fit at the stored precision. The other values
are placed by the IDs the product stores (`check_placed_values`), and fill
stays where a row lacks content (`check_fill`). Returns the number of fits
compared.
"""
function check_product_fits(run, path; soundings=delivered_soundings(run))
    format = run.product.format
    @test RIO.read_variable(format, path, "sounding_id") == [first(s).sounding_id for s in soundings]
    product = StoredProduct(run, path)
    compared = 0
    for (row, (scene, results, products)) in enumerate(soundings)
        check_sounding_values(product, run.recipe, row, scene, results, products)
        for (k, result) in enumerate(results)
            name = join(result.windows, IMC.FIT_GROUP_SEPARATOR)
            isempty(result.fits) && continue
            fit, stored = first(result.fits), read_fit(format, path, row, name)
            same_fit(stored, fit, IMC.window_groups(scene.groups)[k])
            @test check_placed_values(product, name, row, fit) > 0
            compared += 1
        end
    end
    check_fill(product, length(soundings))
    @test isempty(product.differing)
    @test compared > 0
    return compared
end

#### Declared units

"""Unit of every dimensional column, by its field name (the name without its fit group)."""
const PRODUCT_UNITS = Dict(field => unit for (unit, fields) in (
    "hPa" => ["surface_pressure_hpa"],
    "kg m-2" => ["h2o_anchor_kg_m2"],
    "molecules cm-2" => ["column_vertical_column", "column_vertical_column_sigma", "column_reference_vertical_column",
                         "column_dry_air_column", "numerator_column", "denominator_column"],
    "photons s-1 m-2 sr-1 um-1" => ["radiance_scale_photons"],
    "mW m-2 sr-1 nm-1 per (photons s-1 m-2 sr-1 um-1)" => ["sif_to_mw_m2_sr_nm_per_photon_radiance"],
    "mW m-2 sr-1" => ["potassium_area_mw_m2_sr", "potassium_sigma_mw_m2_sr"],
    "mW m-2 sr-1 nm" => ["potassium_area_fwhm_covariance_mw_m2_sr_nm"],
    "nm" => ["detector_nm", "continuum_detector_nm", "continuum_wavelength_nm", "sif_reference_nm", "potassium_intrinsic_fwhm_nm",
             "potassium_intrinsic_fwhm_sigma_nm", "potassium_lorentz_hwhm_nm"],
    "pm" => ["potassium_screen_seed_lorentz_hwhm_pm", "potassium_quick_lorentz_hwhm_pm"],
    "degree" => ["solar_zenith_angle", "solar_azimuth_angle", "sensor_zenith_angle", "sensor_azimuth_angle"],
    "degrees_north" => ["latitude", "latitude_bounds"], "degrees_east" => ["longitude", "longitude_bounds"],
    "m" => ["surface_altitude"], "percent" => ["land_fraction"], "s" => ["time_tai93"],
    "seconds since 1970-01-01 00:00:00" => ["time"]) for field in fields)

"""
The product `run` declares gives each field of `PRODUCT_UNITS` its unit, and gives none of these
units to another field: a new dimensional column needs an entry.
"""
function check_units(run)
    schema = IMC.describe_product(run, run.product).main.schema
    units = [v.name => v.attributes["units"] for v in vcat(schema.variables, schema.statics) if haskey(v.attributes, "units")]
    wrong = filter(units) do (name, unit)
        field = last(split(name, IMC.COLUMNAR_NAME_SEPARATOR))
        (haskey(PRODUCT_UNITS, field) || unit in values(PRODUCT_UNITS)) && get(PRODUCT_UNITS, field, nothing) != unit
    end
    @test isempty(wrong)
end

#### Values placed by the IDs the product stores

"""
A product read back whole, with the labels of the enumerations its run
declares (CF `flag_meanings`) and the values found to differ from the
delivered ones.
"""
struct StoredProduct
    p::IMC.ColumnarProduct
    meanings::Dict{String,Vector{String}}
    differing::Vector{String}
end
function StoredProduct(run, path)
    variables = IMC.describe_product(run, run.product).main.schema.variables
    meanings = Dict(v.name => split(v.attributes["flag_meanings"]) for v in variables
                    if haskey(v.attributes, "flag_meanings") && !haskey(v.attributes, "flag_masks"))
    return StoredProduct(IMC.ColumnarProduct(run.product.format, path), meanings, String[])
end
Base.in(name, s::StoredProduct) = name in s.p.names
Base.getindex(s::StoredProduct, name) = IMC.stored(s.p, name)
"""Position of `id` along the axis `<group>__<suffix>` (window IDs, column-product IDs, state names)."""
position(s::StoredProduct, group, suffix, id) = findfirst(==(id), s[IMC.group_column(group, suffix)])

# A delivered value as stored: labels decoded, flags as 0/1, numbers in the stored type.
same_stored(s, name, stored, value::Symbol) = s.meanings[name][Int(stored) + 1] == String(value)
same_stored(s, name, stored::Real, value::Bool) = stored == UInt8(value)
same_stored(s, name, stored, value::AbstractString) = stored == value
same_stored(s, name, stored::T, value::Real) where {T<:Real} = isequal(stored, T(value))

"""
Compare `value` with entry `index` of variable `name` where the product
declares it, and return 1 if compared. Values one entry cannot hold (vectors,
typed outcomes, `nothing`) are left to the tests of their own columns.
"""
function compare_entry(s::StoredProduct, name, index, value)
    name in s || return 0
    value isa Union{Symbol,Bool,AbstractString,Real} || return 0
    stored = s[name][index...]
    same_stored(s, name, stored, value) || push!(s.differing, "$name$index: stored $stored, delivered $value")
    return 1
end

"""Compare every field of `record` with variable `<prefix><field>` at `index`; returns the number compared."""
compare_record(s, prefix, index, record) =
    sum((compare_entry(s, prefix * String(key), index, getproperty(record, key)) for key in propertynames(record)); init=0)

"""
The per-window, per-column and per-state values of `fit` in `row` of fit
group `group`, each placed by the window ID, column-product ID or state name
the product stores along the variable's axis (window order where the fit
gives no ID). Returns the number of values compared.
"""
function check_placed_values(s::StoredProduct, group, row, fit)
    n(x) = IMC.group_column(group, x)
    window(id) = position(s, group, IMC.WINDOW_SUFFIX, id)
    state(name) = position(s, group, IMC.STATE_SUFFIX, name)
    compared = compare_entry(s, n("newton_decrement"), (row,), fit.newton_decrement) +
               compare_entry(s, n("previous_frame_prior"), (row,), fit.used_previous)
    for (k, count) in enumerate(fit.window_channel_count)
        compared += compare_entry(s, n("window_channel_count"), (k, row), count)
    end
    for p in fit.sif_products
        compared += compare_record(s, n("sif_"), (window(p.window), row), p)
    end
    for (id, p) in fit.potassium_products
        compared += compare_record(s, n("potassium_"), (window(id), row), p)
    end
    for (id, p) in (hasproperty(fit, :potassium_screen) ? fit.potassium_screen : ())
        compared += compare_record(s, n("potassium_screen_"), (window(id), row), p)
    end
    for (k, c) in enumerate(fit.continuum), (label, terms) in (("no_sif", c.no_sif), ("with_sif", c.with_sif))
        compared += compare_record(s, n("continuum_$(label)_"), (k, row), terms)
    end
    for (id, p) in fit.columns
        c = position(s, group, IMC.COLUMN_PRODUCT_SUFFIX, id)
        compared += compare_record(s, n("column_"), (c, row), p)
        for (j, name) in enumerate(fit.names)
            compared += compare_entry(s, n("column_averaging_kernel"), (state(name), c, row), p.averaging_kernel[j])
        end
    end
    nonlinear = fit.names[end-length(fit.nonlinear_initial)+1:end]
    for (name, bound) in zip(nonlinear, fit.nonlinear_at_bound)
        compared += compare_entry(s, n("nonlinear_at_bound"), (position(s, group, IMC.NONLINEAR_SUFFIX, name), row),
                                  Integer(bound))
    end
    return compared
end

"""The sounding fields of `row` and its derived products (column ratios, quick potassium screen)."""
function check_sounding_values(s::StoredProduct, recipe, row, scene, results, products)
    for key in (:frame, :footprint, :quality_flag, :is_fire, :status)
        compare_entry(s, String(key), (row,), getproperty(scene, key))
    end
    screened = [f.potassium_candidate for r in results for f in r.fits if hasproperty(f, :potassium_candidate)]
    isempty(screened) || compare_entry(s, "potassium_candidate", (row,), any(screened))
    for (i, ratio) in enumerate(recipe.column_ratios), result in products.ratios[i][1:min(1, end)]
        compare_record(s, join((IMC.COLUMN_RATIO_PREFIX, ratio.id, ""), IMC.COLUMNAR_NAME_SEPARATOR), (row,), result)
    end
    isnothing(products.potassium) || compare_record(s, "potassium_quick_", (row,), products.potassium)
    return nothing
end

"""
Fill where a row lacks content: a fit group a row did not fit holds fill
states; states a fit did not retrieve keep fill; detector samples past a
window's channel count keep fill.
"""
function check_fill(s::StoredProduct, rows)
    for group in IMC.text_list(s.p.attributes[IMC.FIT_GROUPS_ATTRIBUTE])
        n(x) = IMC.group_column(group, x)
        present, fitted, state = s[n("fit_present")], s[n("state_fitted")], s[n("state")]
        for row in 1:rows
            unfitted = present[row] == 1 ? state[fitted[:, row] .!= 1, row] : state[:, row]
            all(isnan, unfitted) || push!(s.differing, "$(n("state"))[$row]: values without a fit")
            present[row] == 1 && n("modeled") in s || continue
            starts, counts, modeled = s[n("window_pixel_start")], s[n("window_channel_count")], s[n("modeled")]
            stops = [starts[2:end]; size(modeled, 1)]
            all(k -> all(isnan, modeled[starts[k]+counts[k, row]+1:stops[k], row]), eachindex(starts)) ||
                push!(s.differing, "$(n("modeled"))[$row]: values past the channel count")
        end
    end
    return nothing
end

# Values stored in `T`: the delivered values converted as the writer converts them.
stored_as(::Type{T}, x) where {T} = T.(x)
function same_fit(stored, fit, windows)
    p = [findfirst(==(n), fit.names) for n in stored.names]
    nonlinear = fit.names[end-length(fit.nonlinear_initial)+1:end]
    q = [findfirst(==(n), nonlinear) for n in stored.nonlinear]
    checks = (;
        names=sort(stored.names) == sort(fit.names), units=stored.units == fit.units[p], kinds=stored.kinds == fit.kinds[p],
        state_window=stored.state_window == fit.state_window[p],
        state=isequal(stored.state, stored_as(Float64, fit.product_state[p])),
        prior_mean=isequal(stored.prior_mean, stored_as(Float64, fit.prior_mean[p])),
        prior_sigma=isequal(stored.prior_sigma, stored_as(Float64, fit.prior_sigma[p])),
        posterior_sigma=isequal(stored.posterior_sigma, stored_as(Float32, fit.posterior_sigma[p])),
        covariance=isequal(stored.covariance, stored_as(Float32, fit.covariance[p, p])),
        averaging_kernel=isnothing(stored.averaging_kernel) || isequal(stored.averaging_kernel, stored_as(Float32, fit.averaging_kernel[p, p])),
        nonlinear=sort(stored.nonlinear) == sort(nonlinear),
        nonlinear_prior_mean=isequal(stored.nonlinear_prior_mean, stored_as(Float64, fit.nonlinear_prior_mean[q])),
        nonlinear_prior_sigma=isequal(stored.nonlinear_prior_sigma, stored_as(Float64, fit.nonlinear_prior_sigma[q])),
        nonlinear_initial=isequal(stored.nonlinear_initial, stored_as(Float64, fit.nonlinear_initial[q])),
        status=stored.status == String(fit.status), stop_criterion=stored.stop_criterion == String(fit.stop_criterion),
        accepted=stored.accepted == fit.accepted, chi2=isequal(stored.chi2, Float32(fit.chi2)), dof=isequal(stored.dof, Float32(fit.dof)),
        iterations=stored.iterations == fit.iterations)
    differing = [k for (k, same) in pairs(checks) if !same]
    isnothing(stored.spectra) || append!(differing, differing_spectra(stored.spectra, fit, windows))
    @test isempty(differing)
    return isempty(differing)
end
"""
The spectra fields of a stored fit that differ from the delivered fit and its
scene windows. The measured radiance and noise are stored for native detector
windows only (fill otherwise).
"""
function differing_spectra(s, fit, windows)
    native = all(w -> !isempty(w.pixel), windows)
    observed(field) = native ? reduce(vcat, [getproperty(w, field)[:, IMC.COLUMNAR_FIT_INDEX] for w in windows]) :
                               fill(NaN, length(fit.modeled))
    checks = (; detector_nm=isequal(s.detector_nm, stored_as(Float64, fit.detector_nm)),
              modeled=isequal(s.modeled, stored_as(Float32, fit.modeled)),
              residual=isequal(s.residual, stored_as(Float32, fit.residual)), mask=s.mask == stored_as(UInt8, fit.mask),
              radiance=isequal(s.radiance, stored_as(Float32, observed(:y))),
              noise_sigma=isequal(s.noise_sigma, stored_as(Float32, observed(:noise))))
    return [k for (k, same) in pairs(checks) if !same]
end

#### Row assembly: no dynamic dispatch below the per-group barrier, no per-row allocation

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

end # module ProductChecks
