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

export product_extension, delivered_soundings, check_product_fits, check_row_assembly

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
names), equals the delivered fit at the stored precision. Returns the number
of fits compared.
"""
function check_product_fits(run, path; soundings=delivered_soundings(run))
    format = run.product.format
    @test RIO.read_variable(format, path, "sounding_id") == [first(s).sounding_id for s in soundings]
    compared = 0
    for (row, (scene, results)) in enumerate(soundings), (k, result) in enumerate(results)
        isempty(result.fits) && continue
        fit, stored = first(result.fits), read_fit(format, path, row, join(result.windows, IMC.FIT_GROUP_SEPARATOR))
        same_fit(stored, fit, IMC.window_groups(scene.groups)[k])
        compared += 1
    end
    @test compared > 0
    return compared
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
