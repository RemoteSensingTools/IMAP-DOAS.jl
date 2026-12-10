# Products derived from the fits of one sounding (column ratios and the IDP
# cloud screen), evaluated once per sounding and read by every product
# writer: the HDF5 sounding groups and the columnar product.

"""IDP cloud-screen outcome of one measurement (`idp_cloud`)."""
const CloudScreenResult = @NamedTuple{category::Int8,status::Symbol}

"""
    SoundingProducts

Column ratios of a sounding, one vector per `recipe.column_ratios` entry (in
recipe order) over the sounding's measurement columns, and the cloud screen
over the same columns (`nothing` without a cloud screen). `potassium` is the
optional residual-based diagnostic for a single sounding.
"""
struct SoundingProducts{C<:Union{Nothing,Vector{CloudScreenResult}},K<:Union{Nothing,QuickPotassiumResult}}
    ratios::Vector{Vector{ColumnRatioResult}}
    cloud::C
    potassium::K
end

SoundingProducts(ratios, cloud) = SoundingProducts(ratios, cloud, nothing)

"""
    sounding_products(recipe, scene, results) -> SoundingProducts

Evaluate the derived products of one fitted sounding. Every operand of a
ratio needs the same number of measurement columns.
"""
function sounding_products(recipe, scene, results, potassium=nothing)
    ratios = Vector{ColumnRatioResult}[ratio_columns(r, results) for r in recipe.column_ratios]
    return SoundingProducts(ratios, sounding_cloud_screen(recipe.cloud_screen, recipe, ratios, scene), potassium)
end

function ratio_columns(r, results)
    counts = [length(g.fits) for g in results if r.numerator in g.windows || r.denominator in g.windows]
    allequal(counts) || throw(DimensionMismatch("ratio $(r.id) requires equal measurement counts in both windows"))
    n = isempty(counts) ? 1 : first(counts)
    return ColumnRatioResult[column_ratio(r, results; column=i) for i in 1:n]
end

sounding_cloud_screen(::Nothing, recipe, ratios, scene) = nothing
function sounding_cloud_screen(c, recipe, ratios, scene)
    ratio(id) = ratios[findfirst(r -> r.id == id, recipe.column_ratios)]
    operands = (ratio(c.oxygen_ratio), ratio(c.co2_ratio), ratio(c.water_ratio))
    allequal(length, operands) || throw(DimensionMismatch("cloud screen requires paired measurement columns"))
    return CloudScreenResult[idp_cloud(o2, co2, h2o; scene_status=scene.status) for (o2, co2, h2o) in zip(operands...)]
end

# Group residuals concatenate windows in the same order as the prepared scene.
# One spectrum and one covering window give one diagnostic per sounding.
quick_potassium_product(scene, results, acceptance, ::Nothing) = nothing
function quick_potassium_product(scene, results, acceptance, cache)
    outcome = quick_potassium_insufficient()
    for (windows, group) in zip(scene.groups, results)
        length(group.fits) == 1 || continue
        offset = 0
        for window in windows
            n = length(window.d)
            if size(window.y,2) == 1 && quick_potassium_covers(window)
                outcome = detect_potassium_emission(window, only(group.fits), offset+1:offset+n, 1;cache,acceptance)
                outcome.status === :insufficient_data || return outcome
            end
            offset += n
        end
    end
    return outcome
end

quick_potassium_flag(::Nothing) = nothing
quick_potassium_flag(p::QuickPotassiumResult) = p.status === :insufficient_data ? nothing : (p.detected || p.status === :weak_candidate)
