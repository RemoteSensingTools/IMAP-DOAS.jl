# Gas column ratios between windows (with propagated covariance) and the archived OCO
# IDP cloud screen built on them, parsed from the recipe's `column_ratios` and `cloud_screen`.

"""
    ColumnRatio(id, species, numerator, denominator=nothing)

Ratio of retrieved gas columns in two windows. Omit the denominator window
to divide by the numerator window's prescribed reference column.
"""
struct ColumnRatio
    id::String
    species::String
    numerator::String
    denominator::Union{Nothing,String}
    function ColumnRatio(id,species,numerator,denominator=nothing)
        new(String(id),gas_id(species),String(numerator),isnothing(denominator) ? nothing : String(denominator))
    end
end

"""
    IDPCloudScreen(oxygen_ratio, co2_ratio, water_ratio)

Use named O₂/reference (771 nm), weak/strong CO₂ and weak/strong H₂O
`ColumnRatio` components for the archived OCO IDP cloud categories.
"""
struct IDPCloudScreen
    oxygen_ratio::String
    co2_ratio::String
    water_ratio::String
    IDPCloudScreen(o,c,h) = new(String(o),String(c),String(h))
end

component_states(::Union{ColumnRatio,IDPCloudScreen}) = ()

function parse_column_ratio(id, table)
    path = "column_ratios.$id"
    fields(table,("species","numerator","denominator","reference"),path)
    !haskey(table,"reference") || table["reference"] === true || throw(ArgumentError("$path.reference must be true when specified"))
    haskey(table,"denominator") ⊻ haskey(table,"reference") ||
        throw(ArgumentError("$path requires a denominator window or reference = true"))
    return ColumnRatio(id,required(table,"species",path),required_text(table,"numerator",path),optional_text(table,"denominator",path))
end

function parse_cloud_screen(table)
    fields(table,("method","oxygen_ratio","co2_ratio","water_ratio"),"cloud_screen")
    required(table,"method","cloud_screen") == "oco_v42_4" || throw(ArgumentError("unknown cloud_screen.method"))
    return IDPCloudScreen((required_text(table,k,"cloud_screen") for k in ("oxygen_ratio","co2_ratio","water_ratio"))...)
end

function validate_column_products(r)
    ratios = Dict(c.id=>c for c in r.column_ratios)
    length(ratios)==length(r.column_ratios) || throw(ArgumentError("duplicate column ratio ID"))
    for (id,c) in ratios
        !(id in ("",".","..")) && !occursin('/',id) || throw(ArgumentError("invalid column ratio ID $id"))
        c.numerator != c.denominator || throw(ArgumentError("$id has identical numerator and denominator"))
        for window in (c.numerator,c.denominator)
            isnothing(window) && continue
            i = findfirst(w->w.id==window,r.windows)
            !isnothing(i) && any(s -> s.kind isa GasProfileState && s.species==c.species,window_states(r,r.windows[i])) ||
                throw(ArgumentError("$id needs a retrieved $(c.species) column in $window"))
        end
    end
    if !isempty(ratios)
        any(w->w.id=="column_ratios",r.windows) && throw(ArgumentError("column_ratios collides with a window ID"))
    end
    screen = r.cloud_screen
    isnothing(screen) && return
    any(w->w.id=="cloud_screen",r.windows) && throw(ArgumentError("cloud_screen collides with a window ID"))
    ids = (screen.oxygen_ratio,screen.co2_ratio,screen.water_ratio)
    all(id->haskey(ratios,id),ids) || throw(ArgumentError("cloud_screen references an undeclared ratio"))
    o,c,h = (ratios[id] for id in ids)
    (o.species,c.species,h.species)==("O2","CO2","H2O") && isnothing(o.denominator) &&
        !isnothing(c.denominator) && (c.numerator,c.denominator)==(h.numerator,h.denominator) ||
        throw(ArgumentError("cloud_screen needs O2/reference and CO2 and H2O ratios from the same two windows"))
    return nothing
end

function ratio_operand(groups,window,species,k)
    i = findfirst(g -> window in g.windows,groups)
    isnothing(i) && return nothing
    fit = groups[i].fits[k]
    product = get(fit.columns,window*"."*species,nothing)
    status = isnothing(product) && fit.accepted ? :missing_column : fit.status
    return (;group=i,fit,product,status,accepted=fit.accepted)
end

# Operand acceptance is stored as UInt8, like the other product flags.
const ColumnRatioResult = @NamedTuple{value::Float64,sigma::Float64,status::Symbol,
    numerator_column::Float64,denominator_column::Float64,numerator_status::Symbol,denominator_status::Symbol,
    numerator_accepted::UInt8,denominator_accepted::UInt8}

"""
    column_ratio(component, groups; column=1)

Evaluate a column ratio from the groups returned by `retrieve`. The formal
one-sigma uncertainty uses the joint posterior for shared states and independent
posterior blocks for separate fits. A prescribed reference has zero variance.
The operand columns are in molecules cm⁻². Scalar ratio diagnostics use
Float64 on the host, including missing values.
"""
function column_ratio(c::ColumnRatio, groups; column=1)
    a = ratio_operand(groups,c.numerator,c.species,column)
    reference = isnothing(c.denominator)
    b = reference ? a : ratio_operand(groups,c.denominator,c.species,column)
    ap = isnothing(a) ? nothing : a.product
    bp = isnothing(b) ? nothing : b.product
    a_status = isnothing(a) ? :skipped : a.status
    b_status = isnothing(b) ? :skipped : b.status
    a_accepted = !isnothing(a) && a.accepted
    b_accepted = !isnothing(b) && b.accepted
    numerator = isnothing(ap) ? NaN : ap.vertical_column
    denominator = isnothing(bp) ? NaN :
        (reference ? bp.reference_vertical_column : bp.vertical_column)
    value,sigma,status = if isnothing(a) || isnothing(b) || isnothing(ap) || isnothing(bp) || !a_accepted || !b_accepted
        (NaN,NaN,:fit_unavailable)
    elseif !(isfinite(numerator) && numerator >= 0 && isfinite(denominator) && denominator > 0)
        (NaN,NaN,:invalid_column)
    else
        r,σ = ratio_estimate(ap,bp,a.fit,reference,a.group == b.group)
        (r,σ,:ok)
    end
    return ColumnRatioResult((Float64(value),Float64(sigma),status,Float64(numerator),Float64(denominator),a_status,b_status,
                              UInt8(a_accepted),UInt8(b_accepted)))
end

# Propagate the fitted columns in their working precision before packing the host diagnostic.
function ratio_estimate(a,b,fit,reference,joint)
    denominator = reference ? b.reference_vertical_column : b.vertical_column
    value = a.vertical_column / denominator
    sigma = if reference
        a.vertical_column_sigma / denominator
    elseif joint
        gradient = (a.vertical_column_gradient .- value .* b.vertical_column_gradient) ./ denominator
        sqrt(max(0,dot(gradient,fit.covariance,gradient)))
    else
        hypot(a.vertical_column_sigma,value*b.vertical_column_sigma) / denominator
    end
    return value,sigma
end

# An operand fit failed when it ran and the recipe's acceptance policy rejected it.
operand_failed(status,accepted) = status !== :skipped && iszero(accepted)

# v42_4 postProcessing_OCO2.py. The strict inner thresholds leave the exact
# boundaries unclassified. Missing Julia columns have an explicit fill category.
function idp_cloud(o,c,h; scene_status=:ready)
    ratios = (o,c,h)
    if any(r -> operand_failed(r.numerator_status,r.numerator_accepted) || operand_failed(r.denominator_status,r.denominator_accepted),ratios)
        return (;category=Int8(-1),status=:fit_failed)
    elseif o.numerator_status===:skipped && scene_status===:solar_zenith_limit
        return (;category=Int8(-2),status=:solar_zenith_limit)
    elseif o.status===:ok && o.value < ARCHIVE_IDP_MIN_O2_RATIO
        return (;category=Int8(0),status=:classified)
    elseif any(r -> r.status!==:ok,ratios)
        return (;category=Int8(-127),status=:unavailable)
    end
    carbon,water = c.value,h.value
    (loose_co2_lo, loose_co2_hi), (loose_h2o_lo, loose_h2o_hi) = ARCHIVE_IDP_LOOSE_CO2_RATIO, ARCHIVE_IDP_LOOSE_H2O_RATIO
    (strict_co2_lo, strict_co2_hi), (strict_h2o_lo, strict_h2o_hi) = ARCHIVE_IDP_STRICT_CO2_RATIO, ARCHIVE_IDP_STRICT_H2O_RATIO
    category = if !(loose_co2_lo <= carbon <= loose_co2_hi && loose_h2o_lo <= water <= loose_h2o_hi)
        1
    elseif !(strict_co2_lo <= carbon <= strict_co2_hi && strict_h2o_lo <= water <= strict_h2o_hi)
        2
    elseif strict_co2_lo < carbon < strict_co2_hi && strict_h2o_lo < water < strict_h2o_hi
        3
    else
        -2
    end
    return (;category=Int8(category),status=:classified)
end
