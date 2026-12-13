# Layer optical depth of one gas: cross section times layer column, in the native
# precision, including the archived OCO signed-column arithmetic, and the virtual
# dry O₂ layer below the Met surface of an effective O₂ path (`effective_oxygen_slab`).

# `absco_interpolation` is the wavenumber interpolation of ABSCO tables onto
# the absorption grid, the recipe's `Recipe.absco_interpolation`. Every
# provider-level function requires it, so no lookup falls back silently to a
# scheme the recipe did not select. `nodes` are the table's validated
# `AA.SpectralNodes` from the run cache (`spectral_nodes`), or `nothing` to
# derive them from the table.
depth_from(model::AA.AbstractCrossSectionModel,g,id,λ,p; broadener=scene_broadener(g,id),
           absco_interpolation,nodes=nothing) =
    depth_from(layer_depth,model,g,id,λ,p;broadener,absco_interpolation,nodes)

depth_from(evaluate,model::AA.AbstractCrossSectionModel,g,id,λ,p; broadener,
           absco_interpolation,nodes=nothing) =
    evaluate(model,λ,p,depth_inputs(model,g,id,λ;broadener)...;absco_interpolation,nodes)

# Layer temperature, column, broadener and archive sign convention of one gas.
# Table coverage is checked once per window by `check_table_coverage`.
function depth_inputs(model,g,id,λ; broadener)
    temperature = layer_profile(model,sample(g,:temperature_k))
    broadener_profile = isnothing(broadener) ? nothing : layer_profile(model,broadener)
    return temperature,gas_column(g,id),broadener_profile,is_archived_oco_atmosphere(g)
end

# Keep the column's native arithmetic precision when multiplying by sigma.
function layer_depth(model,λ,p,temperature,column,broadener_profile,archived;
                     absco_interpolation,nodes=nothing)
    if archived
        # The archive's recursive pressure interfaces give signed path weights.
        depth = optical_depth(model,λ,p,temperature,abs.(column); broadener_vmr=broadener_profile,absco_interpolation,nodes)
        for k in eachindex(column)
            if column[k] < 0
                @views depth[:,k] .*= -1
            end
        end
        return depth
    end
    return optical_depth(model,λ,p,temperature,column; broadener_vmr=broadener_profile,absco_interpolation,nodes)
end

archived_water_broadener(model,p) = nothing
# Use the dry lookup for ABSCO because water self broadening is already in p.
archived_water_broadener(::AA.AbscoLUT,p) = zeros(length(p))
archived_water_broadener(model::AA.LineByLineModel,p) = iszero(model.vmr) ? nothing : zeros(length(p))
function archived_water_broadener(model::AA.InterpolationModel,p)
    iszero(model.vmr) || throw(ArgumentError("archived OCO water needs a dry interpolation table"))
    return nothing
end

function archived_depth_from(model::AA.AbstractCrossSectionModel,g,id,λ,p; absco_interpolation,nodes=nothing)
    id == "H2O" || return depth_from(model,g,id,λ,p;absco_interpolation,nodes)
    return depth_from(model,g,id,λ,p; broadener=archived_water_broadener(model,p),absco_interpolation,nodes)
end

supports_absco_subcolumns(::AbstractLayerOptics,backend,precision,transport,w,g,states) = false

function supports_absco_subcolumns(::ArchivedAbscoSubcolumnOptics,::NVIDIA,::Type{Float32},
                                   ::NonScattering,w,g,states)
    return quantity(g,:native_band,0) != 0 && is_archived_oco_atmosphere(g) && isempty(w.fixed_gases) &&
        all(s -> s.kind isa ArchivedOCOSubcolumn || (s.kind isa Shift && isempty(s.species)),states)
end

function archived_absco_subcolumns(lut,g,gas,λ,pressure,masks,nodes,scheme)
    column = gas_column(g,gas)
    weights = hcat((column .* mask for mask in masks)...)
    broadener = gas == "H2O" ? archived_water_broadener(lut,pressure) : scene_broadener(g,gas)
    isnothing(broadener) && length(lut.vmr)>1 &&
        throw(ArgumentError("ABSCO with multiple broadener nodes requires a broadener_vmr profile"))
    wet = isnothing(broadener) ? zeros(length(pressure)) : layer_profile(lut,broadener)
    temperature = layer_profile(lut,sample(g,:temperature_k))
    # The stencil is built against the full table, and its own node range is the band.
    result = Array(AA.Crosssections.compute_absco_subcolumns(lut,reverse(nm_to_cm1.(λ)),
        pressure,temperature,wet,weights;spectral_nodes=nodes,spectral_interpolation=scheme))
    return reverse!(result;dims=1)
end
archived_depth_from(model,g,id,λ,p; absco_interpolation,nodes=nothing) =
    depth_from(model,g,id,λ,p;absco_interpolation,nodes)

use_float32_layer_depth(backend,precision,provider,g) = false

function window_layer_depth(::Type{T},backend,provider,g,gas,λ,p,archived_gas,absco_interpolation,nodes) where T
    if use_float32_layer_depth(backend,T,provider,g)
        broadener = archived_gas && gas == "H2O" ? archived_water_broadener(provider,p) : scene_broadener(g,gas)
        return depth_from(float32_layer_depth,provider,g,gas,λ,p;broadener,absco_interpolation,nodes)
    end
    depth = archived_gas ? archived_depth_from(provider,g,gas,λ,p;absco_interpolation,nodes) :
                           depth_from(provider,g,gas,λ,p;absco_interpolation,nodes)
    return depth_matrix(T,provider,depth)
end

"""
    float32_depth_storage(ownership, sections) -> (depth, σ)

The Float32 output matrix and the cross sections `σ` in increasing-wavelength
order for `float32_layer_depth`. `sections` is wavenumber-ordered (rows
reversed relative to wavelength). When the caller owns a Float32 matrix, it is
reversed in place and serves as both: no conversion can round the cross
sections before the multiplication. Otherwise the provider's matrix is only
read through a reversed view and the depth is written to a new matrix.
"""
function float32_depth_storage(::CallerOwnsSections,sections::Matrix{Float32})
    reverse!(sections;dims=1)
    return sections, sections
end
float32_depth_storage(::SectionOwnership,sections) = Matrix{Float32}(undef,size(sections)), wavelength_order(sections)

"""
    float32_layer_depth(model, λ, p, t, column, broadener, archived; absco_interpolation, nodes)

Vertical optical depth per wavelength and layer in Float32:

    depth[i,k] = Float32(σ[i,k] · column[k])

with `σ` the cross section (cm² per molecule) at wavelength `λ[i]` (nm) and
layer `k`, and `column` the gas column of the layer (molecules cm⁻²). The
product is formed in the promoted type of `σ` and `column` and rounded once.
With `archived = true` the column carries the sign of the archived OCO path
weight: the lookup uses its magnitude and the sign is applied before rounding.
The result is always a matrix the caller owns (see `SectionOwnership`).
"""
function float32_layer_depth(model,λ,p,t,column,broadener,archived; absco_interpolation,nodes=nothing)
    magnitude = archived ? abs.(column) : column
    sections = layer_sections_in_wavenumber_order(model,λ,p,t,magnitude,broadener,absco_interpolation,nodes)
    depth, σ = float32_depth_storage(section_ownership(model),sections)
    if archived
        # Preserve multiplication in the promoted type and apply the archived sign before casting.
        for k in eachindex(column)
            if column[k] < 0
                @views depth[:,k] .= (σ[:,k] .* magnitude[k]) .* -1
            else
                @views depth[:,k] .= σ[:,k] .* magnitude[k]
            end
        end
    else
        depth .= σ .* reshape(magnitude,1,:)
    end
    return depth
end

# Moist air mass per area (kg m⁻²) of a hydrostatic slab `width_hpa` thick,
# and its dry molecular column (molecules cm⁻²) at specific humidity `q`.
hydrostatic_moist_mass(width_hpa) = (PASCAL_PER_HECTOPASCAL / STANDARD_GRAVITY_M_S2) * width_hpa
dry_molecular_column(moist_mass,q) =
    (AVOGADRO_PER_MOL / (SQUARE_CM_PER_SQUARE_M * DRY_AIR_MOLAR_MASS_KG_MOL)) * (1-q) * moist_mass

"""
The virtual layer of an effective O₂ path (`EffectiveOxygenPath`) below the
Met surface, as one more layer of the gas `gas` (O₂): its dry column
`column_molec_cm2` (molecules cm⁻²) is looked up at the spectroscopic
pressure `pressure_hpa` (the Met surface pressure), the temperature
`temperature_k` of the lowest Met layer and zero foreign broadener; its lower
edge `bottom_hpa` is the fitted reflector's upper bound. Built and
validated by `effective_oxygen_layer`; the host evaluates it with
`effective_oxygen_slab`, deferred device layer sums as an extra layer row of
the gas (`deferred_layer_sums`).
"""
struct EffectiveOxygenLayer
    gas::String
    pressure_hpa::Float64
    bottom_hpa::Float64
    temperature_k::Float64
    column_molec_cm2::Float64
end

"""
    virtual_layer_count(layer) -> Int

Layers a reflecting boundary adds below the Met layers: none for a physical
boundary (`nothing`), one for the virtual layer of an effective O₂ path.
"""
virtual_layer_count(::Nothing) = 0
virtual_layer_count(::EffectiveOxygenLayer) = 1

"""
    effective_oxygen_layer(model, surface_hpa, bottom_hpa, temperature, humidity, oxygen_vmr) -> EffectiveOxygenLayer

The virtual O₂ layer of an effective O₂ path: a hydrostatic slab from the Met
surface pressure `surface_hpa` down to `bottom_hpa`, the largest pressure the
fitted reflector may reach (its upper bound, at most `maximum_pressure_factor`
times the surface pressure). Its dry O₂ column is

    N = N_A / (A · M_d) · (1 − q) · (Δp / g) · x_O₂

(molecules cm⁻²) with `Δp = bottom_hpa − surface_hpa` in Pa, the
near-surface specific humidity `q = humidity` and the dry mole fraction
`x_O₂ = oxygen_vmr`; `A` converts m² to cm². The ABSCO table `model` must
hold a zero-broadener node, and the surface pressure and the lowest Met
temperature `temperature` (K) must lie inside its axes: otherwise the
sounding is rejected (`InvalidSounding`).
"""
function effective_oxygen_layer(model::AA.AbscoLUT,surface_hpa,bottom_hpa,temperature,humidity,oxygen_vmr)
    any(iszero,model.vmr) ||
        throw(ArgumentError("effective O₂ path pressure requires an ABSCO node at zero foreign broadener"))
    0 < surface_hpa < bottom_hpa < Inf && 0 <= humidity < 1 && first(MET_TEMPERATURE_LIMITS_K) < temperature < last(MET_TEMPERATURE_LIMITS_K) ||
        throw(ArgumentError("effective O₂ path pressure needs finite surface pressure, temperature and humidity"))
    p = eltype(model.p)(surface_hpa)
    first(model.p) <= p <= last(model.p) ||
        throw(InvalidSounding(:effective_oxygen_spectroscopy_outside_table))
    right = searchsortedfirst(model.p,p)
    left = model.p[right] == p ? right : right-1
    t = eltype(model.T)(temperature)
    all(i -> model.T[1,i] <= t <= model.T[end,i], (left,right)) ||
        throw(InvalidSounding(:effective_oxygen_spectroscopy_outside_table))
    column = dry_molecular_column(hydrostatic_moist_mass(bottom_hpa-surface_hpa),humidity) * oxygen_vmr
    return EffectiveOxygenLayer("O2",surface_hpa,bottom_hpa,temperature,column)
end

"""
    effective_oxygen_slab(model, λ, layer::EffectiveOxygenLayer; absco_interpolation, nodes)
    effective_oxygen_slab(model, λ, surface_hpa, bottom_hpa, temperature, humidity, oxygen_vmr; absco_interpolation, nodes)

Vertical O₂ optical depth `τ(λ) = σ(λ; p_s, T, 0) · N` of the virtual layer
of an effective O₂ path on the absorption grid `λ` (nm), evaluated on the
host from the dry ABSCO cross section `σ` (cm² per molecule) and the column
`N` of `effective_oxygen_layer`. A negative or nonfinite slab is rejected by
`checked_oxygen_slab`.
"""
function effective_oxygen_slab(model::AA.AbscoLUT,λ,layer::EffectiveOxygenLayer;absco_interpolation,nodes=nothing)
    # The virtual layer uses dry O₂ spectroscopy even when the physical
    # layers interpolate O₂ at their measured wet broadener fractions.
    broadener_vmr = length(model.vmr)==1 ? nothing : [0.0]
    slab = vec(optical_depth(model,λ,[layer.pressure_hpa],[layer.temperature_k],[layer.column_molec_cm2];
                             broadener_vmr,absco_interpolation,nodes))
    return checked_oxygen_slab(slab)
end
effective_oxygen_slab(model::AA.AbscoLUT,λ,surface_hpa,bottom_hpa,temperature,humidity,oxygen_vmr;
                      absco_interpolation,nodes=nothing) =
    effective_oxygen_slab(model,λ,effective_oxygen_layer(model,surface_hpa,bottom_hpa,temperature,humidity,oxygen_vmr);
                          absco_interpolation,nodes)

"""The rejection of a sounding whose effective O₂ slab is negative somewhere (`checked_oxygen_slab`)."""
const NEGATIVE_EFFECTIVE_OXYGEN = InvalidSounding(:negative_effective_oxygen_optical_depth)

# A higher-order ABSCO lookup can overshoot below zero next to a strong line
# (see the recipe guide). The single effective slab has no other layers to
# absorb that, so its sounding is rejected rather than fitted or aborted.
# Deferred device sums apply the same rule when their batch is formed
# (`screen_deferred_scenes`), to the Float32 slab that the fit then uses. A
# slab within Float32 rounding of zero (about 1e-7 of the local four-node sum)
# can be decided differently there than by the Float64 host lookup; either
# decision changes the transmittance by about as little.
function checked_oxygen_slab(slab)
    all(isfinite,slab) || throw(ArgumentError("invalid effective O₂ path optical depth"))
    all(>=(0),slab) || throw(NEGATIVE_EFFECTIVE_OXYGEN)
    return slab
end
