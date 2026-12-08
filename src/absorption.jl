absorption_architecture(::CPU) = AA.CPU()
absorption_architecture(::NVIDIA) = AA.GPU()

# Data-backed sources are shared across all soundings in one prepare call.
# A user-supplied AA model already carries its grid, line profile and architecture.
load_spectroscopy(s::Union{PreparedDepth,PreparedCrossSection,AA.AbstractCrossSectionModel}, species, arch) = s

function concrete_values(values_by_name::Dict{String})
    value_type = Union{typeof.(collect(values(values_by_name)))...}
    return Dict{String,value_type}(values_by_name)
end

function prepare_spectroscopy(sources, backend; native=false)
    arch = absorption_architecture(backend)
    providers = Dict{String,Any}()
    for (name,source) in pairs(sources)
        id = gas_id(name)
        haskey(providers,id) && throw(ArgumentError("duplicate spectroscopy binding for $id"))
        check_spectroscopy_provider(id,source)
        providers[id] = load_spectroscopy(source,id,arch)
    end
    # Discovery is complete. Preserve the loaded model types through every sounding.
    return concrete_values(providers)
end

"""Whether a provider stores its ABSCO node wavenumbers as Float32."""
float32_table_nodes(provider) = false
float32_table_nodes(lut::AA.AbscoLUT) = eltype(lut.ν) === Float32

"""
    check_table_nodes(policy, providers, precision, layer_optics)

Apply the run's `float32_table_nodes` policy when a Float64 run or the batched
device sums would read ABSCO tables with Float32 node wavenumbers.
"""
check_table_nodes(::AllowTableNodes,providers,precision,layer_optics) = nothing
function check_table_nodes(policy::TableNodePolicy,providers,precision,layer_optics)
    exact_table_nodes(precision,layer_optics) || return nothing
    gases = sort!([gas for (gas,provider) in providers if float32_table_nodes(provider)])
    isempty(gases) && return nothing
    message = "ABSCO tables of $(join(gases,", ")) store Float32 node wavenumbers, which shift their lines in " *
              "$(precision === Float64 ? "a Float64 run" : "batched device layer sums"); stage Float64 nodes " *
              "(load_absco_lut(...; exact_wavenumbers=true)) or set run.float32_table_nodes = \"allow\""
    report_table_nodes(policy,message)
    return nothing
end
# Float64 runs and the batched device sums bracket Float64 query wavenumbers.
exact_table_nodes(precision,layer_optics) = precision === Float64
exact_table_nodes(precision,::BatchedLayerOptics) = true
report_table_nodes(::WarnTableNodes,message) = @warn message
report_table_nodes(::ErrorTableNodes,message) = throw(ArgumentError(message))

scene_broadener(g,id) = optional(g,"broadener_vmr/$id",nothing)
window_spectroscopy(g,sources,id) = get(sources.spectroscopy,id,PreparedDepth())

layer_profile(model,values) = values
layer_profile(::Union{AA.AbscoLUT,AA.InterpolationModel,AA.LineByLineModel},values) =
    scene_vector(Float64,values)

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

function float32_layer_depth(model,λ,p,t,column,broadener,archived; absco_interpolation,nodes=nothing)
    magnitude = archived ? abs.(column) : column
    σ = optical_depth_sections(model,λ,p,t,magnitude,broadener,absco_interpolation,nodes)
    depth = Matrix{Float32}(undef,size(σ))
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

"""Pascal per hPa."""
const PASCAL_PER_HECTOPASCAL = 100
"""Standard gravity in m s⁻²."""
const STANDARD_GRAVITY_M_S2 = 9.80665
"""Avogadro constant in molecules mol⁻¹."""
const AVOGADRO_PER_MOL = 6.02214076e23
"""Molar mass of dry air in kg mol⁻¹."""
const DRY_AIR_MOLAR_MASS_KG_MOL = 0.0289647
"""cm² per m²."""
const SQUARE_CM_PER_SQUARE_M = 1e4

# Moist air mass per area (kg m⁻²) of a hydrostatic slab `width_hpa` thick,
# and its dry molecular column (molecules cm⁻²) at specific humidity `q`.
hydrostatic_moist_mass(width_hpa) = (PASCAL_PER_HECTOPASCAL / STANDARD_GRAVITY_M_S2) * width_hpa
dry_molecular_column(moist_mass,q) =
    (AVOGADRO_PER_MOL / (SQUARE_CM_PER_SQUARE_M * DRY_AIR_MOLAR_MASS_KG_MOL)) * (1-q) * moist_mass

function effective_oxygen_slab(model::AA.AbscoLUT,λ,surface,upper,temperature,humidity,oxygen_vmr;
                               absco_interpolation,nodes=nothing)
    length(model.vmr)==1 && iszero(only(model.vmr)) ||
        throw(ArgumentError("effective O₂ path pressure requires the zero-broadener ABSCO slice"))
    0 < surface < upper < Inf && 0 <= humidity < 1 && 100 < temperature < 400 ||
        throw(ArgumentError("effective O₂ path pressure needs finite surface pressure, temperature and humidity"))
    p = eltype(model.p)(surface)
    first(model.p) <= p <= last(model.p) ||
        throw(InvalidSounding(:effective_oxygen_spectroscopy_outside_table))
    right = searchsortedfirst(model.p,p)
    left = model.p[right] == p ? right : right-1
    t = eltype(model.T)(temperature)
    all(i -> model.T[1,i] <= t <= model.T[end,i], (left,right)) ||
        throw(InvalidSounding(:effective_oxygen_spectroscopy_outside_table))
    column = dry_molecular_column(hydrostatic_moist_mass(upper-surface),humidity) * oxygen_vmr
    slab = vec(optical_depth(model,λ,[surface],[temperature],[column];absco_interpolation,nodes))
    return checked_oxygen_slab(slab)
end

# A higher-order ABSCO lookup can overshoot below zero next to a strong line
# (see the recipe guide). The single effective slab has no other layers to
# absorb that, so its sounding is rejected rather than fitted or aborted.
function checked_oxygen_slab(slab)
    all(isfinite,slab) || throw(ArgumentError("invalid effective O₂ path optical depth"))
    all(>=(0),slab) || throw(InvalidSounding(:negative_effective_oxygen_optical_depth))
    return slab
end

"""
ABSCO table saved as disjoint wavenumber slices: the loaded table, its host
Float64 node wavenumbers and the node indices of each slice.
"""
struct BandedAbsco{L}
    lut::L
    nodes::Vector{Float64}
    slices::Vector{UnitRange{Int}}
end
float32_table_nodes(source::BandedAbsco) = float32_table_nodes(source.lut)

# Device subcolumns apply to banded Float32 ABSCO tables with Float64 nodes
# resident on a GPU; other providers keep host layers.
uses_absco_subcolumns(binding,provider) = false
uses_absco_subcolumns(::BandedAbsco,lut::AA.AbscoLUT{Float32,Vector{Float64}}) = device_resident(lut.architecture)

# Wavenumber interval whose queries read only nodes `slice` of `nodes` with
# `scheme`, which reads `spectral_stencil_reach` nodes beyond each bracket;
# `nothing` when the slice is too short for the scheme.
function stencil_coverage_cm1(nodes,slice,scheme)
    below,above = AA.spectral_stencil_reach(scheme)
    lo,hi = first(slice)+below,last(slice)-above
    return lo < hi ? (nodes[lo],nodes[hi]) : nothing
end
covers(interval,lo,hi) = !isnothing(interval) && first(interval) <= lo && hi <= last(interval)

# Wavenumber bounds (cm⁻¹) of an increasing wavelength grid in nm.
wavenumber_bounds(λ) = (nm_to_cm1(last(λ)),nm_to_cm1(first(λ)))

"""
    spectroscopy_for_window(binding, λ, gas, scheme, window)

Table of `binding` for the absorption wavelengths `λ` (nm) of `window`. A
banded table must hold them in one saved slice, including the nodes the ABSCO
lookup `scheme` reads beyond the slice's bracketing nodes.
"""
spectroscopy_for_window(model,λ,gas,scheme,window) = model
function spectroscopy_for_window(source::BandedAbsco,λ,gas,scheme,window)
    lo,hi = wavenumber_bounds(λ)
    any(slice -> covers(stencil_coverage_cm1(source.nodes,slice,scheme),lo,hi),source.slices) ||
        throw(ArgumentError("$gas spectroscopy of window $window ($(lo)–$(hi) cm⁻¹, including its spectral buffer) " *
                            "is not inside one saved ABSCO slice with the $(absco_interpolation_name(scheme)) " *
                            "lookup's extra nodes $(AA.spectral_stencil_reach(scheme))"))
    return source.lut
end

"""
    window_provider(sources, g, gas, λ, window)

Spectroscopy table of `gas` for the absorption wavelengths `λ` (nm) of
`window`, checked to cover them with the recipe's ABSCO lookup.
"""
function window_provider(sources,g,gas,λ,window)
    scheme = sources.absco_interpolation
    provider = spectroscopy_for_window(window_spectroscopy(g,sources,gas),λ,gas,scheme,window)
    check_table_coverage(provider,spectral_nodes(sources,provider),λ,gas,scheme,window)
    return provider
end

"""Gases whose tables a window reads: fixed absorbers, fitted gas states and an effective O₂ path."""
function window_table_gases(w,states)
    gases = unique(vcat(w.fixed_gases,[s.species for s in states if s.kind isa GasProfileState]))
    any(s -> effective_oxygen_path(s.kind),states) && union!(gases,("O2",))
    return gases
end

"""
    check_window_coverage(sources, window, states, λ)

Check that every spectroscopy table `window` reads covers the absorption
wavelengths `λ` (nm), such as the window's widest grid over a run.
"""
function check_window_coverage(sources,w,states,λ)
    for gas in window_table_gases(w,states)
        haskey(sources.spectroscopy,gas) && window_provider(sources,nothing,gas,λ,w.id)
    end
    return nothing
end

"""
    check_table_coverage(provider, nodes, λ, gas, scheme, window)

Throw an `ArgumentError` naming `gas` and `window` unless the table nodes
cover the absorption wavelengths `λ` (nm), including the nodes the ABSCO
lookup `scheme` reads beyond its brackets, and, for an ABSCO table, unless
those nodes are free of gaps between concatenated table segments (the gaps
the run's cached `AA.SpectralNodes` found once). Outside its nodes a lookup
would give zero, and a lookup across a gap would interpolate between
segments; linear lookups (the fused host profile and the deferred
`AA.LinearSpectralStencil`) do not check gaps themselves, so this check, once
per window, is what rejects them. `AA.SpectralNodes` also flags a first or
last table interval that is wider than its neighbours, so a window reaching
such an end interval is rejected even with a linear lookup; operational ABSCO
tables end on regular spacing. Providers without spectral nodes pass.
"""
check_table_coverage(provider,nodes,λ,gas,scheme,window) = nothing
function check_table_coverage(lut::AA.AbscoLUT,nodes::AA.SpectralNodes,λ,gas,scheme,window)
    check_node_coverage(nodes,λ,gas,scheme,window)
    lo,hi = wavenumber_bounds(λ)
    AA.crosses_spectral_gap(nodes,lo,hi,scheme) &&
        throw(ArgumentError("$gas spectroscopy table has a gap between table segments inside window $window " *
                            "($(lo)–$(hi) cm⁻¹, including ILS wings and Doppler shifts) with the " *
                            "$(absco_interpolation_name(scheme)) lookup"))
    return nothing
end
# An interpolation table is linear in wavenumber whatever the recipe's ABSCO scheme.
check_table_coverage(model::AA.InterpolationModel,nodes,λ,gas,scheme,window) =
    check_node_coverage(table_node_wavenumbers(model),λ,gas,AA.LinearSpectralInterpolation(),window)
table_node_wavenumbers(model::AA.InterpolationModel) = Vector{Float64}(Array(model.ν))

function check_node_coverage(nodes,λ,gas,scheme,window)
    lo,hi = wavenumber_bounds(λ)
    covers(stencil_coverage_cm1(nodes,eachindex(nodes),scheme),lo,hi) ||
        throw(ArgumentError("$gas spectroscopy table ($(first(nodes))–$(last(nodes)) cm⁻¹) does not cover window " *
                            "$window ($(lo)–$(hi) cm⁻¹, including ILS wings and Doppler shifts) with the " *
                            "$(absco_interpolation_name(scheme)) lookup's extra nodes $(AA.spectral_stencil_reach(scheme))"))
    return nothing
end

function load_spectroscopy(s::AbscoTable, species, arch)
    lut = AA.load_absco_lut(s.path; architecture=arch)
    lut.mol == AA.resolve_molecule(species) ||
        throw(ArgumentError("ABSCO molecule $(lut.mol) does not match $species"))
    isempty(s.wavenumber_ranges_cm1) && return lut
    nodes = AA.absco_node_wavenumbers(lut)
    slices = map(s.wavenumber_ranges_cm1) do (lo,hi)
        left,right = searchsortedfirst(nodes,lo),searchsortedlast(nodes,hi)
        left < right || throw(ArgumentError("ABSCO slice $(lo)–$(hi) cm⁻¹ must contain at least two stored nodes"))
        left:right
    end
    return BandedAbsco(lut,nodes,slices)
end

function load_spectroscopy(s::InterpolatedTable, species, arch)
    table = AA.load_interpolation_model(s.path)
    table isa AA.InterpolationModel || throw(ArgumentError("expected an AtmosphericAbsorption interpolation table"))
    typeof(table.architecture) === typeof(arch) && return table
    storage = AA.array_type(arch)
    AA.InterpolationModel(storage(table.ν),table.p,table.T,storage(table.σ),table.vmr,arch)
end

function load_spectroscopy(s::HitranLines, species, arch)
    port = AA.HitranPort(s.path; edition=s.edition)
    isotope = isotope_for_id(species)
    lines = if isnothing(isotope)
        AA.load_lines(port; mol=species)
    else
        selected = AA.load_lines(port; mol=isotope.gas.molecule, iso=isotope.isotope)
        # The loaded line list is private. Remove HITRAN's reference abundance
        # before multiplying by the scene's actual isotopologue column.
        selected.S ./= reference_abundance(isotope)
        selected
    end
    isempty(lines.ν0) && throw(ArgumentError("no HITRAN lines for $species in $(s.path)"))
    AA.LineByLineModel(lines; architecture=arch)
end

# Layer cross-sections on the ascending wavenumbers `ν`. `absco_interpolation`
# applies to ABSCO tables only: interpolation tables are linear in ν and
# line-by-line models are evaluated at `ν` directly.
function cross_section_layers(model, ν, p, t, broadener, absco_interpolation, nodes)
    isnothing(broadener) || throw(ArgumentError("this spectroscopy table has a fixed broadener"))
    AA.compute_cross_section_profile(model,ν,p,t)
end

check_absco_broadener(model::AA.AbscoLUT,broadener) =
    isnothing(broadener) && length(model.vmr)>1 &&
        throw(ArgumentError("ABSCO with multiple broadener nodes requires a broadener_vmr profile"))

# Linear lookup: AtmosphericAbsorption's fused table interpolation.
function cross_section_layers(model::AA.AbscoLUT, ν, p, t, broadener, ::AA.LinearSpectralInterpolation, nodes)
    check_absco_broadener(model,broadener)
    AA.compute_cross_section_profile(model,ν,p,t; vmr=broadener)
end

# Any other stencil: the layer cross-sections at the table nodes the stencil
# reads, interpolated in wavenumber with the generic node-sum kernel. Each
# layer is one node-sum column with unit weight. The run's cached
# `AA.SpectralNodes` validate the table nodes and find their gaps once.
function cross_section_layers(model::AA.AbscoLUT, ν, p, t, broadener, scheme::AA.AbstractSpectralInterpolation, nodes)
    check_absco_broadener(model,broadener)
    spectral = table_spectral_nodes(nodes,model)
    stencil = AA.absco_spectral_stencil(scheme,spectral,float64_vector(ν),eltype(model))
    band = AA.stencil_node_range(stencil)
    out = AA.array_type(model.architecture){eltype(model)}(undef,length(ν),length(p))
    isempty(band) && return fill!(out,zero(eltype(model)))
    σ = AA.compute_cross_section_profile(model,view(spectral.ν,band),p,t; vmr=broadener)
    return AA.interpolate_node_sums!(out,stencil,σ,first(band))
end
float64_vector(x::Vector{Float64}) = x
float64_vector(x::AbstractVector) = Vector{Float64}(x)
table_spectral_nodes(nodes::AA.SpectralNodes,model) = nodes
table_spectral_nodes(::Nothing,model::AA.AbscoLUT) = AA.SpectralNodes(model)

function cross_section_layers(model::AA.LineByLineModel, ν, p, t, broadener, absco_interpolation, nodes)
    AA.compute_cross_section_profile(model,ν,p,t; vmr=broadener)
end

function optical_depth(model::AA.AbstractCrossSectionModel,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2;
                         broadener_vmr=nothing,absco_interpolation,nodes=nothing)
    σ = optical_depth_sections(model,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,broadener_vmr,absco_interpolation,nodes)
    return σ .* reshape(gas_column_cm2,1,:)
end

function optical_depth_sections(model,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,broadener_vmr,
                                absco_interpolation,nodes)
    check_layer_inputs(wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,broadener_vmr)
    ν = reverse(nm_to_cm1.(wavelength_nm))
    σ = cross_section_layers(model,ν,pressure_hpa,temperature_k,broadener_vmr,absco_interpolation,nodes)
    # Wavelength increases in the opposite direction to the wavenumber lookup.
    host = reshape(σ isa Array ? σ : Array(σ),length(ν),length(pressure_hpa))
    return view(host,size(host,1):-1:1,:)
end

function check_layer_inputs(wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,broadener_vmr)
    n = length(pressure_hpa)
    n > 0 || throw(ArgumentError("spectroscopy needs at least one atmospheric layer"))
    n == length(temperature_k) == length(gas_column_cm2) || throw(DimensionMismatch("atmospheric layers"))
    !isempty(wavelength_nm) && all(x->isfinite(x) && x>0,wavelength_nm) &&
        all(>(0),diff(wavelength_nm)) || throw(ArgumentError("wavelength_nm must be positive and increasing"))
    all(x->isfinite(x) && x>0,pressure_hpa) && all(x->isfinite(x) && x>0,temperature_k) ||
        throw(ArgumentError("pressure_hpa and temperature_k must be positive"))
    all(x->isfinite(x) && x>=0,gas_column_cm2) || throw(ArgumentError("gas columns must be finite and nonnegative"))
    if !isnothing(broadener_vmr)
        length(broadener_vmr)==n || throw(DimensionMismatch("one broadener VMR is required per layer"))
        all(x->isfinite(x) && 0<=x<=1,broadener_vmr) || throw(ArgumentError("broadener VMR must be in [0, 1]"))
    end
    return nothing
end
