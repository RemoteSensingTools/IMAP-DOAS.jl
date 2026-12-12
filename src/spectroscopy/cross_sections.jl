# Cross sections from AtmosphericAbsorption at each layer's pressure, temperature and
# broadener, mapped from wavenumber to increasing vacuum wavelength, and the
# `optical_depth` generic function that spectroscopy providers implement.

"""Construct wavelength-by-layer vertical optical depth from spectroscopy and columns."""
function optical_depth end

const BuiltInCrossSectionModel = Union{AA.AbscoLUT,AA.InterpolationModel,AA.LineByLineModel}

"""
    SectionOwnership

Who may overwrite the cross-section matrix a provider returns from
`cross_section_layers`. The Float32 layer-depth path multiplies the cross
sections by the gas column in the provider's own matrix when it may, which
saves one wavelength × layer allocation per gas and sounding. A provider that
returns a matrix it keeps (a cache, a table) must never see it modified.

A new provider is `ProviderOwnsSections` unless it declares otherwise with
`section_ownership(::MyModel) = CallerOwnsSections()`, which promises a newly
allocated matrix on every call.
"""
abstract type SectionOwnership end
"""Every lookup allocates its result: the caller may overwrite it."""
struct CallerOwnsSections <: SectionOwnership end
"""The result may be shared with the provider: read only (the default)."""
struct ProviderOwnsSections <: SectionOwnership end

section_ownership(model) = ProviderOwnsSections()
# AtmosphericAbsorption's profile lookups allocate their output per call
# (checked for each model by "Float32 layer depth never modifies provider data").
section_ownership(::BuiltInCrossSectionModel) = CallerOwnsSections()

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

"""
    optical_depth(model, wavelength_nm, pressure_hpa, temperature_k, gas_column_cm2;
                  broadener_vmr, absco_interpolation, nodes)

Evaluate vertical optical depth for each wavelength and atmospheric layer.
The provider evaluates cross sections in cm² per molecule at layer pressure,
temperature and broadener abundance. Multiplication by the gas column in
molecules per cm² gives dimensionless depth. Output rows follow the supplied
vacuum wavelength order. The caller applies slant geometry.
"""
function optical_depth(model::AA.AbstractCrossSectionModel,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2;
                         broadener_vmr=nothing,absco_interpolation,nodes=nothing)
    sections = layer_sections_in_wavenumber_order(model,wavelength_nm,pressure_hpa,temperature_k,
                                                gas_column_cm2,broadener_vmr,absco_interpolation,nodes)
    σ = wavelength_order(sections)
    return σ .* reshape(gas_column_cm2,1,:)
end

# Wavelength increases in the opposite direction to the wavenumber lookup.
wavelength_order(sections) = view(sections,lastindex(sections,1):-1:firstindex(sections,1),:)

function layer_sections_in_wavenumber_order(model,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,
                                           broadener_vmr,absco_interpolation,nodes)
    check_layer_inputs(wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,broadener_vmr)
    ν = reverse(nm_to_cm1.(wavelength_nm))
    σ = cross_section_layers(model,ν,pressure_hpa,temperature_k,broadener_vmr,absco_interpolation,nodes)
    # A host array is returned as it is (possibly shared with the provider); a
    # device array is copied to the host (`host_array`, src/retrieval/solve.jl).
    return reshape(host_array(σ),length(ν),length(pressure_hpa))
end

function check_layer_inputs(wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,broadener_vmr)
    n = length(pressure_hpa)
    n > 0 || throw(ArgumentError("spectroscopy needs at least one atmospheric layer"))
    n == length(temperature_k) == length(gas_column_cm2) || throw(DimensionMismatch("atmospheric layers"))
    !isempty(wavelength_nm) && all(x->isfinite(x) && x>0,wavelength_nm) &&
        all(i -> wavelength_nm[i] > wavelength_nm[i-1],firstindex(wavelength_nm)+1:lastindex(wavelength_nm)) || throw(ArgumentError("wavelength_nm must be positive and increasing"))
    all(x->isfinite(x) && x>0,pressure_hpa) && all(x->isfinite(x) && x>0,temperature_k) ||
        throw(ArgumentError("pressure_hpa and temperature_k must be positive"))
    all(x->isfinite(x) && x>=0,gas_column_cm2) || throw(ArgumentError("gas columns must be finite and nonnegative"))
    if !isnothing(broadener_vmr)
        length(broadener_vmr)==n || throw(DimensionMismatch("one broadener VMR is required per layer"))
        all(x->isfinite(x) && 0<=x<=1,broadener_vmr) || throw(ArgumentError("broadener VMR must be in [0, 1]"))
    end
    return nothing
end
