# The radiative-transfer interface: `NonScattering` (Beer–Lambert, built in) and the
# functions another transport model implements to supply layer-resolved radiance.

"""Radiative transfer selected by a scientific recipe."""
abstract type AbstractRadiativeTransfer end

"""Beer–Lambert transport for reflected sunlight and direct-sun observations."""
struct NonScattering <: AbstractRadiativeTransfer end

"""
    parse_radiative_transfer(::Val{model}, table, directory)

Extend science TOML with a radiative-transfer model. Validate the entire
`[radiative_transfer]` table, including the `model` key, and return a concrete
`AbstractRadiativeTransfer`. Resolve relative files from `directory`.
"""
function parse_radiative_transfer(::Val{M}, table, directory) where M
    throw(ArgumentError("unknown radiative_transfer.model = $(repr(String(M)))"))
end

function parse_radiative_transfer(::Val{:non_scattering}, table, directory)
    fields(table, ("model",), "radiative_transfer")
    return NonScattering()
end

function radiative_transfer_config(table, directory)
    table isa AbstractDict || throw(ArgumentError("radiative_transfer must be a table"))
    model = required(table, "model", "radiative_transfer")
    model isa String && !isempty(model) ||
        throw(ArgumentError("radiative_transfer.model must be a nonempty string"))
    transport = parse_radiative_transfer(Val(Symbol(model)),table,directory)
    transport isa AbstractRadiativeTransfer ||
        throw(ArgumentError("radiative_transfer.model must select an AbstractRadiativeTransfer"))
    return transport
end

"""Return the radiative-transfer model name for inspection and product provenance."""
transport_name(model::AbstractRadiativeTransfer) = string(typeof(model))
transport_name(::NonScattering) = "non_scattering"

"""
    prepare_transport(model, raw, window, context)

Prepare one window for an alternate `AbstractRadiativeTransfer`. The raw
window can be an open HDF5 group or an in-memory dictionary. Copy any data
needed by the evaluator while the input is open. The context includes the
unaggregated wavelength-by-layer vertical optical depths by species.
"""
prepare_transport(model::AbstractRadiativeTransfer,raw,window,context) =
    throw(ArgumentError("implement prepare_transport for $(typeof(model))"))

"""
    transport_evaluator(model, prepared, backend, context)

Construct a callable `evaluate!(fine, state)` for the selected backend and
sounding columns. Fill the high-resolution separable radiance responses and
the final additive path-radiance column on each trial. The instrument applies
its common ILS to every column once. See the radiative-transfer guide for the
column layout, wavelength frames and state indices.
"""
transport_evaluator(model::AbstractRadiativeTransfer,prepared,backend,context) =
    throw(ArgumentError("implement transport_evaluator for $(typeof(model)) on $(typeof(backend))"))

struct PreparedTransport{M<:AbstractRadiativeTransfer,P}
    model::M
    data::P
end

check_transport(::NonScattering, window, detection) = nothing

function check_transport(model::AbstractRadiativeTransfer, window, detection)
    window.fit_space isa RadianceSpace ||
        throw(ArgumentError("$(transport_name(model)) requires radiance fit space in $(window.id)"))
    isempty(detection) ||
        throw(ArgumentError("$(transport_name(model)) does not support potassium screening"))
    return nothing
end
