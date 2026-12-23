# Checks of spectroscopy tables against a window: wavenumber coverage, Float32 nodes and
# the broadener and layer profiles a table needs.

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

"""
    check_line_coverage(recipe, states, sources, models)

Refuse a gas whose line list has no line that can absorb in a window that uses
it: its optical depth would be zero throughout, without a word. `states` holds
the states of each window; `sources` the recipe's spectroscopy bindings and
`models` what was loaded from them, by gas.
"""
function check_line_coverage(recipe,states,sources,models)
    for (w,active) in zip(recipe.windows,states), gas in window_table_gases(w,active)
        haskey(models,gas) && check_window_lines(models[gas],get(sources,gas,nothing),gas,w)
    end
    return nothing
end
# Tables are checked by their node range (`check_table_coverage`).
check_window_lines(model,source,gas,w) = nothing
function check_window_lines(model::AA.LineByLineModel,source,gas,w)
    lines, reach = model.lines.ν0, model.wing_cutoff
    short, long = w.range_nm
    lo, hi = wavenumber_bounds(w.range_nm)
    any(ν -> lo-reach <= ν <= hi+reach,lines) && return nothing
    throw(ArgumentError("$(line_list_name(source)) has no $gas line that absorbs in window $(w.id) ($(short)–$(long) nm, " *
                        "$(round(lo;digits=1))–$(round(hi;digits=1)) cm⁻¹; line wings reach $reach cm⁻¹); its $gas lines span " *
                        "$(minimum(lines))–$(maximum(lines)) cm⁻¹. Give lines for the window, or take $gas out of it"))
end
line_list_name(source::HitranLines) = "the line list $(source.path)"
line_list_name(source) = "the line-by-line model"
