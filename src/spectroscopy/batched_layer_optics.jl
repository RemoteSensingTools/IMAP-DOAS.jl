# Layer optical depths reduced to per-state sums on the device, batched over soundings.
#
# A window whose layer optics and gas providers support it defers its layer
# spectroscopy during scene preparation. Preparation still validates each
# sounding's own pressure, temperature, broadener and column profiles and keeps
# its own Doppler-shifted absorption grid. The batch then evaluates all of its
# soundings together and writes the fixed and per-state optical depths of the
# stacked design directly, without a wavelength × layer matrix per sounding.

"""
One gas of one sounding, reduced to the weighted layer sums its window needs.
Column `c` is `Σₖ wₖc σ(ν; pₖ, Tₖ, qₖ)` over layers `k` with pressure `pₖ`,
temperature `Tₖ` and broadener abundance `qₖ` (for an ABSCO table the wet H₂O
mole fraction), where `wₖc` is the signed layer column times the state's layer weight. `slots[c]` is the column of the stacked layer
depths it adds to: 1 for the fixed optical depth and `1 + j` for state `j`. `data` holds the provider's reduction of the
thermodynamic interpolation and `stencil` interpolates the provider's node
sums to each absorption sample (`layer_sum_stencil`).
"""
struct LayerSumGas{L,D,S}
    gas::String
    provider::L
    data::D
    slots::Vector{Int}
    stencil::S
end

"""
Deferred fixed and per-state optical depths of one prepared window. The
sounding identifiers name a sounding whose batched optical depths fail.
"""
struct DeferredLayerSums{G<:LayerSumGas}
    gases::Vector{G}
    samples::Int
    nstates::Int
    window::String
    sounding_id::Int64
    frame::Int
    footprint::Int
end

"""
    defers_layer_sums(optics, backend, precision, transport, states, nspectra)

Whether a window defers its layer spectroscopy to `batched_layer_sums`. The
batched sums are a Float32 device evaluation, so a Float64 or host run keeps
host layer optics. Every gas provider of the window must also satisfy
`batched_layer_provider`.
"""
defers_layer_sums(optics,backend,precision,transport,states,nspectra) = false
defers_layer_sums(::BatchedLayerOptics,::NVIDIA,::Type{Float32},::NonScattering,states,nspectra) =
    nspectra == 1 && !any(s -> needs_host_layers(s.kind),states)

"""
    needs_host_layers(kind) -> Bool

Whether a state of `kind` reads layer-resolved optical depths on the host, so
its window keeps host layer optics. A fitted reflecting boundary does.
"""
needs_host_layers(::StateKind) = false
needs_host_layers(::ReflectorPressure) = true

"""
    batched_layer_provider(optics, provider)

Whether `optics` evaluates `provider` in batched device layer sums: Float32
ABSCO tables resident on a GPU, mirroring `supports_absco_subcolumns`.
"""
batched_layer_provider(optics,provider) = false
batched_layer_provider(::BatchedLayerOptics,lut::AA.AbscoLUT{Float32}) = device_resident(lut.architecture)
device_resident(::AA.Architectures.AbstractArchitecture) = false
device_resident(::AA.Architectures.GPU) = true

"""
    layer_sum_node_wavenumbers(provider)

Host Float64 spectral nodes (cm⁻¹) of a batched layer-sum provider.
"""
layer_sum_node_wavenumbers(lut::AA.AbscoLUT) = AA.absco_node_wavenumbers(lut)

"""
    layer_sum_stencil(provider, nodes, ν, scheme)

Spectral stencil of the recipe's ABSCO interpolation `scheme` for the Float64
wavenumbers `ν` against the provider's Float64 node wavenumbers, with weights
in the provider's value type. `accumulate_layer_columns!` evaluates it with
`AA.stencil_value`, the same for every stencil type.
"""
layer_sum_stencil(lut::AA.AbscoLUT,nodes,ν,scheme::AA.AbstractSpectralInterpolation) =
    AA.absco_spectral_stencil(scheme,nodes,ν,eltype(lut))

"""
Run cache of each ABSCO table's validated Float64 node wavenumbers
(`AA.SpectralNodes`): the nodes are copied to the host, checked and scanned
for gaps once per table and run, not once per sounding. Tables on one spectral
grid share one entry, so their gases share one spectral stencil per sounding.
"""
layer_node_cache() = (; nodes=IdDict{Any,AA.SpectralNodes{Vector{Float64}}}(), lock=ReentrantLock())
layer_nodes(sources,provider) = cached_layer_nodes(get(sources,:layer_nodes,nothing),provider)
cached_layer_nodes(::Nothing,provider) = AA.SpectralNodes(layer_sum_node_wavenumbers(provider))
function cached_layer_nodes(cache::NamedTuple,provider)
    lock(cache.lock) do
        get!(cache.nodes,provider) do
            ν = layer_sum_node_wavenumbers(provider)
            shared = findfirst(nodes -> nodes.ν == ν,collect(values(cache.nodes)))
            isnothing(shared) ? AA.SpectralNodes(ν) : collect(values(cache.nodes))[shared]
        end
    end
end

"""
    spectral_nodes(sources, provider)

The run's cached `AA.SpectralNodes` of an ABSCO table, `nothing` for providers
without tabulated wavenumber nodes.
"""
spectral_nodes(sources,provider) = nothing
spectral_nodes(sources,lut::AA.AbscoLUT) = layer_nodes(sources,lut)

check_layer_broadener(model,broadener) =
    isnothing(broadener) || throw(ArgumentError("this spectroscopy table has a fixed broadener"))
check_layer_broadener(model::AA.AbscoLUT,broadener) =
    isnothing(broadener) && length(model.vmr)>1 &&
        throw(ArgumentError("ABSCO with multiple broadener nodes requires a broadener_vmr profile"))

"""
Validated layer inputs of one gas, exactly as `window_layer_depth` would pass
them to the provider. Archived OCO atmospheres keep their signed columns.
"""
function layer_sum_inputs(provider,g,gas,λ,p,archived_gas,nodes)
    broadener = archived_gas && gas == "H2O" ? archived_water_broadener(provider,p) : scene_broadener(g,gas)
    temperature,column,profile,archived = depth_inputs(provider,g,gas,λ;broadener)
    check_layer_inputs(λ,p,temperature,archived ? abs.(column) : column,profile)
    check_layer_broadener(provider,profile)
    n = length(p)
    return (; provider, nodes, pressure=Vector{Float64}(p), temperature=Vector{Float64}(temperature),
              column=Vector{Float64}(column), broadener=isnothing(profile) ? zeros(n) : Vector{Float64}(profile))
end

"""
Weighted layer columns of each gas, in the order the host assembly sums them:
each state of the gas first, then the layers no state claims, which enter the
fixed optical depth unless the gas is fitted as archived subcolumns.
"""
function deferred_layer_sums(::Type{T},w,states,gases,inputs,archived_layers,archived_gases,pressure,abs_wl,
                             absco_interpolation;sounding_id=0,frame=0,footprint=0,corner_workspace=nothing) where T
    wavenumbers = nm_to_cm1.(abs_wl)
    function layer_columns(gas)
        input = inputs[gas]
        state_columns, assigned = state_layer_weights(gas,states,pressure,archived_layers)
        columns = [input.column .* weights for (_,weights) in state_columns]
        slots = [1+j for (j,_) in state_columns]
        if !(gas in archived_gases) && !all(assigned)
            push!(columns,input.column .* .!assigned)
            push!(slots,1)
        end
        return (; gas, input, columns, slots)
    end
    used = filter(g -> !isempty(g.columns),map(layer_columns,gases))
    # Gases whose tables share their nodes share one spectral stencil.
    shared(input) = (objectid(input.nodes),typeof(input.provider))
    stencils = Dict(shared(g.input) => layer_sum_stencil(g.input.provider,g.input.nodes,wavenumbers,absco_interpolation)
                    for g in unique(g -> shared(g.input),used))
    # `stack` keeps a single state column a matrix.
    entries = [layer_sum_gas(g.gas,g.input.provider,g.input,stack(g.columns),g.slots,stencils[shared(g.input)],corner_workspace) for g in used]
    return DeferredLayerSums(entries,length(abs_wl),length(states),w.id,Int64(sounding_id),Int(frame),Int(footprint))
end

# ABSCO lookups are linear in the table values: every spectral scheme is linear
# in the node values and the lookup is multilinear in (p, T, broadener). Summing the layer
# weights at each table corner first reduces every layer sum to one weighted sum
# of table spectra, which is then interpolated to the sounding's grid.
function layer_sum_gas(gas,lut::AA.AbscoLUT,input,weights,slots,stencil,workspace)
    args = (lut,input.pressure,input.temperature,input.broadener,weights)
    corners = isnothing(workspace) ? AA.weighted_absco_corners(args...) :
              AA.weighted_absco_corners(args...;workspace)
    return LayerSumGas(gas,lut,corners,slots,stencil)
end

# One sounding's samples, its column of the batched spectral stencil and the
# column of the stacked layer depths fed by each node-sum column. `native`
# starts at table node `first_node`; samples outside the table add zero.
# `sounding`, `slot`, `stencil_column`, `lengths` and `first_node` are index
# positions and lengths, not choices.
@kernel function accumulate_layer_columns!(depths, native, stencil, sounding, slot, stencil_column, lengths, first_node)
    i,c = @index(Global,NTuple)
    b = sounding[c]
    @inbounds if i <= lengths[b]
        τ = AA.stencil_value(stencil,i,stencil_column[c]) do k
            native[k-first_node+one(k),c]
        end
        depths[i,slot[c],b] += τ
    end
end

device_copy(backend,x) = copyto!(KA.allocate(backend,eltype(x),size(x)),x)
free_device!(arrays...) = foreach(KA.unsafe_free!,arrays)

"""
    accumulate_layer_sums!(depths, provider, entries, stencils)

Add the layer sums of every `(sounding, gas, stencil)` entry that uses
`provider` to `depths` (samples × (1 + states) × soundings: the fixed optical
depth, then one column per state), padded to the longest absorption grid. `stencils` holds the batched device spectral stencil of every sounding,
their node range and the sounding grid lengths.
"""
function accumulate_layer_sums!(depths,lut::AA.AbscoLUT{F},entries,stencils) where F
    # Two gases of one sounding may share a table. Each launch adds at most one
    # column to an optical depth, so later gases of a sounding follow in order.
    rank = Dict{Int32,Int}()
    launches = [Tuple{Int32,LayerSumGas,Int32}[]]
    for entry in entries
        r = rank[entry[1]] = get(rank,entry[1],0) + 1
        r > length(launches) && push!(launches,eltype(launches)[])
        push!(launches[r],entry)
    end
    for launch in launches
        accumulate_layer_launch!(depths,lut,launch,stencils)
    end
    return nothing
end

function accumulate_layer_launch!(depths,lut::AA.AbscoLUT{F},entries,stencils) where F
    backend = model_backend(depths)
    # One spectral band covers every sounding's Doppler-shifted grid.
    first_node, last_node = typemax(Int32), zero(Int32)
    for (_,_,e) in entries
        nodes = stencils.nodes[e]
        isempty(nodes) && continue
        first_node, last_node = min(first_node,Int32(first(nodes))), max(last_node,Int32(last(nodes)))
    end
    iszero(last_node) && return nothing
    sounding, slot, stencil = Int32[], Int32[], Int32[]
    for (k,gas,e) in entries
        append!(slot,gas.slots)
        append!(sounding,Iterators.repeated(k,length(gas.slots)))
        append!(stencil,Iterators.repeated(e,length(gas.slots)))
    end
    # Pack all soundings in order. Pairwise concatenation recopies each prefix.
    corners = vcat((gas.data for (_,gas,_) in entries)...)
    native = KA.allocate(backend,F,Int(last_node-first_node)+1,length(slot))
    AA.weighted_absco_node_sums!(native,lut,corners,first_node)
    columns = (device_copy(backend,sounding),device_copy(backend,slot),device_copy(backend,stencil))
    accumulate_layer_columns!(backend)(depths,native,stencils.stencil,
        columns...,stencils.lengths,first_node;ndrange=(size(depths,1),length(slot)))
    free_device!(native,columns...)
    return nothing
end

"""
    batched_layer_sums(sums, rows, T, backend)

Fixed (`rows × soundings`) and per-state (`rows × states × soundings`)
optical depths of windows that deferred their layer spectroscopy. Each
sounding fills its own leading samples; padding stays zero. A nonfinite
optical depth fails as the host assembly does.
"""
function batched_layer_sums(sums::AbstractVector{<:DeferredLayerSums},rows,::Type{T},backend) where T
    fixed, coefficients = batched_layer_sums_unchecked(sums,rows,T,backend)
    finite = host_array(vec(all(isfinite,fixed;dims=1)) .& vec(all(isfinite,coefficients;dims=(1,2))))
    k = findfirst(!,finite)
    isnothing(k) || throw(ArgumentError(nonfinite_layer_sums_message(sums[k],rows,T,backend)))
    return fixed, coefficients
end

function batched_layer_sums_unchecked(sums::AbstractVector{<:DeferredLayerSums},rows,::Type{T},backend) where T
    device = model_backend(to_backend(backend,T[]))
    nstates = first(sums).nstates
    all(s -> s.nstates == nstates && s.samples <= rows,sums) ||
        throw(DimensionMismatch("stacked layer sums need one state layout and fitting grids"))
    depths = KA.zeros(device,T,rows,1+nstates,length(sums))
    # One upload holds each distinct sounding stencil, shared by its gases.
    index = IdDict{Any,Int32}()
    unique_gases = LayerSumGas[]
    providers = IdDict{Any,Vector{Tuple{Int32,LayerSumGas,Int32}}}()
    order = Any[]
    for (k,s) in pairs(sums), gas in s.gases
        e = get!(index,gas.stencil) do
            push!(unique_gases,gas)
            Int32(length(unique_gases))
        end
        list = get!(providers,gas.provider) do
            push!(order,gas.provider)
            Tuple{Int32,LayerSumGas,Int32}[]
        end
        push!(list,(Int32(k),gas,e))
    end
    stencil = Adapt.adapt(device,AA.batch_stencils([g.stencil for g in unique_gases],rows))
    stencils = (; stencil, nodes=[AA.stencil_node_range(g.stencil) for g in unique_gases],
                  lengths=device_copy(device,Int32[s.samples for s in sums]))
    # Providers accumulate in a fixed order, so each sounding is reproducible.
    for provider in order
        accumulate_layer_sums!(depths,provider,providers[provider],stencils)
    end
    free_device!(stencils.lengths)
    Adapt.adapt(FreeDeviceArrays(),stencil)
    # Both read-only views retain the batch storage, with wavelength contiguous.
    return view(depths,:,1,:), view(depths,:,2:size(depths,2),:)
end

"""Adaptor that frees every device array of a structure, such as a spectral stencil, through `Adapt`."""
struct FreeDeviceArrays end
Adapt.adapt_storage(::FreeDeviceArrays,x::AbstractArray) = (KA.unsafe_free!(x); x)

# Evaluate each gas of the failing sounding alone to name it.
function nonfinite_layer_sums_message(sums::DeferredLayerSums,rows,::Type{T},backend) where T
    failing = String[]
    for gas in sums.gases
        single = DeferredLayerSums([gas],sums.samples,sums.nstates,sums.window,sums.sounding_id,sums.frame,sums.footprint)
        fixed, coefficients = batched_layer_sums_unchecked([single],rows,T,backend)
        all(isfinite,fixed) && all(isfinite,coefficients) || push!(failing,gas.gas)
    end
    gases = isempty(failing) ? "" : "/" * join(failing,",")
    return "invalid optical_depth$gases in $(sums.window) of sounding $(sums.sounding_id) " *
           "(frame $(sums.frame), footprint $(sums.footprint))"
end

layer_depth_varies(fixed,coefficients,reflector_layer_depth,reflector_layer_curvature) =
    spectrally_varies(fixed) || any(spectrally_varies,eachcol(coefficients)) ||
    any(spectrally_varies,eachcol(reflector_layer_depth)) || any(spectrally_varies,eachcol(reflector_layer_curvature))
# Deferred spectroscopy is assumed to vary, so the support check always runs.
layer_depth_varies(::DeferredLayerSums,coefficients,reflector_layer_depth,reflector_layer_curvature) = true
spectrally_varies(x) = !isempty(x) && !all(==(first(x)),x)

select_state_columns(coefficients,columns) = coefficients[:,columns]
function select_state_columns(sums::DeferredLayerSums,columns)
    slot(s) = s == 1 ? 1 : (j = findfirst(==(s-1),columns); isnothing(j) ? 0 : 1+j)
    gases = [select_layer_columns(gas,kept,map(slot,gas.slots[kept]))
             for (gas,kept) in ((gas,findall(s -> slot(s) != 0,gas.slots)) for gas in sums.gases) if !isempty(kept)]
    return DeferredLayerSums(gases,sums.samples,length(columns),sums.window,sums.sounding_id,sums.frame,sums.footprint)
end
select_layer_columns(gas::LayerSumGas{<:AA.AbscoLUT},kept,slots) =
    LayerSumGas(gas.gas,gas.provider,gas.data[kept],slots,gas.stencil)
# Fixed and per-state depths of one deferred window share one reduction.
selected_fixed(fixed,coefficients) = fixed
selected_fixed(::DeferredLayerSums,coefficients::DeferredLayerSums) = coefficients

"""
Host fixed and per-state optical depths for a window fitted outside a stacked
solve, evaluated by the same batched device sums for one sounding.
"""
resolve_layer_sums(w,backend) = resolve_layer_sums(w.fixed,w,backend)
resolve_layer_sums(fixed,w,backend) = w
function resolve_layer_sums(sums::DeferredLayerSums,w,backend)
    fixed, coefficients = batched_layer_sums([sums],sums.samples,eltype(w.λ),backend)
    resolved = (; w..., fixed=vec(host_array(fixed)), coefficients=host_array(coefficients)[:,:,1])
    hasproperty(w,:potassium_template) || return resolved
    return (; resolved..., potassium_template=resolve_layer_sums(w.potassium_template,backend))
end

# Whether a scene holds deferred sums follows from its window types, so scenes
# without them pass through unchanged and type-stably.
deferred_layer_windows(::Tuple{}) = false
deferred_layer_windows(t::Tuple) = deferred_layer_windows(first(t)) || deferred_layer_windows(Base.tail(t))
deferred_layer_windows(w::NamedTuple) =
    holds_deferred_sums(get(w,:fixed,nothing)) || deferred_layer_windows(get(w,:potassium_template,nothing))
deferred_layer_windows(::Nothing) = false
holds_deferred_sums(::DeferredLayerSums) = true
holds_deferred_sums(fixed) = false

resolve_layer_sums(scene::SpectralScene,backend) = scene
resolve_layer_sums(scene::SpectralScene{<:PreparedWindowGroups},backend) =
    deferred_layer_windows(scene.groups.windows) ? resolve_deferred_scene(scene,backend) : scene
function resolve_deferred_scene(scene::SpectralScene{<:PreparedWindowGroups{E,G,S,T}},backend) where {E,G,S,T}
    groups = map(group -> map(w -> resolve_layer_sums(w,backend),group),collect(scene.groups.windows))
    return SpectralScene(PreparedWindowGroups(groups,T),scene.frame,scene.footprint,scene.sounding_id,
                         scene.quality_flag,scene.status,scene.is_fire)
end
