# Layer optical depths reduced to per-state sums on the device, batched over soundings.
#
# A window whose layer optics and gas providers support it defers its layer
# spectroscopy during scene preparation. Preparation still validates each
# sounding's own pressure, temperature, broadener and column profiles and keeps
# its own Doppler-shifted absorption grid. The batch then evaluates all of its
# soundings together and writes the fixed and per-state optical depths of the
# stacked design directly, without a wavelength × layer matrix per sounding.
# Under a fitted reflecting boundary each layer of a fixed gas is a column of its
# own, so the device also builds the layer depths that the boundary cuts.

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
Deferred optical depths of one prepared window, column by column of its
stacked layer depths: 1 is the fixed optical depth, `1 + j` the depth per unit
of state `j` (`nstates` states), and under a fitted reflecting boundary
`1 + nstates + k` the full depth `τ_k` of reflecting layer `k`: the
`met_layers` Met layers, then the `virtual_layers` layers below the Met
surface (see `add_optical_depth` for `PressureTerm`). The sounding
identifiers name a sounding whose batched optical depths fail.
"""
struct DeferredLayerSums{G<:LayerSumGas}
    gases::Vector{G}
    samples::Int
    nstates::Int
    met_layers::Int
    virtual_layers::Int
    window::String
    sounding_id::Int64
    frame::Int
    footprint::Int
end
reflector_columns(sums::DeferredLayerSums) = sums.met_layers + sums.virtual_layers
layer_sum_columns(sums::DeferredLayerSums) = 1 + sums.nstates + reflector_columns(sums)
same_layout(a::DeferredLayerSums,b::DeferredLayerSums) =
    a.nstates == b.nstates && a.met_layers == b.met_layers && a.virtual_layers == b.virtual_layers

"""A window without a fitted reflecting boundary: its fixed gases enter the fixed optical depth."""
struct NoReflectorLayers end

"""
The layers a fitted reflecting boundary cuts in deferred layer sums: `met`
Met layers, then the virtual layer `virtual` below the Met surface (`nothing`
or an `EffectiveOxygenLayer`). Each layer of a fixed gas becomes a column of
its own, so the device builds the full layer depths `τ_k` that the forward
model cuts at the fitted pressure.
"""
struct ReflectorLayers{V}
    met::Int
    virtual::V
end
met_layer_count(::NoReflectorLayers) = 0
met_layer_count(r::ReflectorLayers) = r.met
virtual_layer_count(::NoReflectorLayers) = 0
virtual_layer_count(r::ReflectorLayers) = virtual_layer_count(r.virtual)

"""
The full Met column seen by surface emission under a deferred effective O₂
path (see `surface_depth`): the fixed optical depth plus the first
`met_layers` reflecting layers, formed when the batch is evaluated
(`stacked_surface_column`, `resolve_layer_sums`).
"""
struct DeferredSurfaceColumn
    met_layers::Int
end

"""
    surface_column(fixed, layers, met)

Optical depth of the full Met column, `τ_s = τ_fixed + Σ_{k ∈ met} τ_k`, for
surface emission under an effective O₂ path. Host layers give the column;
deferred sums give a `DeferredSurfaceColumn` that the batch forms.
"""
surface_column(fixed::AbstractVector,layers::AbstractMatrix,met) = fixed .+ vec(sum(Base.view(layers,:,met);dims=2))
surface_column(::DeferredLayerSums,::DeferredLayerSums,met) = DeferredSurfaceColumn(length(met))

"""
    defers_layer_sums(optics, backend, precision, transport, states, nspectra)

Whether a window defers its layer spectroscopy to `batched_layer_sums`. The
batched sums are a Float32 device evaluation, so a Float64 or host run keeps
host layer optics. Every gas provider of the window must also satisfy
`batched_layer_provider`. A fitted reflecting boundary defers too: its layers
become columns of their own (`ReflectorLayers`).
"""
defers_layer_sums(optics,backend,precision,transport,states,nspectra) = false
defers_layer_sums(::BatchedLayerOptics,::NVIDIA,::Type{Float32},::NonScattering,states,nspectra) = nspectra == 1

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
each state of the gas first, then the layers no state claims
(`add_unclaimed_columns!`): they enter the fixed optical depth unless the gas
is fitted as archived subcolumns, or, under a fitted reflecting boundary
(`reflector`), each layer of a fixed gas is a column of its own.
"""
function deferred_layer_sums(::Type{T},w,states,gases,inputs,archived_layers,archived_gases,pressure,abs_wl,
                             absco_interpolation;reflector=NoReflectorLayers(),sounding_id=0,frame=0,footprint=0,
                             scratch=nothing) where T
    wavenumbers = absorption_wavenumbers(scratch,abs_wl)
    nstates = length(states)
    function layer_columns(gas)
        state_columns, assigned = state_layer_weights(gas,states,pressure,archived_layers)
        columns = AbstractVector{Float64}[inputs[gas].column .* weights for (_,weights) in state_columns]
        slots = [1+j for (j,_) in state_columns]
        input = add_unclaimed_columns!(columns,slots,reflector,gas,w,inputs[gas],assigned,archived_gases,nstates)
        return (; gas, input, columns, slots)
    end
    used = filter(g -> !isempty(g.columns),map(layer_columns,gases))
    # Gases whose tables share their nodes share one spectral stencil.
    shared(input) = (objectid(input.nodes),typeof(input.provider))
    stencils = Dict(shared(g.input) => layer_sum_stencil(g.input.provider,g.input.nodes,wavenumbers,absco_interpolation)
                    for g in unique(g -> shared(g.input),used))
    # Every column covers the gas's Met layers. Only the virtual O₂ column
    # (`add_virtual_layer!`) also covers the layer below the Met surface, so
    # zero padding gives every other column zero weight in that row; a single
    # state column stays a matrix.
    function weights(g)
        met = length(inputs[g.gas].column)
        all(c -> length(c) == met || length(c) == length(g.input.column),g.columns) ||
            throw(DimensionMismatch("every layer column of $(g.gas) needs its $met Met layers"))
        return stack_columns(Float64,g.columns)
    end
    entries = [layer_sum_gas(g.gas,g.input.provider,g.input,weights(g),g.slots,stencils[shared(g.input)],corner_workspace(scratch)) for g in used]
    return DeferredLayerSums(entries,length(abs_wl),nstates,met_layer_count(reflector),virtual_layer_count(reflector),
                             w.id,Int64(sounding_id),Int(frame),Int(footprint))
end

"""
    add_unclaimed_columns!(columns, slots, reflector, gas, window, input, assigned, archived_gases, nstates) -> input

Add the weighted columns of the layers of `gas` that no state claims
(`assigned`) and return the gas's layer inputs. Without a reflecting boundary
they form one column of the fixed optical depth (slot 1), unless the gas is
fitted as archived subcolumns. Under a fitted boundary (`ReflectorLayers`)
Met layer `k` of a fixed gas is a column of its own, weighted by its layer
column `N_k` (slot `1 + nstates + k`), so the device builds `τ_k = σ_k N_k`,
as `assemble_layer_depth` does on the host; the gas of a virtual layer adds
it as one more layer row (`add_virtual_layer!`).
"""
function add_unclaimed_columns!(columns,slots,::NoReflectorLayers,gas,w,input,assigned,archived_gases,nstates)
    if !(gas in archived_gases) && !all(assigned)
        push!(columns,input.column .* .!assigned)
        push!(slots,1)
    end
    return input
end
function add_unclaimed_columns!(columns,slots,r::ReflectorLayers,gas,w,input,assigned,archived_gases,nstates)
    # The recipe check (`validate_window`) admits only fixed gas profiles here.
    gas in w.fixed_gases || throw(ArgumentError("a fitted reflecting boundary currently requires fixed gas profiles"))
    n = length(input.column)
    n == r.met || throw(DimensionMismatch("every fixed gas needs the $(r.met) Met layers of the reflecting boundary"))
    # Column k is N_k on layer k and zero elsewhere: column k of diag(N), read in place.
    layers = Diagonal(input.column)
    for k in 1:n
        push!(columns,view(layers,:,k))
        push!(slots,1+nstates+k)
    end
    return add_virtual_layer!(columns,slots,r.virtual,gas,input,1+nstates+n)
end

"""
    add_virtual_layer!(columns, slots, layer, gas, input, last_slot) -> input

Append the virtual layer `layer` below the Met surface to the layer inputs of
its gas: one more layer at its spectroscopic pressure and temperature with
zero foreign broadener, whose column `N` feeds only its own slot
`last_slot + 1`. Every other column of the gas stops at the Met layers, so
the zero padding of `deferred_layer_sums` gives it zero weight there. Other
gases, and windows without a virtual layer (`nothing`), are unchanged.
"""
add_virtual_layer!(columns,slots,::Nothing,gas,input,last_slot) = input
function add_virtual_layer!(columns,slots,layer::EffectiveOxygenLayer,gas,input,last_slot)
    gas == layer.gas || return input
    push!(columns,[zeros(length(input.column)); layer.column_molec_cm2])
    push!(slots,last_slot+1)
    # The virtual layer uses dry O₂ spectroscopy even when the physical
    # layers interpolate O₂ at their measured wet broadener fractions.
    return (; input..., pressure=[input.pressure; layer.pressure_hpa], temperature=[input.temperature; layer.temperature_k],
              column=[input.column; layer.column_molec_cm2], broadener=[input.broadener; 0.0])
end

"""
    deferred_reflector(T, g, w, kind, pressure, virtual, samples) -> (layers, edges, curvature)

The reflecting-boundary layout of a deferred window: `NoReflectorLayers()`
without a reflector state (`kind === nothing`), or the `ReflectorLayers` of a
`ReflectorPressure` state, with the validated Met layer edges (hPa, before any
virtual layer edge) and the scene's layer curvature (absorption grid × layer),
built as `assemble_layer_depth` builds them on the host (`deferred_curvature`).
"""
deferred_reflector(::Type{T},g,w,::Nothing,pressure,virtual,samples) where T =
    NoReflectorLayers(), T[], zeros(T,samples,0)
function deferred_reflector(::Type{T},g,w,::ReflectorPressure,pressure,virtual,samples) where T
    isempty(w.fixed_gases) && throw(ArgumentError("reflector_pressure needs fixed gas layer optics"))
    edges = reflector_edges(T,g,pressure)
    met = length(pressure)
    curvature = deferred_curvature(T,g,w.fixed_gases,samples,met+virtual_layer_count(virtual),1:met)
    return ReflectorLayers(met,virtual), edges, curvature
end

"""
    ZeroLayerCurvature{T}(samples, layers)

A reflecting-layer curvature (absorption grid × layer) that is zero
everywhere, as for an input without `optical_depth_quadratic`
(`deferred_curvature`), read without storing the zeros. A batch of them
stays the backend's zero fill (`stacked_layers`); a sounding fitted alone receives the stored zeros
(`stored_curvature`, called by `resolve_layer_sums`).
"""
struct ZeroLayerCurvature{T} <: AbstractMatrix{T}
    samples::Int
    layers::Int
end
Base.size(c::ZeroLayerCurvature) = (c.samples,c.layers)
Base.@propagate_inbounds function Base.getindex(c::ZeroLayerCurvature{T},i::Int,k::Int) where T
    @boundscheck checkbounds(c,i,k)
    return zero(T)
end
positive_zeros(::ZeroLayerCurvature) = true
stored_curvature(curvature::AbstractMatrix) = curvature
stored_curvature(curvature::ZeroLayerCurvature{T}) where T = zeros(T,size(curvature))

"""
    deferred_curvature(T, g, gases, samples, layers, met) -> AbstractMatrix{T}

The layer curvature `c_k` of a deferred window: the scene's
`optical_depth_quadratic/<gas>` of each gas of `gases` that has one, added
to the Met layer columns `met` of `samples × layers` zeros
(`add_layer_curvature!`). An input type whose scenes never carry quadratic
optical depths returns a `ZeroLayerCurvature` instead (native OCO input, in
`ext/oco/windows.jl`). The curvature's type thus follows the input type, not
the scene, so it never splits the soundings of one input into separate
stacked fits (`stack_key`).
"""
function deferred_curvature(::Type{T},g,gases,samples,layers,met) where T
    curvature = zeros(T,samples,layers)
    foreach(gas -> add_layer_curvature!(curvature,g,gas,met),gases)
    return curvature
end

"""
The `reflector_layer_depth` of a deferred window: the deferred sums
themselves under a fitted boundary, whose reflector columns the batch
evaluates, otherwise the empty host matrix of a window without one. Only its
type is read (`stacked_reflector`, `resolved_reflector`); the columns are
evaluated from the window's `fixed` sums.
"""
deferred_reflector_depth(::NoReflectorLayers,sums,::Type{T},samples) where T = zeros(T,samples,0)
deferred_reflector_depth(::ReflectorLayers,sums,::Type{T},samples) where T = sums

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
`provider` to `depths` (samples × `layer_sum_columns` × soundings: the fixed
optical depth, one column per state, then any reflecting layers), padded to the longest absorption grid. `stencils` holds the batched device spectral stencil of every sounding,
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
    batched_layer_sums(sums, rows, T, backend) -> (; fixed, coefficients, reflector)

Fixed (`rows × soundings`), per-state (`rows × states × soundings`) and
reflecting-layer (`rows × layers × soundings`, the full depth `τ_k` of each
layer a fitted boundary cuts; no layers without one) optical depths of
windows that deferred their layer spectroscopy. Each sounding fills its own
leading samples; padding stays zero. A nonfinite optical depth fails as the
host assembly does.
"""
function batched_layer_sums(sums::AbstractVector{<:DeferredLayerSums},rows,::Type{T},backend) where T
    depths = batched_layer_sums_unchecked(sums,rows,T,backend)
    finite = host_array(vec(all(isfinite,depths;dims=(1,2))))
    k = findfirst(!,finite)
    isnothing(k) || throw(ArgumentError(nonfinite_layer_sums_message(sums[k],rows,T,backend)))
    return layer_sum_views(depths,first(sums).nstates)
end

# Read-only views of the batch storage, with wavelength contiguous.
layer_sum_views(depths,nstates) =
    (; fixed=view(depths,:,1,:), coefficients=view(depths,:,2:1+nstates,:), reflector=view(depths,:,2+nstates:size(depths,2),:))

function batched_layer_sums_unchecked(sums::AbstractVector{<:DeferredLayerSums},rows,::Type{T},backend) where T
    device = model_backend(to_backend(backend,T[]))
    all(s -> same_layout(s,first(sums)) && s.samples <= rows,sums) ||
        throw(DimensionMismatch("stacked layer sums need one state and layer layout and fitting grids"))
    # The kernels index the depth columns without bounds checks.
    all(s -> all(g -> all(in(1:layer_sum_columns(s)),g.slots),s.gases),sums) ||
        throw(DimensionMismatch("a layer sum column lies outside the fixed, state and reflecting-layer columns"))
    depths = KA.zeros(device,T,rows,layer_sum_columns(first(sums)),length(sums))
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
    return depths
end

"""Adaptor that frees every device array of a structure, such as a spectral stencil, through `Adapt`."""
struct FreeDeviceArrays end
Adapt.adapt_storage(::FreeDeviceArrays,x::AbstractArray) = (KA.unsafe_free!(x); x)

# Evaluate each gas of the failing sounding alone to name it.
function nonfinite_layer_sums_message(sums::DeferredLayerSums,rows,::Type{T},backend) where T
    failing = String[]
    for gas in sums.gases
        single = DeferredLayerSums([gas],sums.samples,sums.nstates,sums.met_layers,sums.virtual_layers,sums.window,
                                   sums.sounding_id,sums.frame,sums.footprint)
        all(isfinite,batched_layer_sums_unchecked([single],rows,T,backend)) || push!(failing,gas.gas)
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
# Reflecting layers follow the kept states.
function select_state_columns(sums::DeferredLayerSums,columns)
    function slot(s)
        s == 1 && return 1
        s > 1 + sums.nstates && return s - sums.nstates + length(columns)
        j = findfirst(==(s-1),columns)
        return isnothing(j) ? 0 : 1+j
    end
    gases = [select_layer_columns(gas,kept,map(slot,gas.slots[kept]))
             for (gas,kept) in ((gas,findall(s -> slot(s) != 0,gas.slots)) for gas in sums.gases) if !isempty(kept)]
    return DeferredLayerSums(gases,sums.samples,length(columns),sums.met_layers,sums.virtual_layers,sums.window,
                             sums.sounding_id,sums.frame,sums.footprint)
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
    (; fixed, coefficients, reflector) = batched_layer_sums([sums],sums.samples,eltype(w.λ),backend)
    host_fixed = vec(host_array(fixed))
    layers = resolved_reflector(w.reflector_layer_depth,reflector)
    resolved = (; w..., fixed=host_fixed, coefficients=host_array(coefficients)[:,:,1], reflector_layer_depth=layers,
                  reflector_layer_curvature=stored_curvature(w.reflector_layer_curvature),
                  surface_optical_depth=resolved_surface(get(w,:surface_optical_depth,nothing),host_fixed,layers))
    hasproperty(w,:potassium_template) || return resolved
    return (; resolved..., potassium_template=resolve_layer_sums(w.potassium_template,backend))
end

# A window without a reflecting boundary keeps its empty host matrix.
resolved_reflector(depth::AbstractMatrix,reflector) = depth
resolved_reflector(::DeferredLayerSums,reflector) = host_array(reflector)[:,:,1]
resolved_surface(surface,fixed,layers) = surface
resolved_surface(surface::DeferredSurfaceColumn,fixed,layers) = surface_column(fixed,layers,1:surface.met_layers)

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

"""
    virtual_layer_sums(depth) -> DeferredLayerSums or nothing

The virtual layers below the Met surface of a deferred window's sums
(`w.fixed`), as the per-state columns of sums of their own
(virtual layer `k` in column `1 + k`), so that they can be evaluated before
the stacked design; `nothing` for host layers or a window without them.
"""
virtual_layer_sums(depth) = nothing
function virtual_layer_sums(sums::DeferredLayerSums)
    iszero(sums.virtual_layers) && return nothing
    first_virtual = 2 + sums.nstates + sums.met_layers
    gases = [select_layer_columns(gas,kept,gas.slots[kept] .- (first_virtual-2))
             for (gas,kept) in ((gas,findall(>=(first_virtual),gas.slots)) for gas in sums.gases) if !isempty(kept)]
    isempty(gases) && return nothing
    return DeferredLayerSums(gases,sums.samples,sums.virtual_layers,0,0,sums.window,sums.sounding_id,sums.frame,sums.footprint)
end

"""
    each_virtual_layer_sums(f, scene)

Call `f(sums, T)` with the `virtual_layer_sums` of every window of `scene`
that holds virtual layers, `T` being the window's working precision. The
windows are visited through their tuple types, as `deferred_layer_windows`
visits them, so a scene without virtual layers costs no allocation.
"""
each_virtual_layer_sums(f,scene::SpectralScene) = foreach(group -> foreach(w -> each_virtual_layer_sums(f,w),group),scene.groups)
each_virtual_layer_sums(f,scene::SpectralScene{<:PreparedWindowGroups}) = each_virtual_layer_sums(f,scene.groups.windows)
each_virtual_layer_sums(f,::Tuple{}) = nothing
each_virtual_layer_sums(f,t::Tuple) = (each_virtual_layer_sums(f,first(t)); each_virtual_layer_sums(f,Base.tail(t)))
function each_virtual_layer_sums(f,w::NamedTuple)
    # `w.fixed` holds the window's current sums, after any state selection.
    virtual = virtual_layer_sums(w.fixed)
    isnothing(virtual) || f(virtual,eltype(w.λ))
    return nothing
end

"""
    negative_virtual_layers(scenes, backend) -> BitVector

Whether each scene holds a deferred virtual reflector layer that is negative
anywhere on its absorption grid. The virtual layers of all scenes are
evaluated together, with the same batched device sums as the stacked design
that later fits them, and only a flag per scene returns to the host.
"""
function negative_virtual_layers(scenes,backend)
    negative = falses(length(scenes))
    owners, sums, precisions = Int[], DeferredLayerSums[], DataType[]
    for (s,scene) in pairs(scenes)
        each_virtual_layer_sums(scene) do virtual, T
            push!(owners,s); push!(sums,virtual); push!(precisions,T)
        end
    end
    for T in unique(precisions)
        same = findall(==(T),precisions)
        (; coefficients) = batched_layer_sums(sums[same],maximum(k -> sums[k].samples,same),T,backend)
        below = host_array(vec(any(<(zero(T)),coefficients;dims=(1,2))))
        foreach((s,b) -> negative[s] |= b,owners[same],below)
    end
    return negative
end

"""
    screen_deferred_scenes(scenes, backend) -> scenes

Reject every scene whose deferred effective O₂ slab is negative anywhere, as
`checked_oxygen_slab` rejects it during host preparation
(`NEGATIVE_EFFECTIVE_OXYGEN`). Deferred windows evaluate the slab on the
device, so the check runs when a batch of prepared scenes is formed, before
any of them is fitted. Scenes without deferred virtual layers are returned
unchanged.
"""
function screen_deferred_scenes(scenes,backend)
    negative = negative_virtual_layers(scenes,backend)
    any(negative) || return scenes
    reject(scene) = SpectralScene((),scene.frame,scene.footprint,scene.sounding_id,scene.quality_flag,
                                  NEGATIVE_EFFECTIVE_OXYGEN.reason,scene.is_fire)
    return SpectralScene[bad ? reject(scene) : scene for (scene,bad) in zip(scenes,negative)]
end
