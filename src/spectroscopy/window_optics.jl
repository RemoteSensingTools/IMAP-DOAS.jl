# The layers of a window (`prepare_window_optics`): fixed-gas background, the layers or
# profile modes each fitted gas state scales, and archived OCO subcolumns.

# An edge belongs to the interval immediately above it in the column.
function profile_mode_weight(mode::ProfileMode, pressure)
    row = searchsortedfirst(mode.basis.pressure_edges_hpa,pressure)-1
    vectors = mode.basis.vectors
    return 1 <= row <= size(vectors,1) ? vectors[row,mode.index] : 0.0
end

function archived_oco_pressure(g,species,pressure)
    full_levels = scene_vector(Float64,optional(g,:oco_full_level_pressure_hpa,pressure))
    length(full_levels)==length(pressure) && !isempty(full_levels) &&
        all(p -> isfinite(p) && p > 0,full_levels) ||
        throw(ArgumentError("archived OCO subcolumns need one positive full-level pressure per layer"))
    species == "H2O" || return full_levels, maximum(full_levels)
    haskey(g,"prior_vmr/H2O") || throw(ArgumentError("archived OCO water subcolumns need prior_vmr/H2O in dry-air mole fraction"))
    vmr = prepared_vmr(g,"H2O")
    length(vmr)==length(full_levels) && all(x -> isfinite(x) && x >= 0,vmr) ||
        throw(ArgumentError("archived OCO water subcolumns need one finite nonnegative VMR per layer"))
    effective_pressure = full_levels .* (1 .+ ARCHIVE_H2O_SELF_BROADENING_EXCESS .* vmr)
    return effective_pressure, effective_pressure[argmax(full_levels)]
end

function archived_oco_layers(kind::ArchivedOCOSubcolumn,pressure,bottom)
    lo, hi = kind.fractions .* bottom
    return (lo .<= pressure) .& (pressure .<= hi)
end

profile_state_weight(state::State{ProfileMode},p) = profile_mode_weight(state.kind,p)
profile_state_weight(state,p) = first(state.pressure_hpa) < p <= last(state.pressure_hpa)

function pressure_mask(pressure,lower,upper)
    selected = falses(length(pressure))
    for k in eachindex(pressure)
        selected[k] = lower < pressure[k] <= upper
    end
    return selected
end


# Built-in cross-section lookups return a fresh matrix per call. Inputs
# supplied by other providers may be shared with the caller or transport.
depth_matrix(::Type{T}, provider, depth) where T = Matrix{T}(depth)
depth_matrix(::Type{T}, ::BuiltInCrossSectionModel, depth::Matrix{T}) where T = depth

# Accumulate vertical optical depth in layer order without copying a wavelength-by-layer slice.
function sum_layer_depth!(destination,depth,selected)
    fill!(destination,zero(eltype(destination)))
    for k in eachindex(selected)
        selected[k] || continue
        @views destination .+= depth[:,k]
    end
    return destination
end

"""Layer weights of a state: a 0/1 layer mask or profile-mode weights."""
const LayerWeights = Union{BitVector,Vector{Float64}}

"""
    state_layer_weights(gas, states, pressure, archived_layers) -> (columns, assigned)

Layer weights of each state of `gas`, shared by the host assembly and the
batched device sums: `columns` holds `(j, weights)` for state `j`, a 0/1 layer
mask for states that claim layers and the profile-mode weights for modes, and
`assigned` marks the claimed layers. Unclaimed layers form the fixed optical
depth. Modes perturb the reference, so their layers stay in the fixed depth.
"""
function state_layer_weights(gas,states,pressure,archived_layers)
    columns = Tuple{Int,LayerWeights}[]
    assigned = falses(length(pressure))
    for (j,s) in pairs(states)
        s.species == gas || continue
        weights = layer_weights(s.kind,s,pressure,archived_layers)
        claim_layers!(assigned,s,weights)
        push!(columns,(j,weights))
    end
    return columns, assigned
end
layer_weights(kind::ProfileMode,s,pressure,archived_layers) = [profile_mode_weight(kind,p) for p in pressure]
layer_weights(::ArchivedOCOSubcolumn,s,pressure,archived_layers) = archived_layers[s.id]
layer_weights(::StateKind,s,pressure,archived_layers) = pressure_mask(pressure,s.pressure_hpa...)
claim_layers!(assigned,s,weights::AbstractVector{<:Real}) = assigned
function claim_layers!(assigned,s,mask::AbstractVector{Bool})
    any(mask) || throw(ArgumentError("state $(s.id) contains no pressure layers"))
    return assigned .|= mask
end

# One state's optical depth from host layers: a masked sum in layer order, or
# the profile-mode weights.
add_layer_column!(destination,depth,mask::AbstractVector{Bool},s) = sum_layer_depth!(destination,depth,mask)
function add_layer_column!(destination,depth,weights::AbstractVector{<:Real},s)
    mul!(destination,depth,convert(Vector{eltype(destination)},weights))
    all(isfinite,destination) ||
        throw(ArgumentError("profile mode $(s.id) has nonfinite optical depth in $(eltype(destination)) precision"))
    return destination
end

"""
    reflector_edges(T, g, pressure) -> Vector{T}

Pressure edges (hPa) of the Met layers that a fitted reflecting boundary cuts:
the scene's `pressure_edges_hpa`, one more than the layer pressures `pressure`
and strictly increasing, in precision `T`.
"""
function reflector_edges(::Type{T},g,pressure) where T
    raw_edges = scene_vector(T,sample(g,:pressure_edges_hpa))
    length(raw_edges)==length(pressure)+1 && all(diff(raw_edges).>0) ||
        throw(ArgumentError("pressure_edges_hpa must bracket each layer in increasing order"))
    return raw_edges
end

"""
    add_layer_curvature!(curvature, g, gas, layers)

Add the scene's `optical_depth_quadratic/<gas>` (absorption grid × Met layer),
when present, to the columns `layers` of the reflecting-layer curvature `c_k`
(see `add_optical_depth` for `PressureTerm`).
"""
function add_layer_curvature!(curvature,g,gas,layers)
    if haskey(g,"optical_depth_quadratic/$gas")
        view(curvature,:,layers) .+= sample(g,"optical_depth_quadratic/$gas")
    end
    return curvature
end

# Fixed, per-state and reflecting-boundary optical depths from host layer optics.
# The reflecting-boundary arrays hold `virtual_layers` zero columns after the
# Met layers, which the caller fills (`virtual_reflector_layers`).
function assemble_layer_depth(::Type{T},g,w,states,gases,τ,subcolumns,archived_layers,archived_gases,pressure,abs_wl,pstate;
                              virtual_layers=0) where T
    fixed = zeros(T,length(abs_wl))
    coefficients = zeros(T,length(abs_wl),length(states))
    reflector_layer_depth = zeros(T,length(abs_wl),0)
    reflector_layer_curvature = similar(reflector_layer_depth)
    reflector_edges_hpa = T[]
    for gas in gases
        if subcolumns !== nothing && haskey(subcolumns,gas)
            columns = findall(s -> s.species == gas,states)
            coefficients[:,columns] .= subcolumns[gas]
            continue
        end
        state_columns, assigned = state_layer_weights(gas,states,pressure,archived_layers)
        for (j,weights) in state_columns
            add_layer_column!(Base.view(coefficients,:,j),τ[gas],weights,states[j])
        end
        if !isnothing(pstate) && gas in w.fixed_gases
            raw_edges = reflector_edges(T,g,pressure)
            if isempty(reflector_edges_hpa)
                reflector_edges_hpa = raw_edges
                reflector_layer_depth = zeros(T,size(τ[gas],1),size(τ[gas],2)+virtual_layers)
                reflector_layer_curvature = zeros(T,size(reflector_layer_depth))
            end
            # Every fixed gas must have the Met layers of the first.
            met_layers = 1:size(reflector_layer_depth,2)-virtual_layers
            view(reflector_layer_depth,:,met_layers) .+= τ[gas]
            add_layer_curvature!(reflector_layer_curvature,g,gas,met_layers)
        elseif !(gas in archived_gases)
            fixed .+= sum_layer_depth!(similar(fixed),τ[gas],.!assigned)
        end
    end
    !isnothing(pstate) && isempty(reflector_edges_hpa) && throw(ArgumentError("reflector_pressure needs fixed gas layer optics"))
    return fixed,coefficients,reflector_layer_depth,reflector_layer_curvature,reflector_edges_hpa
end

"""
    prepare_window_optics(T, observation, window, states, sources, wavelength_nm, pressure_hpa, nsounding)

Prepare vertical layer optical depths on the telluric rest-frame grid.
The result carries fixed-gas layers and the pressure masks of fitted gas
subcolumns. For eligible CUDA batches, it carries the inputs for layer sums
that the device evaluates when the window design is assembled. All depths
are dimensionless and exclude incident and viewing air masses.
"""
function prepare_window_optics(::Type{T},g,w,states,sources,abs_wl,pressure,b) where T
    measure = sources.measure
    # Store only optical depths actually used by this window.
    gas_states = filter(s->s.kind isa GasProfileState,states)
    gases = unique(vcat(w.fixed_gases,[s.species for s in gas_states]))
    τ = Dict{String,Matrix{T}}()
    archived_layers = Dict{String,BitVector}()
    archived_gases = Set(s.species for s in gas_states if s.kind isa ArchivedOCOSubcolumn)
    layer_optics = get(sources,:layer_optics,FullLayerOptics())
    subcolumns = supports_absco_subcolumns(layer_optics,sources.backend,T,sources.radiative_transfer,w,g,states) ?
                 Dict{String,Matrix{T}}() : nothing
    # Deferred windows validate their layer inputs here; the batch evaluates them.
    deferred = !isempty(gases) && defers_layer_sums(layer_optics,sources.backend,T,sources.radiative_transfer,states,b) &&
        all(gas -> batched_layer_provider(layer_optics,window_provider(sources,g,gas,abs_wl,w.id)),gases)
    inputs = Dict{String,Any}()
    for gas in gases
        binding = window_spectroscopy(g,sources,gas)
        provider = window_provider(sources,g,gas,abs_wl,w.id)
        nodes = spectral_nodes(sources,provider)
        if gas in archived_gases
            lookup,bottom = archived_oco_pressure(g,gas,pressure)
            for state in gas_states
                state.species == gas || continue
                chosen = archived_oco_layers(state.kind,lookup,bottom)
                if !any(chosen)
                    quantity(g,:native_band,0) != 0 && throw(InvalidSounding(:empty_oco_subcolumn))
                    throw(ArgumentError("state $(state.id) contains no OCO pressure layers"))
                end
                archived_layers[state.id] = chosen
            end
            if subcolumns !== nothing
                if uses_absco_subcolumns(binding,provider)
                    masks = (archived_layers[s.id] for s in gas_states if s.species == gas)
                    depth = measure(() -> archived_absco_subcolumns(provider,g,gas,abs_wl,lookup,masks,nodes,
                                                                    sources.absco_interpolation),
                        :gpu_subcolumn_spectroscopy)
                    all(isfinite,depth) || throw(ArgumentError("invalid optical_depth/$gas in $(w.id)"))
                    subcolumns[gas] = depth
                    continue
                end
            end
            if deferred
                inputs[gas] = layer_sum_inputs(provider,g,gas,abs_wl,lookup,true,nodes)
                continue
            end
            τ[gas] = measure(() -> window_layer_depth(T,sources.backend,provider,g,gas,abs_wl,lookup,true,
                                                      sources.absco_interpolation,nodes), :layer_spectroscopy)
        else
            if deferred
                inputs[gas] = layer_sum_inputs(provider,g,gas,abs_wl,pressure,false,nodes)
                continue
            end
            τ[gas] = measure(() -> window_layer_depth(T,sources.backend,provider,g,gas,abs_wl,pressure,false,
                                                      sources.absco_interpolation,nodes), :layer_spectroscopy)
        end
        size(τ[gas])==(length(abs_wl),length(pressure)) && all(isfinite,τ[gas]) ||
            throw(ArgumentError("invalid optical_depth/$gas in $(w.id)"))
    end
    return (;gases,τ,archived_layers,archived_gases,subcolumns,deferred,inputs)
end
