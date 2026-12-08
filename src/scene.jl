"""
Prepared window groups and their frame and footprint. Group membership is fixed
by shared retrieval states during preparation. Detector responses remain editable.
"""
struct SpectralScene{G}
    groups::G
    frame::Int
    footprint::Int
    sounding_id::Int64
    quality_flag::UInt64
    status::Symbol
    is_fire::Bool
end

SpectralScene(groups,frame,footprint,id,flag,status) = SpectralScene(groups,frame,footprint,id,flag,status,false)

# Shared states fix the window groups at preparation. The tuple retains the
# concrete instrument, fit space and state layout of every group.
struct PreparedWindowGroups{E,G<:Tuple,Screened,T} <: AbstractVector{E}
    windows::G
end
function PreparedWindowGroups(groups::AbstractVector, ::Type{T}=Nothing) where T
    windows = Tuple(groups)
    screened = any(g -> any(w -> hasproperty(w,:potassium_template),g),windows)
    E = Union{map(typeof,windows)...}
    return PreparedWindowGroups{E,typeof(windows),screened,T}(windows)
end
Base.size(groups::PreparedWindowGroups) = (length(groups.windows),)
Base.getindex(groups::PreparedWindowGroups,i::Int) = groups.windows[i]
Base.IndexStyle(::Type{<:PreparedWindowGroups}) = IndexLinear()

"""A single native observation lacks usable physical inputs."""
struct InvalidSounding <: Exception
    reason::Symbol
end

SpectralScene(groups,frame,footprint) = SpectralScene(groups,frame,footprint,Int64(0),UInt64(0),:ready)

"""Construct wavelength-by-layer vertical optical depth from spectroscopy and columns."""
function optical_depth end
"""Construct a detector-by-fine-grid quadrature matrix from an instrument operator."""
function response_matrix end
to_backend(::CPU, a) = a
function to_backend(::NVIDIA, a)
    throw(ArgumentError("load CUDA in the active Julia environment to select backend=cuda"))
end

function sample(g::Union{Group,File},key)
    node = g[key]
    try
        node isa Dataset || throw(ArgumentError("$key must be a dataset"))
        read(node)
    finally
        close(node)
    end
end
sample(g::AbstractDict,key) = g[key]
sample(g,key::Symbol) = sample(g,String(key))
sample(g::AbstractDict,key::Symbol) = sample(g,String(key))
sample(g::Union{Group,File},key::Symbol) = sample(g,String(key))
has_sample(g,key::Symbol) = haskey(g,String(key))
has_prepared_vmr(g,gas) = haskey(g,"prior_vmr/$gas")
optional(g,key::Symbol,default) = optional(g,String(key),default)
quantity(g,key::Symbol,default) = quantity(g,String(key),default)

function subgroup(g,key)
    node = g[key]
    if !(node isa Union{AbstractDict,Group})
        g isa Union{Group,File} && close(node)
        throw(ArgumentError("$key must be a group"))
    end
    return node
end

function with_subgroup(f,g::Union{Group,File},key)
    group = subgroup(g,key)
    try
        return f(group)
    finally
        close(group)
    end
end
optional(g,k,default) = haskey(g,k) ? sample(g,k) : default
function quantity(g,k,default)
    haskey(g,k) && return sample(g,k)
    g isa AbstractDict && return default
    attrs = attributes(g)
    haskey(attrs,k) ? read(attrs,k) : default
end
function is_archived_oco_atmosphere(g)
    atmosphere = quantity(g,:oco_atmosphere,nothing)
    return atmosphere isa AbstractString && atmosphere == "oco_v42_4"
end
# File fields are dynamically typed. Establish the host array's shape and
# element type here so layer, detector and Doppler calculations specialize.
scene_vector(::Type{T}, x) where T = Vector{T}(vec(x))::Vector{T}
scene_vector(::Type{T}, x::Number) where T = T[x]
scene_matrix(::Type{T}, x) where T = convert(Matrix{T}, x)::Matrix{T}

function grid(g,k; min_length=2)
    return checked_grid(Vector{Float64}(sample(g,k))::Vector{Float64},k,min_length)
end

function checked_grid(v::Vector{Float64},k,min_length)
    length(v)>=min_length && all(isfinite,v) && all(diff(v).>0) || throw(ArgumentError("$k must increase strictly"))
    return v
end

function check_response_normalization(a)
    all(isapprox.(vec(sum(a;dims=2)),1;atol=2e-4)) ||
        throw(ArgumentError("instrument response does not preserve a constant spectrum"))
    return a
end

# Validate each native footprint's unit response once.
struct NormalizedILS{M<:AbstractMatrix}
    matrix::M
    NormalizedILS(matrix::M) where {M<:AbstractMatrix} = new{M}(check_response_normalization(matrix))
end

# This response and its backend operator are read-only during a streaming run.
# The scene and design continue to own their sounding-specific arrays.
struct CachedNativeResponse{M<:AbstractMatrix,O}
    matrix::M
    operator::O
end

response_input(g) = g["response"]

# Prepared files store an ILS as a dense dataset or a group of CSC arrays.
function response(g::Union{Group,File},n,m,::Type{T}) where T
    node = g["response"]
    try
        node isa Group && return sparse_response(node,n,m,T)
        node isa Dataset || throw(ArgumentError("response must be a dataset or CSC group"))
        size(node)==(n,m) || throw(DimensionMismatch("response must be detector × wavelength"))
        return check_response_normalization(scene_matrix(T,read(node)))
    finally
        close(node)
    end
end

function sparse_response(r,n,m,::Type{T}) where T
    colptr = scene_vector(Int,sample(r,"colptr"))
    rows = scene_vector(Int,sample(r,"rowval"))
    vals = scene_vector(T,sample(r,"nzval"))
    length(colptr)==m+1 && first(colptr)==1 && last(colptr)==length(rows)+1 &&
        issorted(colptr) && length(rows)==length(vals) && all(i->1<=i<=n,rows) ||
        throw(ArgumentError("invalid CSC instrument response"))
    return check_response_normalization(SparseMatrixCSC(n,m,colptr,rows,vals))
end

function response(g,n,m,::Type{T}) where T
    r = response_input(g)
    if r isa Union{NormalizedILS,CachedNativeResponse}
        size(r.matrix)==(n,m) || throw(DimensionMismatch("response must be detector × wavelength"))
        return eltype(r.matrix) === T ? copy(r.matrix) : T.(r.matrix)
    elseif r isa Union{Group,AbstractDict}
        return sparse_response(r,n,m,T)
    end
    a = T.(sample(g,:response))
    size(a)==(n,m) || throw(DimensionMismatch("response must be detector × wavelength"))
    return check_response_normalization(a)
end
function bycolumn(x, n, ::Type{T}) where T
    ndims(x) in (1,2) && size(x,1)==n || throw(DimensionMismatch("spectra must be detector × sounding"))
    size(x,2)>0 || throw(ArgumentError("expected at least one observation"))
    return scene_matrix(T, reshape(x,n,size(x,2)))
end
function per_sounding(v, n, ::Type{T}) where T
    x = v isa Number ? fill(convert(T,v)::T,n) : scene_vector(T,v)
    length(x)==n || throw(DimensionMismatch("expected $n geometry values"))
    all(isfinite,x) || throw(ArgumentError("nonfinite sounding geometry"))
    return x
end

# Direct sunlight traverses only the incident leg of the same Beer–Lambert path.
view_airmass(::ReflectedSun, g, b, T) = per_sounding(quantity(g,:viewing_airmass, 1), b, T)
function view_airmass(::DirectSun, g, b, T)
    view = per_sounding(quantity(g,:viewing_airmass, 0), b, T)
    all(iszero, view) || throw(ArgumentError("direct_sun requires zero viewing air mass"))
    return view
end

"""Rounding allowance, in units of eps of the support bounds, of `check_spectral_support`."""
const SPECTRAL_SUPPORT_ULPS = 16

"""
    check_spectral_support(grid, required, name; fixed=true, reach=(0, 0))

Require `grid` to span the `required` wavelength interval and, beyond it,
`reach = (left, right)` further nodes that an interpolation scheme reads for
samples at the interval ends (`stencil_reach`), so no sample uses held end values.
"""
function check_spectral_support(grid, required, name; fixed=true, reach=(0,0))
    lo,hi = required
    tol = SPECTRAL_SUPPORT_ULPS*eps(maximum(abs,required))
    label = fixed ? "fixed detector $name grid" : "$name grid"
    first(grid) <= lo + tol && last(grid) >= hi - tol || throw(ArgumentError(
        "$label $(extrema(grid)) must span $lo to $hi nm for ILS, wavelength calibration and Doppler"))
    # The bracket of `lo` reads `left` nodes below it; that of `hi` reads `right - 1` above its upper node.
    left, right = reach
    searchsortedlast(grid,lo+tol) > left && searchsortedfirst(grid,hi-tol) + right - 1 <= length(grid) ||
        throw(ArgumentError("$label needs $left nodes below $lo nm and $(right-1) beyond $hi nm for the spectral interpolation"))
    return nothing
end

"""
Smallest node spacing of an interpolation grid relative to its mean spacing.
Bessel tangents divide node differences by the spacing, so near-duplicate
nodes would amplify rounding of the node values into the interpolant.
"""
const MIN_RELATIVE_NODE_SPACING = 1e-3

"""Centered interpolation grid `c`, checked to increase with no near-duplicate nodes in its precision."""
function checked_interpolation_grid(c,name)
    all(i -> c[i-1] < c[i],2:length(c)) || throw(ArgumentError("$name must increase strictly in $(eltype(c)) precision"))
    length(c) > 1 || return c
    mean_spacing = (last(c)-first(c))/(length(c)-1)
    minimum(diff(c)) >= MIN_RELATIVE_NODE_SPACING*mean_spacing ||
        throw(ArgumentError("$name has near-duplicate nodes, closer than $MIN_RELATIVE_NODE_SPACING of its mean spacing"))
    return c
end

# Emission shape nodes and values: a typed table keeps its own grid, a flat
# shape is one on the fine grid, and file-backed scenes read `sif_shape`.
# `shape_samples` returns them as supplied (typed tables in Float64, scene
# files in their stored precision); `emission_table` in the working precision.
shape_samples(shape::TabulatedShape,λ,g) = shape.wavelength_nm,shape.values
shape_samples(::FlatShape,λ,g) = λ,ones(length(λ))
shape_samples(::Nothing,λ,g) = λ,optional(g,:sif_shape,ones(length(λ)))
emission_table(samples,::Type{T}) where T = first(samples),scene_vector(T,last(samples))
tabulated_shape(shape) = false
tabulated_shape(::TabulatedShape) = true

"""
    check_shape_normalization(plane, wavelength_nm, values, window, scheme)

The one SIF-shape normalization rule for typed tables and scene-file samples:
interpolated with `scheme`, the template equals one at `window.reference_nm`,
so the fitted amplitude is the SIF at the reporting wavelength. A constant
unit template satisfies it everywhere; windows without emission skip it.
The samples are checked as supplied, so the tolerance follows their stored
precision rather than the working precision.
"""
check_shape_normalization(::NoEmission,wavelength_nm,values,window,scheme) = nothing
function check_shape_normalization(plane,wavelength_nm,values,window,scheme)
    all(isone,values) && return nothing
    rtol = max(SIF_SHAPE_NORMALIZATION_RTOL,SIF_SHAPE_NORMALIZATION_ULPS*eps(float(eltype(values))))
    first(wavelength_nm) <= window.reference_nm <= last(wavelength_nm) || throw(ArgumentError(
        "$(window.id) SIF shape samples do not cover reference_nm = $(window.reference_nm); a non-flat shape " *
        "normalized outside the fine grid needs a typed TabulatedShape"))
    value = shape_at(wavelength_nm,Vector{Float64}(vec(values)),window.reference_nm,scheme)
    isapprox(value,1;rtol) || throw(ArgumentError(
        "$(window.id) SIF shape is $value at reference_nm = $(window.reference_nm) under $(interpolation_name(scheme)) " *
        "interpolation; it must be normalized to one there"))
    return nothing
end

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
    effective_pressure = full_levels .* (1 .+ 4 .* vmr)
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

check_line_sampling(::Nothing, λ, detector, telluric, window, states, priors, T) = nothing
function check_line_sampling(line::PotassiumLine, λ, detector, telluric, window, states, priors, T)
    lo, hi = detector_calibration_bounds_nm(λ,window,states,s->priors[s.id].upper,T)
    width_state = findfirst(s -> s.kind isa PotassiumWidth,states)
    min_lorentz = isnothing(width_state) ? line.lorentz_hwhm_nm : states[width_state].lower * 0.001
    for factor in telluric
        center = line.center_nm * factor
        first(detector) <= center-hi <= center-lo <= last(detector) ||
            throw(ArgumentError("no detector coverage at the shifted potassium line over the allowed Doppler and calibration range"))
        first_cell = clamp(searchsortedlast(λ,center-hi),1,length(λ)-1)
        last_cell = clamp(searchsortedlast(λ,center-lo),first_cell,length(λ)-1)
        max_spacing = max(line.gaussian_hwhm_nm,min_lorentz) * factor + 4eps(center)
        all(k -> λ[k+1]-λ[k] <= max_spacing,first_cell:last_cell) ||
            throw(ArgumentError("use a finer spectral grid to resolve the potassium line profile"))
    end
end

function spike_weights!(noise, y, g, w, d, selected, pixel, flags, footprint, is_fire)
    available = has_sample(g,:spike_eof_score)
    policy = w.spike_eof
    !available && isnothing(policy) && return nothing
    isempty(pixel) && throw(ArgumentError("SpikeEOF diagnostics require detector_pixel"))
    n,b = size(noise)
    # Scores, nominal sigmas and hard eligibility are all on the uncut detector grid.
    function channels(values,key,FT)
        x = bycolumn(values,length(d),FT)[selected,:]
        size(x) == (n,b) || throw(DimensionMismatch("$key must match radiance"))
        return x
    end
    score = available ? channels(sample(g,:spike_eof_score),:spike_eof_score,Float64) : fill(NaN,n,b)
    has_nominal = has_sample(g,:noise_sigma_nominal)
    has_usable = has_sample(g,:detector_usable)
    if available && !isnothing(policy) && !(has_nominal && has_usable)
        throw(ArgumentError("SpikeEOF reweighting requires noise_sigma_nominal and detector_usable"))
    end
    nominal = has_nominal ? channels(sample(g,:noise_sigma_nominal),:noise_sigma_nominal,eltype(noise)) : fill(eltype(noise)(NaN),n,b)
    usable = has_usable ? channels(sample(g,:detector_usable),:detector_usable,Bool) : isfinite.(noise) .& (noise .> 0)
    protected = falses(n)
    if !isnothing(policy) && (!policy.fire_only || is_fire)
        ids = get(policy.pixels,footprint) do
            get(policy.pixels,0,())
        end
        issubset(ids,pixel) || throw(ArgumentError("protected pixels for $(w.id) are outside its selected detector IDs"))
        protected .= in.(pixel,Ref(ids))
    end
    triggered = isfinite.(score) .& (score .> 6)
    inflated = falses(n,b)
    retained = falses(n,b)
    for j in 1:b, i in 1:n
        safe = usable[i,j] && isfinite(y[i,j]) && y[i,j] > 0 &&
               isfinite(noise[i,j]) && noise[i,j] > 0 && isfinite(nominal[i,j]) && nominal[i,j] > 0
        if available && !isnothing(policy) && !safe
            noise[i,j] = Inf
        elseif triggered[i,j] && safe
            large = nominal[i,j] * 1e6
            if !isnothing(policy)
                if protected[i] && (isempty(flags) || iszero(flags[i]))
                    # Only reverse the known SpikeEOF inflation. Preserve independently inflated weights.
                    if isapprox(noise[i,j],large;rtol=1e-5)
                        noise[i,j] = nominal[i,j]
                    end
                else
                    noise[i,j] = max(noise[i,j],large)
                end
            end
            inflated[i,j] = noise[i,j] >= large*(1-1e-5)
            retained[i,j] = protected[i] && (isempty(flags) || iszero(flags[i])) &&
                isapprox(noise[i,j],nominal[i,j];rtol=1e-5)
        end
    end
    return (; score, nominal, usable, protected, triggered, inflated, retained, available)
end

prepare_window_transport(model::NonScattering, raw, window, context) = model
prepare_window_transport(model, raw, window, context) =
    PreparedTransport(model,prepare_transport(model,raw,window,context))

# Built-in cross-section lookups return a fresh matrix per call. Inputs
# supplied by other providers may be shared with the caller or transport.
depth_matrix(::Type{T}, provider, depth) where T = Matrix{T}(depth)
depth_matrix(::Type{T}, ::Union{AA.AbscoLUT,AA.InterpolationModel,AA.LineByLineModel},
             depth::Matrix{T}) where T = depth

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

# Fixed, per-state and reflecting-boundary optical depths from host layer optics.
function assemble_layer_depth(::Type{T},g,w,states,gases,τ,subcolumns,archived_layers,archived_gases,pressure,abs_wl,pstate) where T
    fixed = zeros(T,length(abs_wl))
    coefficients = zeros(T,length(abs_wl),length(states))
    pressure_depth = zeros(T,length(abs_wl),0)
    curvature = similar(pressure_depth)
    edges = T[]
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
            raw_edges = scene_vector(T,sample(g,:pressure_edges_hpa))
            length(raw_edges)==length(pressure)+1 && all(diff(raw_edges).>0) ||
                throw(ArgumentError("pressure_edges_hpa must bracket each layer in increasing order"))
            if isempty(edges)
                edges = raw_edges
                pressure_depth = zeros(T,size(τ[gas]))
                curvature = zeros(T,size(τ[gas]))
            end
            pressure_depth .+= τ[gas]
            if haskey(g,"optical_depth_quadratic/$gas")
                curvature .+= sample(g,"optical_depth_quadratic/$gas")
            end
        elseif !(gas in archived_gases)
            fixed .+= sum_layer_depth!(similar(fixed),τ[gas],.!assigned)
        end
    end
    !isnothing(pstate) && isempty(edges) && throw(ArgumentError("reflector_pressure needs fixed gas layer optics"))
    return fixed,coefficients,pressure_depth,curvature,edges
end

function read_window(g,w,states,::Type{T},sources; frame=0, footprint=0, sounding_id=0, is_fire=false) where T
    λ = grid(g,:wavelength_nm)
    marker = quantity(g,:fixed_detector_pixels,false)
    marker isa Integer && marker in (0,1) || throw(ArgumentError("fixed_detector_pixels must be Boolean or 0/1"))
    d = grid(g,:detector_nm; min_length=Bool(marker) ? 1 : 2)
    mapped = optional(g,:detector_pixel,nothing)
    Bool(marker) && isnothing(mapped) && throw(ArgumentError("fixed detector selection requires detector_pixel"))
    if Bool(marker) || (w.fit_space isa LogRadianceSpace && !isnothing(mapped))
        mapped isa AbstractVector{<:Integer} && length(mapped) == length(d) &&
            first(mapped) > 0 && all(i -> mapped[i-1] < mapped[i],2:length(mapped)) ||
            throw(ArgumentError("$(w.id) detector_pixel must be positive and strictly increasing, one ID per detector"))
    end
    sel = if Bool(marker)
        first(d) <= w.range_nm[2] && w.range_nm[1] <= last(d) ||
            throw(ArgumentError("fixed pixels for $(w.id) do not overlap the nominal wavelength interval"))
        first(λ) <= first(d) && last(d) <= last(λ) ||
            throw(ArgumentError("fine wavelength grid does not cover fixed detector centers"))
        if w.instrument isa MeasuredResponse && has_sample(g,:ils_delta_nm)
            delta = sample(g,:ils_delta_nm)
            size(delta,2) == length(d) || throw(DimensionMismatch("ILS offsets must match the fixed detectors"))
            widths = max.(abs.(delta[1,:]),abs.(delta[end,:]))
            check_spectral_support(λ,(minimum(d.-widths),maximum(d.+widths)),"measured ILS")
        end
        eachindex(d)
    else
        findall(x->w.range_nm[1]<=x<=w.range_nm[2],d)
    end
    isempty(sel) && throw(ArgumentError("windows.$(w.id).range_nm contains no detectors"))
    measure = sources.measure
    R = measure(:instrument_response) do
        if g isa AbstractDict && length(sel) == length(d)
            cached = optional(g,:response,nothing)
            if cached isa CachedNativeResponse && eltype(cached.matrix) === T
                size(cached.matrix) == (length(d),length(λ)) ||
                    throw(DimensionMismatch("response must be detector × wavelength"))
                return cached
            end
        end
        matrix = instrument_response(w.instrument,g,λ,d,T)
        return length(sel)==length(d) ? matrix : matrix[sel,:]
    end
    y = bycolumn(sample(g,:radiance),length(d),T)[sel,:]
    noise = bycolumn(sample(g,:noise_sigma),length(d),T)[sel,:]
    size(y)==size(noise) || throw(DimensionMismatch("radiance and noise_sigma differ"))
    b = size(y,2)
    abs_wl = has_sample(g,:absorption_wavelength_nm) ? grid(g,:absorption_wavelength_nm) : λ
    pressure = scene_vector(Float64,optional(g,:pressure_hpa,Float64[]))
    all(x -> isfinite(x) && x > 0, pressure) || throw(ArgumentError("pressure_hpa must contain positive finite layer pressures"))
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
    transport = prepare_window_transport(sources.radiative_transfer,g,w,
        (; states, wavelength_nm=λ, absorption_wavelength_nm=abs_wl, pressure_hpa=pressure,
           optical_depth=τ, precision=T, backend=sources.backend, soundings=b,
           frame, footprint, sounding_id, is_fire))
    pstate = findfirst(s->s.kind isa ReflectorPressure,states)
    !isnothing(pstate) && is_archived_oco_atmosphere(g) &&
        throw(ArgumentError("oco_v42_4 atmosphere is incompatible with a fitted reflecting boundary"))
    fixed,coefficients,pressure_depth,curvature,edges = if deferred
        sums = measure(() -> deferred_layer_sums(T,w,states,gases,inputs,archived_layers,archived_gases,pressure,abs_wl,
                                                 sources.absco_interpolation;sounding_id,frame,footprint),:layer_inputs)
        sums,sums,zeros(T,length(abs_wl),0),zeros(T,length(abs_wl),0),T[]
    else
        assemble_layer_depth(T,g,w,states,gases,τ,subcolumns,archived_layers,archived_gases,pressure,abs_wl,pstate)
    end
    surface_pressure = Float64(quantity(g,:surface_pressure_hpa,NaN))
    surface_optical_depth = nothing
    if !isnothing(pstate) && effective_oxygen_path(states[pstate].kind)
        state = states[pstate]
        upper = quantity(g,"prior_upper/$(state.id)",NaN)
        mean = quantity(g,"prior_mean/$(state.id)",NaN)
        expected = min(state.upper,reflector_limit(state.kind,surface_pressure))
        surface_pressure==last(sample(g,:pressure_edges_hpa)) && surface_pressure==mean && upper==expected ||
            throw(ArgumentError("effective O₂ path pressure needs the physical surface edge, a Met-centered prior and the declared upper bound"))
        last(edges) < T(upper) < Inf ||
            throw(InvalidSounding(:incompatible_effective_oxygen_pressure))
        model = window_provider(sources,g,"O2",abs_wl,w.id)
        slab = measure(:layer_spectroscopy) do
            effective_oxygen_slab(model,abs_wl,surface_pressure,upper,last(sample(g,:temperature_k)),
                                  quantity(g,:near_surface_specific_humidity,NaN),last(prepared_vmr(g,"O2"));
                                  sources.absco_interpolation,nodes=spectral_nodes(sources,model))
        end
        surface_line = !isnothing(w.potassium) && w.potassium.plane isa SurfaceSIF
        if w.emission isa SurfaceSIF || surface_line
            # A source at ground level sees the full physical Met column on
            # the viewing path, even when the fitted O₂ reflector is elsewhere.
            surface_optical_depth = fixed .+ vec(sum(pressure_depth;dims=2))
        end
        edges = [edges; T(upper)]
        pressure_depth = hcat(pressure_depth,T.(slab))
        curvature = hcat(curvature,zeros(T,length(slab)))
    end
    ref = sum(w.range_nm)/2
    centered(x) = T.(x .- ref)
    # Interpolation grids must stay strictly increasing in the working
    # precision, where a repeated node would have no slope.
    interpolation_grid(x,name) = checked_interpolation_grid(centered(x),name)
    # File-backed scenes and the typed interface agree on unit amplitude at
    # the reporting wavelength. A typed table keeps its own terrestrial grid.
    samples = shape_samples(w.sif_shape,λ,g)
    emission_wl,emission = emission_table(samples,T)
    length(emission)==length(emission_wl) && all(isfinite,emission) || throw(ArgumentError("invalid sif_shape samples"))
    if w.fit_space isa LogRadianceSpace && w.emission isa ApparentSIF
        all(isone,emission) || throw(ArgumentError("$(w.id) log_radiance requires a flat unit sif_shape"))
    elseif isnothing(w.sif_shape) && has_sample(g,:sif_shape) && !(w.emission isa NoEmission)
        r = quantity(g,:sif_reference_nm,NaN)
        r ≈ w.reference_nm || throw(ArgumentError("sif_reference_nm must equal windows.$(w.id).reference_nm"))
    end
    # Typed tables and scene-file samples obey one rule: unit amplitude at the
    # recipe reporting wavelength under the recipe's interpolation scheme.
    check_shape_normalization(w.emission,samples...,w,sources.interpolant)
    sun = per_sounding(quantity(g,:incident_airmass, 1), b, T)
    view = view_airmass(w.path, g, b, T)
    all(>=(0),sun) && all(>=(0),view) || throw(ArgumentError("negative optical path air mass"))
    all(>(0),sun .+ view) || throw(ArgumentError("total optical air mass must be positive"))
    # Compute the translation in double precision before converting centered wavelengths.
    tel, sol = prepared_doppler_factors(g,b)
    all(>(0),tel) && all(>(0),sol) || throw(ArgumentError("nonpositive Doppler factor"))
    dry = scene_vector(Float64,optional(g,:dry_air_column,Float64[]))
    vmr = Dict{String,Vector{Float64}}(gas=>scene_vector(Float64,prepared_vmr(g,gas)) for gas in gases if has_prepared_vmr(g,gas))
    if !isempty(vmr)
        length(dry) == length(pressure) && all(isfinite,dry) && sum(dry)>0 ||
            throw(ArgumentError("dry_air_column must give finite layer columns with positive total"))
        (is_archived_oco_atmosphere(g) || all(>=(0),dry)) ||
            throw(ArgumentError("negative dry-air layer weights require oco_atmosphere = \"oco_v42_4\""))
        all(v -> length(v)==length(dry) && all(x -> isfinite(x) && x >= 0, v),values(vmr)) ||
            throw(ArgumentError("prior_vmr must contain finite mole fractions by layer"))
    end
    context = PreparedPriorContext(g,pressure,dry,vmr,sources.spectroscopy,coefficients,states,Int(frame),Int(footprint),Int64(sounding_id))
    priors = Dict{String,ResolvedPrior}(s.id=>resolve_state_prior(s,context) for s in states
                                       if emission_state_enabled(s,w.emission,!isnothing(w.potassium)))
    calibrated = any(s -> s.kind isa WavelengthCalibration,states)
    if calibrated
        detector_calibration_bounds_nm(λ,w,states,s->priors[s.id].upper,T)
    end
    if tabulated_shape(w.sif_shape) && !(w.emission isa NoEmission) && !all(==(first(emission)),emission)
        bounds = spectral_support(λ,w,states,s->priors[s.id].upper,tel,T)
        check_spectral_support(emission_wl,bounds,"SIF shape";fixed=false,reach=stencil_reach(sources.interpolant))
    end
    check_line_sampling(w.potassium,λ,d[sel],tel,w,states,priors,T)
    solar_wl, solar = measure(() -> solar_table(sources.solar, g, w, λ, states, priors, sol, T; sources.interpolant), :solar_spectrum)
    check_centered_solar_grid(sources.solar,centered(solar_wl))
    centered_solar_wl = interpolation_grid(solar_wl,"$(w.id) solar wavelength grid")
    if Bool(marker) || calibrated
        # Flat or unused inputs have no spectral edge dependence.
        if spectrally_varies(solar)
            check_spectral_support(solar_wl, solar_spectral_support(λ,w,states,priors,sol,T), "solar";
                                   fixed=Bool(marker), reach=stencil_reach(sources.interpolant))
        end
        if layer_depth_varies(fixed,coefficients,pressure_depth,curvature)
            check_spectral_support(abs_wl, spectral_support(λ,w,states,s->priors[s.id].upper,tel,T), "gas";
                                   fixed=Bool(marker), reach=stencil_reach(sources.interpolant))
        end
    end
    pixel = isnothing(mapped) ? Int[] : scene_vector(Int,mapped[sel])
    detector_ids = isempty(pixel) ? sel : pixel
    flag = has_sample(g,:detector_flag) ? scene_vector(Int,sample(g,:detector_flag)[sel]) : Int[]
    spike = spike_weights!(noise,y,g,w,d,sel,pixel,flag,footprint,is_fire)
    native_band = Int(quantity(g,:native_band,0))::Int
    radiance_scale = Float64(quantity(g,:radiance_scale_photons,NaN))::Float64
    (;w,states,transport,interpolant=sources.interpolant,ref,pixel,detector_ids,detector_nm=d[sel],flag,spike,native_band,radiance_scale,λ=centered(λ),d=centered(d[sel]),solar_wl=centered_solar_wl,abs_wl=interpolation_grid(abs_wl,"$(w.id) absorption wavelength grid"),
      solar,emission,emission_wl=interpolation_grid(emission_wl,"$(w.id) emission shape grid"),R,y,noise,pressure,dry,vmr,priors,archived_layers,water_anchor=Float64(quantity(g,:h2o_anchor_kg_m2,1)),
      surface_pressure_hpa=surface_pressure,surface_optical_depth,
      fixed,coefficients,pressure_depth,curvature,edges,sun,view,tel=T.(tel),sol=T.(sol),
      tel_offset=T.(ref .* (1 .- tel)),sol_offset=T.(ref .* (1 .- sol)))
end

function connected_windows(windows)
    groups = Vector{Vector{Int}}()
    for (i,w) in pairs(windows)
        linked = findall(group->any(k->!isdisjoint(w.states,windows[k].states),group),groups)
        merged = reduce(vcat,groups[linked];init=Int[])
        deleteat!(groups,linked)
        push!(groups,sort!(push!(merged,i)))
    end
    sort!(groups;by=first)
end
function scene_window(w, is_fire)
    emission = is_fire ? NoEmission() : w.emission
    potassium = !is_fire && !isnothing(w.potassium) && w.potassium.fire_only ? nothing : w.potassium
    return with_fields(w;emission,potassium)
end

# Switch emission columns without recomputing spectroscopy, ILS or observation weights.
emission_state_enabled(s,emission,fit_width) =
    (fit_width || !(s.kind isa PotassiumWidth)) && (!(emission isa NoEmission) || !(s.kind isa RelativeSIF))

default_width(::Nothing) = Val(false)
default_width(::PotassiumLine) = Val(true)
function select_potassium_model(data,window,emission,line; fit_width=default_width(line))
    # A Boolean keyword is supported for callers that choose the width explicitly.
    width = fit_width isa Val ? fit_width : fit_width ? Val(true) : Val(false)
    return select_potassium_model(data,window,emission,line,width)
end

function select_potassium_model(data,window,emission,line,::Val{FitWidth}) where FitWidth
    keep_state(s) = emission_state_enabled(s,emission,FitWidth)
    states = filter(keep_state,data.states)
    same_states = length(states) == length(data.states)
    if same_states && data.w.emission === emission && data.w.potassium === line
        return data
    end
    ids = same_states ? window.states : String[s.id for s in states]
    active = with_fields(window;emission,states=ids,potassium=line)
    coefficients = same_states ? data.coefficients : select_state_columns(data.coefficients,findall(keep_state,data.states))
    fixed = selected_fixed(data.fixed,coefficients)
    return (; data..., w=active, states, fixed, coefficients)
end

function fire_marker(node)
    value = quantity(node,"is_fire",false)
    value isa Integer && value in (0,1) || throw(ArgumentError("sounding is_fire must be 0 or 1"))
    return !iszero(value)
end

function read_sounding(node,r,T,frame,footprint,sources; sounding_id=0, is_fire=false,
                       quality_flag=quantity(node,"quality_flag",quantity(node,"l1b_sounding_quality_flag",0)))
    opened = node isa Union{Group,File} ? Group[] : nothing
    try
        windows = map(r.windows) do w
            path = "windows/$(w.id)"
            haskey(node,path) || throw(ArgumentError("scene lacks $path"))
            input = subgroup(node,path)
            isnothing(opened) || push!(opened,input)
            return input
        end
        return read_sounding_windows(windows,r,T,frame,footprint,sources;sounding_id,is_fire,quality_flag)
    finally
        isnothing(opened) || foreach(close,opened)
    end
end

function read_sounding_windows(windows,r,T,frame,footprint,sources; sounding_id, is_fire, quality_flag)
    data = map(r.windows,windows) do w, input
        check_transport(r.radiative_transfer,w,r.detection)
        states = window_states(r, w)
        active = scene_window(w,is_fire)
        screened = haskey(r.detection,w.id)
        # Keep the line-ready optics for the screen, even on unclassified soundings.
        input_window = screened ? w : active
        raw = read_window(input,input_window,states,T,sources;frame,footprint,sounding_id,is_fire)
        full = (; raw..., sif_requested=!(w.emission isa NoEmission), recipe_fingerprint=sources.recipe_fingerprint)
        normal = select_potassium_model(full,w,active.emission,active.potassium)
        screened ? (; normal..., potassium_template=full) : normal
    end
    groups = map(connected_windows([d.w for d in data])) do ix
        Tuple(data[i] for i in ix)
    end
    SpectralScene(PreparedWindowGroups(groups,T),frame,footprint,Int64(sounding_id),UInt64(quality_flag),:ready,is_fire)
end

function prepare_sources(recipe, spectroscopy, backend; measure=unmeasured,native=false,layer_optics=FullLayerOptics(),
                         precision=nothing,float32_table_nodes=WarnTableNodes())
    providers = prepare_spectroscopy(spectroscopy, backend; native)
    check_table_nodes(float32_table_nodes,providers,precision,layer_optics)
    return (; spectroscopy=providers, solar=prepare_solar(recipe.solar), recipe.radiative_transfer, backend, measure,
              layer_optics, layer_nodes=layer_node_cache(), interpolant=recipe.spectral_interpolant,
              absco_interpolation=recipe.absco_interpolation, recipe_fingerprint=prepared_fingerprint(recipe))
end

native_layer_optics(run) = FullLayerOptics()
native_layer_optics(run::Run) = native_layer_optics(run.layer_optics,run.recipe,effective_sounding_batch_size(run))
native_layer_optics(optics,recipe,batch) = native_layer_optics(optics,recipe)
native_layer_optics(optics::FullLayerOptics,recipe) = optics
native_layer_optics(optics::ArchivedAbscoSubcolumnOptics,recipe) =
    any(s -> s.sequence isa PreviousAccepted,recipe.states) ? FullLayerOptics() : optics
# Batched sums need a stacked solve; one sounding at a time keeps host layers.
native_layer_optics(optics::BatchedLayerOptics,recipe) = FullLayerOptics()
native_layer_optics(optics::BatchedLayerOptics,recipe,batch) = batch > 1 ? optics : FullLayerOptics()

"""Read spectra and resolve their base priors. `retrieve_batch` applies sequence updates in acquisition order."""
function prepare(recipe::Recipe,path::AbstractString; precision=Float64, backend=CPU(), spectroscopy=recipe.spectroscopy, fire_sounding_ids=Set{Int64}())
    sources = prepare_sources(recipe, spectroscopy, backend)
    function from_node(node)
        id = Int64(quantity(node,"sounding_id",0))
        flagged = fire_marker(node) || id in fire_sounding_ids
        read_sounding(node,recipe,precision,Int(quantity(node,"frame",0)),Int(quantity(node,"footprint",0)),
                      sources;sounding_id=id,is_fire=flagged)
    end
    h5open(path,"r") do f
        if haskey(f,"soundings")
            scenes = with_subgroup(f,"soundings") do soundings
                map(sort!(collect(keys(soundings)))) do key
                    with_subgroup(from_node,soundings,key)
                end
            end
            if any(s -> s.sequence isa PreviousAccepted,recipe.states)
                sort!(scenes; by=s -> (s.frame,s.footprint))
            end
            return scenes
        end
        [from_node(f)]
    end
end

unmeasured(f,stage) = f()
function visit_native_scenes end

# With `chunk = (; size, fit)`, prepared scenes are fitted `size` at a time by
# `fit(scenes)`, which returns their results in order; `f` receives each
# `(scene, results)` in acquisition order. Otherwise `worker(footprint)` fits each scene.
function visit_scenes(f, r::Run, path::AbstractString; worker=_ -> identity,measure=unmeasured,
                      check_selection=no_selection_check,chunk=nothing)
    scenes = measure(() -> prepare(r.recipe,path;precision=r.precision,backend=r.backend,fire_sounding_ids=r.fire_sounding_ids),:prepare_scene)
    if isnothing(chunk)
        foreach(f ∘ worker(0),scenes)
    else
        stream_chunks(push -> foreach(push,scenes),f,chunk)
    end
end

no_selection_check(ids,frames,footprints) = nothing

function visit_scenes(f, r, input::OCOInput; worker=_ -> identity,measure=unmeasured,
                      check_selection=no_selection_check,cache_instrument_response=false,chunk=nothing)
    applicable(visit_native_scenes,f,r,input) ||
        throw(ArgumentError("load InstrumentOperator to read native OCO L1B and Met"))
    visit_native_scenes(f,r,input;worker,measure,check_selection,cache_instrument_response,chunk)
end

# A run continuing a checkpoint checks its L1B selection as `run_retrieval` does.
prepare(r::Run) = prepare_input(r,r.scene;check_selection=sequence_selection_check(r))
prepare_input(r,path::AbstractString;check_selection=no_selection_check) =
    prepare(r.recipe,path;precision=r.precision,backend=r.backend,fire_sounding_ids=r.fire_sounding_ids)
function prepare_input(r,input::OCOInput;check_selection=no_selection_check)
    scenes = SpectralScene[]
    visit_scenes(s -> push!(scenes,s),r,input;check_selection)
    # Ready and rejected soundings can have different window layouts. Keep their
    # observed types so retrieving the collection specializes on those layouts.
    isempty(scenes) && return scenes
    variants = typeof.(unique(typeof,scenes))
    return collect(Union{variants...},scenes)::Vector{<:SpectralScene}
end

"""Prepare selected native OCO spectra for inspection or paired-model studies."""
function prepare(r::Recipe,input::OCOInput;precision=Float64,backend::Union{CPU,NVIDIA}=CPU(),fire_sounding_ids=())
    precision in (Float32,Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
    return prepare_input((;recipe=r,precision,backend,fire_sounding_ids=checked_fire_ids(collect(fire_sounding_ids))),input)
end

"""Prepare in-memory instrument data. Keys are window IDs, values map scene dataset paths to arrays."""
function prepare(r::Recipe, windows::AbstractDict; precision=Float64, frame=0, footprint=0,
                 backend=CPU(), spectroscopy=r.spectroscopy, sounding_id=0, is_fire::Bool=false,
                 layer_optics::AbstractLayerOptics=FullLayerOptics())
    node = Dict("windows/$id"=>data for (id,data) in pairs(windows))
    read_sounding(node,r,precision,frame,footprint,prepare_sources(r,spectroscopy,backend;layer_optics);sounding_id,is_fire)
end
