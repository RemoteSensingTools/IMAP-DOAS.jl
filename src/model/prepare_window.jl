# One window of one sounding prepared for the fit (`read_window`): wavelength grids,
# normalized instrument response, noise, Doppler factors, layers, priors and optical depths.

function is_archived_oco_atmosphere(g)
    atmosphere = quantity(g,:oco_atmosphere,nothing)
    return atmosphere isa AbstractString && atmosphere == "oco_v42_4"
end
# File fields are dynamically typed. Establish the host array's shape and
# element type here so layer, detector and Doppler calculations specialize.
scene_vector(::Type{T}, x) where T = Vector{T}(vec(x))::Vector{T}
scene_vector(::Type{T}, x::Number) where T = T[x]
scene_matrix(::Type{T}, x) where T = convert(Matrix{T}, x)::Matrix{T}

"""
    grid(observation, key; min_length=2) -> Vector{Float64}

The strictly increasing wavelength grid (nm) of field `key`, checked. Callers
only read it: a native OCO input returns its own vector, which every sounding
of a footprint shares, and other observations a fresh copy.
"""
function grid(g,k; min_length=2)
    return checked_grid(Vector{Float64}(sample(g,k))::Vector{Float64},k,min_length)
end

function checked_grid(v::Vector{Float64},k,min_length)
    length(v)>=min_length && all(isfinite,v) && all(i -> v[i] > v[i-1],2:length(v)) || throw(ArgumentError("$k must increase strictly"))
    return v
end

function check_response_normalization(a)
    all(isapprox.(vec(sum(a;dims=2)),1;atol=RESPONSE_NORMALIZATION_ATOL)) ||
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

detector_weights(R::AbstractMatrix) = R
detector_weights(R::CachedNativeResponse) = R.matrix
"""
    check_response_coverage(table_nm, R, wavelength_nm, doppler, name, window)

Require the table `name` on the rest wavelengths `table_nm` to cover the
window's detectors with their instrument response. Beyond a table's ends the
spectrum is held at the end value. One node spacing, of the table or of the
instrument grid, whichever is smaller, is allowed, as for a table on the
instrument grid under a Doppler shift; farther out no
detector may have more than `MAX_HELD_RESPONSE` of its response. `R` is the
response (detector × `wavelength_nm`), at the nominal detector wavelengths and
the Doppler factors `doppler` of the soundings.
"""
function check_response_coverage(table_nm::AbstractVector,R,wavelength_nm::AbstractVector,doppler,name,w)
    first_step = min(table_nm[begin+1]-table_nm[begin],wavelength_nm[begin+1]-wavelength_nm[begin])
    last_step = min(table_nm[end]-table_nm[end-1],wavelength_nm[end]-wavelength_nm[end-1])
    lower, upper = (table_nm[begin]-first_step)*maximum(doppler), (table_nm[end]+last_step)*minimum(doppler)
    below = searchsortedfirst(wavelength_nm,lower)-1
    above = searchsortedlast(wavelength_nm,upper)+1
    outside = [1:below;above:length(wavelength_nm)]
    isempty(outside) && return nothing
    held = maximum(sum(abs,view(detector_weights(R),:,outside);dims=2))
    held <= MAX_HELD_RESPONSE || throw(ArgumentError(
        "the $name table of window $(w.id) spans only $(first(table_nm)) to $(last(table_nm)) nm, and $(round(100held;digits=1)) % of a " *
        "detector's response lies outside; extend the table to cover the instrument grid $(first(wavelength_nm)) to $(last(wavelength_nm)) nm"))
    return nothing
end

# Visit adjacent samples directly. These grids have at least two nodes here.
minimum_grid_spacing(v) = minimum(i -> v[i+1]-v[i],firstindex(v):lastindex(v)-1)

"""Centered interpolation grid `c`, checked to increase with no near-duplicate nodes in its precision."""
function checked_interpolation_grid(c,name)
    all(i -> c[i-1] < c[i],2:length(c)) || throw(ArgumentError("$name must increase strictly in $(eltype(c)) precision"))
    length(c) > 1 || return c
    mean_spacing = (last(c)-first(c))/(length(c)-1)
    minimum_grid_spacing(c) >= MIN_RELATIVE_NODE_SPACING*mean_spacing ||
        throw(ArgumentError("$name has near-duplicate nodes, closer than $MIN_RELATIVE_NODE_SPACING of its mean spacing"))
    return c
end

# Emission shape nodes and values: a typed table keeps its own grid, a flat
# shape is one on the fine grid, and file-backed scenes read `sif_shape`.
# `shape_samples` returns them as supplied (typed tables in Float64, scene
# files in their stored precision); `emission_table` in the working precision.
shape_samples(shape::TabulatedShape,λ,g) = shape.wavelength_nm,shape.values
shape_samples(::FlatShape,λ,g) = λ,UnitShapeSamples(length(λ))
shape_samples(::Nothing,λ,g) = λ,optional(g,:sif_shape,UnitShapeSamples(length(λ)))

"""The `n` samples of a flat SIF shape, each exactly one, read without storing them."""
struct UnitShapeSamples <: AbstractVector{Float64}
    n::Int
end
Base.size(s::UnitShapeSamples) = (s.n,)
Base.@propagate_inbounds function Base.getindex(s::UnitShapeSamples,i::Int)
    @boundscheck checkbounds(s,i)
    return one(Float64)
end
Base.IndexStyle(::Type{UnitShapeSamples}) = IndexLinear()
emission_table(samples,::Type{T},scratch) where T = first(samples),scene_vector(T,last(samples))
emission_table(samples::Tuple{AbstractVector,UnitShapeSamples},::Type{T},scratch) where T =
    first(samples),unit_shape(scratch,length(last(samples)),T)
# A flat shape samples the fine grid itself (`shape_samples`), so its centered grid is `λc`.
emission_grid(samples,λ,λc,interpolation_grid,name) = interpolation_grid(first(samples),name)
function emission_grid(samples::Tuple{AbstractVector,UnitShapeSamples},λ,λc,interpolation_grid,name)
    first(samples) === λ || throw(ArgumentError("unit SIF-shape samples must sample the fine wavelength grid"))
    return checked_interpolation_grid(λc,name)
end

"""
How an observation supplies its fine wavelength grid (`wavelength_nm`, the
ILS grid): `SoundingGrid()`, a grid of each sounding's own, or
`FootprintGrid()`, one vector that every sounding of a footprint shares
(native OCO input). Absorption and solar grids stay per sounding either way.

An observation that declares `FootprintGrid` promises that
`grid(g, :wavelength_nm)` returns the same `Vector{Float64}` for every
sounding that shares it and that nothing writes to that vector: preparation
slots cache the centered grid by the vector's identity. A fresh vector per
sounding stays correct but adds one cache entry per sounding for the life of
the slot (one orbit).
"""
abstract type WavelengthGridSharing end
struct SoundingGrid <: WavelengthGridSharing end
struct FootprintGrid <: WavelengthGridSharing end
wavelength_grid_sharing(g) = SoundingGrid()

"""
    SharedGrids()

Read-only working-precision grids that the scenes of one preparation task
share: the centered copy of each shared fine wavelength grid, by grid
identity, center and precision, and the unit samples of a flat SIF shape, by
length and precision. Scenes keep references to them; nothing may write to
them. A preparation slot holds them for one orbit, and the identity keys keep
their fine grids alive as long.
"""
struct SharedGrids
    centered::IdDict{Tuple{Vector{Float64},Float64,DataType},Vector}
    units::Dict{Tuple{Int,DataType},Vector}
end
SharedGrids() = SharedGrids(IdDict{Tuple{Vector{Float64},Float64,DataType},Vector}(),Dict{Tuple{Int,DataType},Vector}())

"""
    centered_wavelength(scratch, g, λ, center_nm, T)

`T.(λ .- center_nm)`, the fine grid of observation `g` relative to the window
center in working precision. With a `PreparationScratch` (chunked runs), a
preparation task computes the grid of a `FootprintGrid` observation once and
its scenes share that vector.
"""
centered_wavelength(::Nothing,g,λ,center_nm,::Type{T}) where T = T.(λ .- center_nm)
centered_fine_grid(::SoundingGrid,grids,λ,center_nm,::Type{T}) where T = T.(λ .- center_nm)
centered_fine_grid(::FootprintGrid,grids,λ::Vector{Float64},center_nm,::Type{T}) where T =
    get!(() -> T.(λ .- center_nm),grids.centered,(λ,Float64(center_nm),T))::Vector{T}

"""`n` unit SIF-shape samples in precision `T`; the scenes of one preparation task share one vector."""
unit_shape(::Nothing,n,::Type{T}) where T = scene_vector(T,UnitShapeSamples(n))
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
check_line_sampling(::Nothing, λ, detector, telluric, window, states, priors, T) = nothing
function check_line_sampling(line::PotassiumLine, λ, detector, telluric, window, states, priors, T)
    lo, hi = detector_calibration_bounds_nm(λ,window,states,s->priors[s.id].upper,T)
    width_state = findfirst(s -> s.kind isa PotassiumWidth,states)
    min_lorentz = isnothing(width_state) ? line.lorentz_hwhm_nm : pm_to_nm(states[width_state].lower)
    for factor in telluric
        center = line.center_nm * factor
        first(detector) <= center-hi <= center-lo <= last(detector) ||
            throw(ArgumentError("no detector coverage at the shifted potassium line over the allowed Doppler and calibration range"))
        first_cell = clamp(searchsortedlast(λ,center-hi),1,length(λ)-1)
        last_cell = clamp(searchsortedlast(λ,center-lo),first_cell,length(λ)-1)
        max_spacing = max(line.gaussian_hwhm_nm,min_lorentz) * factor + LINE_SAMPLING_ULPS*eps(center)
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
    triggered = isfinite.(score) .& (score .> ARCHIVE_SPIKE_EOF_SCORE_THRESHOLD)
    inflated = falses(n,b)
    retained = falses(n,b)
    for j in 1:b, i in 1:n
        safe = usable[i,j] && isfinite(y[i,j]) && y[i,j] > 0 &&
               isfinite(noise[i,j]) && noise[i,j] > 0 && isfinite(nominal[i,j]) && nominal[i,j] > 0
        if available && !isnothing(policy) && !safe
            noise[i,j] = Inf
        elseif triggered[i,j] && safe
            large = nominal[i,j] * ARCHIVE_SPIKE_EOF_NOISE_INFLATION
            if !isnothing(policy)
                if protected[i] && (isempty(flags) || iszero(flags[i]))
                    # Only reverse the known SpikeEOF inflation. Preserve independently inflated weights.
                    if isapprox(noise[i,j],large;rtol=SPIKE_EOF_INFLATION_RTOL)
                        noise[i,j] = nominal[i,j]
                    end
                else
                    noise[i,j] = max(noise[i,j],large)
                end
            end
            inflated[i,j] = noise[i,j] >= large*(1-SPIKE_EOF_INFLATION_RTOL)
            retained[i,j] = protected[i] && (isempty(flags) || iszero(flags[i])) &&
                isapprox(noise[i,j],nominal[i,j];rtol=SPIKE_EOF_INFLATION_RTOL)
        end
    end
    return (; score, nominal, usable, protected, triggered, inflated, retained, available)
end

prepare_window_transport(model::NonScattering, raw, window, context) = model
prepare_window_transport(model, raw, window, context) =
    PreparedTransport(model,prepare_transport(model,raw,window,context))
"""
    virtual_reflector_layer(kind, state, g, surface_hpa, abs_wl, window, sources, T)

The layer below the Met surface that a reflector state of `kind` may reach,
validated during preparation: `nothing` for a physical reflecting boundary,
the `EffectiveOxygenLayer` of an effective O₂ path. The latter reaches from
the Met surface down to the state's upper bound, the largest pressure the fit
may reach, and needs a Met-centered prior and the declared upper bound.
"""
virtual_reflector_layer(kind::StateKind,state,g,surface_hpa,abs_wl,w,sources,::Type{T}) where T = nothing
function virtual_reflector_layer(kind::ReflectorPressure{EffectiveOxygenPath},state,g,surface_hpa,abs_wl,w,sources,
                                 ::Type{T}) where T
    slab_bottom_hpa = quantity(g,"prior_upper/$(state.id)",NaN)
    mean = quantity(g,"prior_mean/$(state.id)",NaN)
    expected = min(state.upper,reflector_limit(kind,surface_hpa))
    surface_hpa==last(sample(g,:pressure_edges_hpa)) && surface_hpa==mean && slab_bottom_hpa==expected ||
        throw(ArgumentError("effective O₂ path pressure needs the physical surface edge, a Met-centered prior and the declared upper bound"))
    # The surface is the last Met edge in the working precision.
    T(surface_hpa) < T(slab_bottom_hpa) < Inf || throw(InvalidSounding(:incompatible_effective_oxygen_pressure))
    model = window_provider(sources,g,"O2",abs_wl,w.id)
    edges = sample(g,:pressure_edges_hpa)
    dry_column_per_hpa = last(sample(g,:dry_air_column)) / (edges[end]-edges[end-1])
    return effective_oxygen_layer(model,surface_hpa,slab_bottom_hpa,last(sample(g,:temperature_k)),
                                  dry_column_per_hpa,last(prepared_vmr(g,"O2")))
end

"""
    add_virtual_layer_depth!(reflector_layer_depth, layer, abs_wl, met, g, window, sources, T)

Fill the virtual-layer column after the `met` Met layers of host reflecting
layers with the slab that `effective_oxygen_slab` evaluates on the host.
Deferred sums already hold the virtual layer as a layer row of its gas.
"""
function add_virtual_layer_depth!(depth::AbstractMatrix,layer::EffectiveOxygenLayer,abs_wl,met,g,w,sources,::Type{T}) where T
    model = window_provider(sources,g,layer.gas,abs_wl,w.id)
    slab = sources.measure(:layer_spectroscopy) do
        effective_oxygen_slab(model,abs_wl,layer;sources.absco_interpolation,nodes=spectral_nodes(sources,model))
    end
    Base.view(depth,:,met+1:size(depth,2)) .= T.(slab)
    return depth
end
add_virtual_layer_depth!(sums::DeferredLayerSums,layer,abs_wl,met,g,w,sources,::Type{T}) where T = sums


"""Select detector centers in vacuum nm, preserving explicit pixel IDs for fixed maps."""
function detector_selection(g,w,λ)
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
    return d, mapped, sel, Bool(marker)
end

"""Apply the same detector selection to the instrument response, radiance and noise."""
function detector_measurements(g,w,λ,d,sel,::Type{T},measure) where T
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
    return R, y, noise, b
end

"""Assemble fixed and fitted optical depths and the layers cut by a reflecting boundary.
The optional dry O₂ extension affects the reflector path only. A surface source
uses the physical atmospheric column before adding that extension."""
function prepare_layer_columns(g,w,states,::Type{T},sources,optics,abs_wl,pressure,
                               sounding_id,frame,footprint) where T
    (; gases, τ, archived_layers, archived_gases, subcolumns, deferred, inputs) = optics
    measure = sources.measure
    pstate = findfirst(s->s.kind isa ReflectorPressure,states)
    !isnothing(pstate) && is_archived_oco_atmosphere(g) &&
        throw(ArgumentError("oco_v42_4 atmosphere is incompatible with a fitted reflecting boundary"))
    reflector_kind = isnothing(pstate) ? nothing : states[pstate].kind
    surface_pressure = Float64(quantity(g,:surface_pressure_hpa,NaN))
    # A virtual layer below the Met surface is validated before the layers are assembled.
    virtual = isnothing(pstate) ? nothing :
        virtual_reflector_layer(reflector_kind,states[pstate],g,surface_pressure,abs_wl,w,sources,T)
    virtual_layers = virtual_layer_count(virtual)
    fixed,coefficients,reflector_layer_depth,reflector_layer_curvature,reflector_edges_hpa = if deferred
        layers, edges, curvature = deferred_reflector(T,g,w,reflector_kind,pressure,virtual,length(abs_wl))
        sums = measure(() -> deferred_layer_sums(T,w,states,gases,inputs,archived_layers,archived_gases,pressure,abs_wl,
                                                 sources.absco_interpolation;reflector=layers,sounding_id,frame,footprint,
                                                 sources.scratch),:layer_inputs)
        sums,sums,deferred_reflector_depth(layers,sums,T,length(abs_wl)),curvature,edges
    else
        assemble_layer_depth(T,g,w,states,gases,τ,subcolumns,archived_layers,archived_gases,pressure,abs_wl,pstate;
                             virtual_layers)
    end
    surface_optical_depth = nothing
    if !isnothing(virtual)
        surface_line = !isnothing(w.potassium) && w.potassium.plane isa SurfaceSIF
        if w.emission isa SurfaceSIF || surface_line
            # A source at ground level sees the full physical Met column on
            # the viewing path, even when the fitted O₂ reflector is elsewhere.
            surface_optical_depth = surface_column(fixed,reflector_layer_depth,1:length(pressure))
        end
        # The extra layer extends only the O₂ path. Any fixed H₂O stays in
        # the physical layers assembled above. Its column was left zero
        # there, and its curvature stays zero.
        add_virtual_layer_depth!(reflector_layer_depth,virtual,abs_wl,length(pressure),g,w,sources,T)
        reflector_edges_hpa = [reflector_edges_hpa; T(virtual.bottom_hpa)]
    end
    return (; fixed, coefficients, reflector_layer_depth, reflector_layer_curvature,
              reflector_edges_hpa, surface_pressure, surface_optical_depth)
end

"""Sample the emission shape and check its normalization at the reporting wavelength."""
function emission_samples(g,w,λ,::Type{T},sources) where T
    # File-backed scenes and the typed interface agree on unit amplitude at
    # the reporting wavelength. A typed table keeps its own telluric-frame grid.
    samples = shape_samples(w.sif_shape,λ,g)
    emission_wl,emission = emission_table(samples,T,sources.scratch)
    length(emission)==length(emission_wl) && all(isfinite,emission) || throw(ArgumentError("invalid sif_shape samples"))
    if w.fit_space isa LogRadianceSpace && w.emission isa ApparentSIF
        all(isone,emission) || throw(ArgumentError("$(w.id) log_radiance requires a flat unit sif_shape"))
    elseif isnothing(w.sif_shape) && has_sample(g,:sif_shape) && fits_emission(w.emission)
        r = quantity(g,:sif_reference_nm,NaN)
        r ≈ w.reference_nm || throw(ArgumentError("sif_reference_nm must equal windows.$(w.id).reference_nm"))
    end
    # Typed tables and scene-file samples obey one rule: unit amplitude at the
    # recipe reporting wavelength under the recipe's interpolation scheme.
    check_shape_normalization(w.emission,samples...,w,sources.interpolant)
    return samples, emission_wl, emission
end

"""
Whether the light path's air masses enter the modeled radiance: without an
absorber they do not in the non-scattering model, and only then may a scene
leave them out.
"""
uses_air_mass(::NonScattering,gases) = !isempty(gases)
uses_air_mass(::AbstractRadiativeTransfer,gases) = true
air_mass_fields(::ReflectedSun) = (:incident_airmass,:viewing_airmass)
air_mass_fields(::DirectSun) = (:incident_airmass,)

"""Validate each light path and compute the two Doppler factors in Float64."""
function prepare_geometry(g,w,gases,transport,b,::Type{T}) where T
    if uses_air_mass(transport,gases)
        for key in air_mass_fields(w.path)
            isnothing(quantity(g,key,nothing)) && throw(ArgumentError(
                "the scene window $(w.id) has no $key; give the air mass of each leg (1 for a vertical path)"))
        end
    end
    sun = per_sounding(quantity(g,:incident_airmass, 1), b, T)
    view = view_airmass(w.path, g, b, T)
    all(>=(0),sun) && all(>=(0),view) || throw(ArgumentError("negative optical path air mass"))
    all(>(0),sun .+ view) || throw(ArgumentError("total optical air mass must be positive"))
    # Compute the translation in double precision before converting centered wavelengths.
    tel, solar_to_instrument = prepared_doppler_factors(g,b)
    all(>(0),tel) && all(>(0),solar_to_instrument) || throw(ArgumentError("nonpositive Doppler factor"))
    return sun, view, tel, solar_to_instrument
end

"""Read the dry-air layer columns and gas mole fractions needed for column diagnostics."""
function prepare_gas_profiles(g,gases,pressure)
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
    return dry, vmr
end

"""
    read_window(observation, window, states, T, sources; frame, footprint, sounding_id, is_fire)

Bind one observed window to its typed model. The observation can be an HDF5
group or an in-memory field map. Prepare detector and rest-frame grids,
vertical optical depths, solar and emission samples, and priors for the
forward design. Wavelength grids are centered in Float64 before conversion
to `T`. The returned air masses remain separate from the vertical depths.

The result is a NamedTuple, the *prepared window*. Its wavelength arrays are
offsets in nm from `center_nm`, in precision `T`, except `detector_nm`, which
is absolute:

- `λ`: fine (instrument-frame) grid; `detector_offset_nm`: detector centres;
  `detector_nm`: the same centres, absolute.
- `solar_wavelength_nm`, `solar`: solar spectrum on its grid in the solar rest
  frame; `absorption_wavelength_nm`: grid of the vertical optical depths in
  the telluric (Earth atmosphere) rest frame; `emission_wavelength_nm`,
  `emission_shape`: unit-amplitude SIF shape in the telluric frame.
- Doppler mapping per sounding: a rest-frame wavelength `λ_rest` is observed
  at `λ_obs = factor · λ_rest`. `telluric_doppler_factor` is the telluric
  factor `D_t` (scene key `telluric_doppler_factor`);
  `solar_to_instrument_doppler_factor` is the product `D_t · D_s` with the scene's
  `solar_doppler_factor` `D_s`, the whole map from the solar rest frame to the
  instrument. For centred wavelengths the map is
  `rest = (observed + offset_nm) / factor` with `telluric_offset_nm =
  center_nm (1 − D_t)` and `solar_offset_nm = center_nm (1 − D_t D_s)`
  (negative for a factor above one), which is `λ_rest = λ_obs / factor` for
  absolute wavelengths. A factor above one is a redshift. From velocities,
  `D_t = 1 − v/c` with `spacecraft_los_velocity_m_s` positive toward the
  target, and `D_s = 1 + v/c` with `solar_relative_velocity_m_s` positive for
  Sun–target recession (`doppler_factor`).
- `incident_airmass`, `viewing_airmass`: dimensionless slant-path air masses
  of the two legs, per sounding.
- `pressure_hpa`: layer pressures (hPa); `dry_air_column_molec_cm2`: vertical
  dry-air column of each layer (molecules cm⁻²); `vmr`: prior dry mole
  fraction by gas and layer; `h2o_anchor_kg_m2`: slant H₂O column (kg m⁻²)
  that converts a previous water fit to the log-scale coordinate.
- `fixed`, `coefficients`: vertical optical depth of the fixed gases, and per
  unit of each state (absorption grid × state); `reflector_layer_depth`,
  `reflector_layer_curvature`, `reflector_edges_hpa`: the layers a fitted
  reflecting pressure cuts (see `add_optical_depth` for `PressureTerm`);
  `surface_optical_depth`: the full Met column seen by surface emission when
  the reflector is an effective O₂ path, otherwise `nothing`.
"""
function read_window(g,w,states,::Type{T},sources; frame=0, footprint=0, sounding_id=0, is_fire=false) where T
    λ = grid(g,:wavelength_nm)
    d, mapped, sel, fixed_pixels = detector_selection(g,w,λ)
    measure = sources.measure
    R, y, noise, b = detector_measurements(g,w,λ,d,sel,T,measure)
    abs_wl = has_sample(g,:absorption_wavelength_nm) ? grid(g,:absorption_wavelength_nm) : λ
    pressure = scene_vector(Float64,optional(g,:pressure_hpa,Float64[]))
    all(x -> isfinite(x) && x > 0, pressure) || throw(ArgumentError("pressure_hpa must contain positive finite layer pressures"))
    optics = prepare_window_optics(T,g,w,states,sources,abs_wl,pressure,b)
    (; gases, τ, archived_layers) = optics
    transport = prepare_window_transport(sources.radiative_transfer,g,w,
        (; states, wavelength_nm=λ, absorption_wavelength_nm=abs_wl, pressure_hpa=pressure,
           optical_depth=τ, precision=T, backend=sources.backend, soundings=b,
           frame, footprint, sounding_id, is_fire))
    (; fixed, coefficients, reflector_layer_depth, reflector_layer_curvature,
       reflector_edges_hpa, surface_pressure, surface_optical_depth) =
        prepare_layer_columns(g,w,states,T,sources,optics,abs_wl,pressure,sounding_id,frame,footprint)
    ref = window_center_nm(w)
    centered(x) = T.(x .- ref)
    # Interpolation grids must stay strictly increasing in the working
    # precision, where a repeated node would have no slope.
    interpolation_grid(x,name) = checked_interpolation_grid(centered(x),name)
    λc = centered_wavelength(sources.scratch,g,λ,ref,T)
    samples, emission_wl, emission = emission_samples(g,w,λ,T,sources)
    sun, view, tel, solar_to_instrument = prepare_geometry(g,w,gases,sources.radiative_transfer,b,T)
    dry, vmr = prepare_gas_profiles(g,gases,pressure)
    context = PreparedPriorContext(g,pressure,dry,vmr,sources.spectroscopy,coefficients,states,Int(frame),Int(footprint),Int64(sounding_id))
    priors = Dict{String,ResolvedPrior}(s.id=>resolve_state_prior(s,context) for s in states
                                       if emission_state_enabled(s,w.emission,!isnothing(w.potassium)))
    calibrated = calibrates_detector_grid(states)
    if calibrated
        detector_calibration_bounds_nm(λ,w,states,s->priors[s.id].upper,T)
    end
    if tabulated_shape(w.sif_shape) && fits_emission(w.emission) && !all(==(first(emission)),emission)
        bounds = spectral_support(λ,w,states,s->priors[s.id].upper,tel,T)
        check_spectral_support(emission_wl,bounds,"SIF shape";fixed=false,reach=stencil_reach(sources.interpolant))
    end
    check_line_sampling(w.potassium,λ,d[sel],tel,w,states,priors,T)
    solar_wl, solar = measure(() -> solar_table(sources.solar, g, w, λ, states, priors, solar_to_instrument, T; sources.interpolant,
                                                     sources.scratch), :solar_spectrum)
    centered_solar_wl = centered(solar_wl)
    check_centered_solar_grid(sources.solar,centered_solar_wl)
    checked_interpolation_grid(centered_solar_wl,"$(w.id) solar wavelength grid")
    # A fixed detector selection and states that move wavelengths need a table over its whole `support`.
    check_table(table_nm,name,doppler,moves,support) = fixed_pixels || calibrated || moves ?
        check_spectral_support(table_nm,support(),name;fixed=fixed_pixels,reach=stencil_reach(sources.interpolant)) :
        check_response_coverage(table_nm,R,λ,doppler,name,w)
    # Flat or unused inputs have no spectral edge dependence.
    spectrally_varies(solar) && check_table(solar_wl,"solar",solar_to_instrument,false,
        () -> solar_spectral_support(λ,w,states,priors,solar_to_instrument,T))
    layer_depth_varies(fixed,coefficients,reflector_layer_depth,reflector_layer_curvature) &&
        check_table(abs_wl,"gas",tel,shifts_absorption_wavelength(states),
                    () -> absorption_spectral_support(λ,w,states,s->priors[s.id].upper,tel,T))
    pixel = isnothing(mapped) ? Int[] : scene_vector(Int,mapped[sel])
    detector_ids = isempty(pixel) ? sel : pixel
    flag = has_sample(g,:detector_flag) ? scene_vector(Int,sample(g,:detector_flag)[sel]) : Int[]
    spike = spike_weights!(noise,y,g,w,d,sel,pixel,flag,footprint,is_fire)
    native_band = Int(quantity(g,:native_band,0))::Int
    radiance_scale = Float64(quantity(g,:radiance_scale_photons,NaN))::Float64
    return (; window=w, states, transport, interpolant=sources.interpolant, center_nm=ref,
              pixel, detector_ids, detector_nm=d[sel], flag, spike, native_band, radiance_scale,
              λ=λc, detector_offset_nm=centered(d[sel]),
              solar_wavelength_nm=centered_solar_wl, solar,
              absorption_wavelength_nm=interpolation_grid(abs_wl,"$(w.id) absorption wavelength grid"),
              emission_shape=emission, emission_wavelength_nm=emission_grid(samples,λ,λc,interpolation_grid,"$(w.id) emission shape grid"),
              response=R, y, noise, pressure_hpa=pressure, dry_air_column_molec_cm2=dry, vmr, priors, archived_layers,
              h2o_anchor_kg_m2=Float64(quantity(g,:h2o_anchor_kg_m2,1)),
              surface_pressure_hpa=surface_pressure, surface_optical_depth,
              fixed, coefficients, reflector_layer_depth, reflector_layer_curvature, reflector_edges_hpa,
              incident_airmass=sun, viewing_airmass=view,
              telluric_doppler_factor=T.(tel), solar_to_instrument_doppler_factor=T.(solar_to_instrument),
              telluric_offset_nm=T.(ref .* (1 .- tel)), solar_offset_nm=T.(ref .* (1 .- solar_to_instrument)))
end
