# The design of a fit group: the linear coefficients (continuum, SIF, K I area, detector
# offsets) with their names, and the stacking of window designs into the solver's matrix.

function ordered_states(group::Tuple)
    states = reduce((a,b) -> (a...,b...),map(w -> w.states,group);init=())
    # State IDs deduplicate at runtime. Keep the possible concrete state types
    # from the prepared windows even when the vector's length varies.
    element = Union{map(typeof,states)...}
    return unique!(s -> s.id,collect(element,states))
end

function ordered_states(group)
    return unique!(s -> s.id,State[s for w in group for s in w.states])
end

# Names of the generated linear coefficients, `<window id>.<term>`: the
# continuum orders `P0, P1, …`, the fluorescence amplitude and the potassium
# line area. Products, product readers and detector-offset validation use
# these names, so they are written only here.
const SIF_TERM = "sif"
const POTASSIUM_AREA_TERM = "potassium_area"
continuum_term_name(id,k) = "$id.P$k"
sif_term_name(id) = "$id.$SIF_TERM"
potassium_area_term_name(id) = "$id.$POTASSIUM_AREA_TERM"
is_potassium_area_term(name) = endswith(name,"."*POTASSIUM_AREA_TERM)

"""
    linear_terms(group)

The generated linear coefficients of `group` in solver order: per window, the
continuum polynomial orders, the linear emission amplitude, the potassium
line area and the detector offsets. Each term has its `name`, the product
label of its `kind` and the `window` that owns it.
"""
emission_terms(::NoEmission,id) = ()
emission_terms(::Union{ApparentSIF,SurfaceSIF},id) = ((name=sif_term_name(id),kind="emission",window=id),)
line_terms(::Nothing,id) = ()
line_terms(::PotassiumLine,id) = ((name=potassium_area_term_name(id),kind="potassium_area",window=id),)

function linear_terms(group)
    terms = @NamedTuple{name::String,kind::String,window::String}[]
    for w in group
        id = w.window.id
        append!(terms,[(name=continuum_term_name(id,k),kind="continuum_polynomial",window=id) for k in 0:w.window.degree])
        append!(terms,emission_terms(linear_emission_plane(w.window),id))
        append!(terms,line_terms(w.window.potassium,id))
        append!(terms,((name="$id.$(offset.id)",kind="detector_offset",window=id) for offset in w.window.detector_offsets))
    end
    return terms
end

function layout(group)
    states = ordered_states(group)
    linear = [term.name for term in linear_terms(group)]
    any(s -> s.id in linear,states) && throw(ArgumentError("a state ID collides with a generated continuum or emission coefficient"))
    linear,states
end
window_designs(group,states,backend,cols) =
    window_designs(group,String[s.id for s in states],backend,cols)
window_designs(group,ids::Vector{String},backend,cols) = map(w->window_design(w,ids,backend,cols),group)

group_design(group,states,backend,cols;affine_offset=false) =
    group_design(window_designs(group,states,backend,cols),group,backend;affine_offset)

# Detector offsets depend only on the shared detector wavelengths of `group`.
detector_offset_shapes(group,backend) = map(group) do w
    isempty(w.window.detector_offsets) && return nothing
    to_backend(backend,eltype(w.detector_offset_nm)[shape_at(o.shape,d) for d in w.detector_nm, o in w.window.detector_offsets])
end

# Write a window's detector offset columns after column `c`; return their number.
write_detector_offsets!(D,::Nothing,r,n,c) = 0
function write_detector_offsets!(D,offset,r,n,c)
    nterms = size(offset,2)
    @views D[r+1:r+n,c+1:c+nterms,:] .= reshape(offset,n,nterms,1)
    return nterms
end

# Write one window's detector basis, detector offsets and affine offset to the
# group design at row offset `r` and column offset `c`; return the next column.
function write_block!(D,block,offset,design,θ,r,c,affine_offset)
    n,p,_ = size(block)
    @views D[r+1:r+n,c+1:c+p,:] .= block
    p += write_detector_offsets!(D,offset,r,n,c+p)
    if affine_offset
        affine_offset!(view(D,r+1:r+n,size(D,2),:),design,θ)
    end
    return c + p
end

struct GroupDesign{D,O}
    designs::D
    offsets::O
    affine_offset::Bool
end

group_design(designs,group,backend;affine_offset=false) =
    GroupDesign(designs,detector_offset_shapes(group,backend),affine_offset)

(group::GroupDesign)(D,θ) = write_group_design!(D,group,θ,nothing)

# During line search the batched solver passes `trial` (status and acceptance
# per sounding), so the detector response can skip soundings that have settled.
OE.batch_trial_design!(group::GroupDesign,D,θ,trial) = write_group_design!(D,group,θ,trial)

function write_group_design!(D,group::GroupDesign,θ,trial)
    fill!(D,0)
    r,c = 0,0
    for (design,offset) in zip(group.designs,group.offsets)
        block = trial_window_basis!(design,θ,trial)
        c = write_block!(D,block,offset,design,θ,r,c,group.affine_offset)
        r += size(block,1)
    end
    return D
end

"""Simulate physical radiance for a fit group. Coefficients use the order printed by inspect."""
function simulate(scene::SpectralScene,coefficients,state;group=1,sounding=1)
    windows = scene.groups[group]
    linear,states = layout(windows)
    length(coefficients)==length(linear) && length(state)==length(states) || throw(DimensionMismatch("state layout"))
    T = eltype(first(windows).y)
    p = length(linear)
    D = zeros(T,sum(w->length(w.detector_offset_nm),windows),p+1,1)
    # Subtract the fitted origins in Float64 before rounding to the working precision.
    fitted = T.(fitted_state(states,Float64.(state)))
    group_design(windows,states,CPU(),sounding:sounding;affine_offset=true)(D,reshape(fitted,:,1))
    modeled = @views D[:,1:p,1]*coefficients + D[:,end,1]
    r = 0
    for window in windows
        n = length(window.detector_offset_nm)
        @views modeled[r+1:r+n] .= detector_radiance(window.window.fit_space,modeled[r+1:r+n])
        r += n
    end
    modeled
end
