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

"""
Kinds of generated linear coefficient. Each kind has a product label
(`linear_term_label`, the `kind` written for the term) and a unit
(`linear_term_unit`, which may depend on the window's fit space). A new kind
of linear term adds a subtype and these two methods.
"""
abstract type LinearTerm end
"""Detector-polynomial continuum coefficient `P0, P1, …` (radiance, or log radiance in a log fit space)."""
struct ContinuumTerm <: LinearTerm end
"""Amplitude of a linear fluorescence emission (SIF)."""
struct EmissionTerm <: LinearTerm end
"""Area of the K I D1 emission line, radiance × nm."""
struct PotassiumAreaTerm <: LinearTerm end
"""Additive detector offset of a declared detector interval."""
struct DetectorOffsetTerm <: LinearTerm end

linear_term_label(::ContinuumTerm) = "continuum_polynomial"
linear_term_label(::EmissionTerm) = "emission"
linear_term_label(::PotassiumAreaTerm) = POTASSIUM_AREA_TERM
linear_term_label(::DetectorOffsetTerm) = "detector_offset"

"""Unit label of a linear coefficient that multiplies a radiance-valued basis column."""
const RADIANCE_COEFFICIENT_UNIT = "radiance_coefficient"
linear_term_unit(::LinearTerm, fit_space) = RADIANCE_COEFFICIENT_UNIT
linear_term_unit(::PotassiumAreaTerm, fit_space) = "radiance_nm"
linear_term_unit(::ContinuumTerm, ::RadianceSpace) = RADIANCE_COEFFICIENT_UNIT
linear_term_unit(::ContinuumTerm, ::LogRadianceSpace) = "log_continuum_coefficient"

"""
    linear_terms(group)

The generated linear coefficients of `group` in solver order: per window, the
continuum polynomial orders, the linear emission amplitude, the potassium
line area and the detector offsets. Each term has its `name`, the product
label `kind` and `unit` of its `LinearTerm` type (taken where the type is
known, so the records stay concrete) and the `window` that owns it.
"""
linear_term(name, term::LinearTerm, window::Window) =
    (; name, kind=linear_term_label(term), unit=linear_term_unit(term, window.fit_space), window=window.id)
emission_terms(::NoEmission,w) = ()
emission_terms(::Union{ApparentSIF,SurfaceSIF},w) = (linear_term(sif_term_name(w.id),EmissionTerm(),w),)
line_terms(::Nothing,w) = ()
line_terms(::PotassiumLine,w) = (linear_term(potassium_area_term_name(w.id),PotassiumAreaTerm(),w),)

function linear_terms(group)
    terms = @NamedTuple{name::String,kind::String,unit::String,window::String}[]
    for v in group
        w = v.window
        append!(terms,[linear_term(continuum_term_name(w.id,k),ContinuumTerm(),w) for k in 0:w.degree])
        append!(terms,emission_terms(linear_emission_plane(w),w))
        append!(terms,line_terms(w.potassium,w))
        append!(terms,(linear_term("$(w.id).$(offset.id)",DetectorOffsetTerm(),w) for offset in w.detector_offsets))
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
