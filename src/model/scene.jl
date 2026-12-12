# `SpectralScene`: the prepared windows of one sounding grouped for joint fits, and the
# `InvalidSounding` outcome of a sounding that cannot be fitted.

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
"""Construct a detector-by-fine-grid quadrature matrix from an instrument operator."""
function response_matrix end
to_backend(::CPU, a) = a
