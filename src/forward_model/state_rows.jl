# Optional state rows (shift, solar wavelength, K I width, relative SIF) as types, so the
# kernels compile only the wavelength transforms a window uses.

"""
    StateRow(row) / NoStateRow()

Row of an optional window state (shift, solar wavelength, potassium width,
relative SIF) in the group state matrix, or its absence. The type carries the
choice, so the kernels compile only the branch a window uses. `row` is an index
position and reaches the device as `Int32`.
"""
struct StateRow
    row::Int32
end
StateRow(row::Integer) = StateRow(Int32(row))
struct NoStateRow end
const OptionalStateRow = Union{StateRow,NoStateRow}

# Detector wavelength shift in nm; zero without a shift state.
@inline shift_nm(::NoStateRow,state,b,::Type{T}) where T = zero(T)
@inline shift_nm(r::StateRow,state,b,::Type{T}) where T = pm_to_nm(state[r.row,b],T)

# Solar wavelength and its relative change δ; the unstretched wavelength without a solar state.
@inline stretched_solar_wavelength(::NoStateRow,kind,state,b,unstretched,center) = (unstretched,zero(unstretched))
@inline function stretched_solar_wavelength(r::StateRow,kind,state,b,unstretched,center)
    delta = solar_wavelength_delta(kind,state[r.row,b])
    # Preserve a small coordinate through subtraction of the reference wavelength.
    return muladd(delta,unstretched+center,unstretched), delta
end
