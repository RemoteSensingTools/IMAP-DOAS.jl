# Optional state rows (shift, solar wavelength, atmospheric velocity, K I width, relative
# SIF) as types, so the kernels compile only the wavelength transforms a window uses.

"""
    StateRow(row) / NoStateRow()

Row of an optional window state (shift, solar wavelength, atmospheric velocity,
potassium width, relative SIF) in the group state matrix, or its absence. The type carries the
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

"""
    sampled_absorption_wavelength(row, state, b, telluric, center) -> (absorption, δ)

Wavelength (nm, relative to the grid `center`) at which the gas optical depths
are sampled, and its relative change `δ = recession_delta(v)` for the residual
atmospheric velocity `v` (m/s) in `row` of sounding `b`: `absorption =
telluric + δ (telluric + center)`, the absolute telluric wavelength times
`1 + δ`. The change is added to the centred wavelength rather than applied as
a factor to the absolute one, whose Float32 spacing (6 × 10⁻⁵ nm near 760 nm)
is 24 times the 2.5 × 10⁻⁶ nm a velocity of 1 m/s moves it. Without that state
the absorption wavelength is the telluric wavelength itself and `δ = 0`.
"""
@inline sampled_absorption_wavelength(::NoStateRow,state,b,telluric,center) = (telluric,zero(telluric))
@inline function sampled_absorption_wavelength(r::StateRow,state,b,telluric,center)
    delta = recession_delta(state[r.row,b])
    return muladd(delta,telluric+center,telluric), delta
end
