# Per-state terms shared by the forward model and its analytic Jacobian.
#
# Each window state contributes one term, chosen by dispatch on its kind. The
# forward kernel folds the window's optical-depth terms (`depth_term`) into the
# vertical optical depth, and the Jacobian kernel differentiates the radiance
# with respect to every term (`radiance_term`). Both unroll a heterogeneous
# tuple of isbits terms, so a new state kind adds a term type and its methods
# without changing either kernel. The integer fields of the terms are index
# positions (state rows and coefficient columns) and reach the device as Int32.

"""
    StateSlot(column, position, calibration)

Indices of one window state for its `RadianceTerm`: its column among the
window's states, which also indexes its gas optical-depth coefficients; its row
in the group state matrix; and its order among the window's wavelength
calibration states (zero for other kinds). All are `Int32`, as they reach the
device.
"""
struct StateSlot
    column::Int32
    position::Int32
    calibration::Int32
end
StateSlot(column::Integer,position::Integer,calibration::Integer) = StateSlot(Int32(column),Int32(position),Int32(calibration))

"""
    RadianceTerm

Derivative of the fine-grid radiance with respect to one window state, as an
isbits value passed to the radiance kernel. A term defines
`radiance_derivative(term, J, s, d) -> (reflected, emitted)`, the derivative of
the reflected beam (before the continuum weights) and of the emission columns
(already weighted), from the kernel arrays `J`, the sample `s` of
`radiance_basis!` and the shared slopes `d` of `derivative_context`.
"""
abstract type RadianceTerm end

"""
    radiance_term(kind::StateKind, slot::StateSlot) -> Union{RadianceTerm,Nothing}

The term of `radiance_derivatives!` for a state of `kind` at `slot`, or
`nothing` without an analytic derivative. A new state kind defaults to
`nothing`, so recipes that use it fit with finite differences until it
defines a term.
"""
radiance_term(::StateKind,slot::StateSlot) = nothing

"""Slot used only to ask whether a kind has a term."""
const PROBE_SLOT = StateSlot(1,1,1)

"""
The relative fluorescence offset. It enters only the log-radiance offset, so
its radiance derivative is zero and `offset_derivative!` adds its column.
"""
struct RelativeSIFTerm <: RadianceTerm end
"""A linear multiplier of a gas optical-depth column (`column` of the coefficients), with its state row."""
struct GasTerm <: RadianceTerm
    column::Int32
    position::Int32
end
"""A logarithmic multiplier of a gas optical-depth column, with its state row."""
struct LogGasTerm <: RadianceTerm
    column::Int32
    position::Int32
end
"""The reflecting-layer pressure, with its state row."""
struct PressureTerm <: RadianceTerm
    position::Int32
end
"""A detector wavelength shift in pm."""
struct ShiftTerm <: RadianceTerm end
"""A wavelength calibration coefficient in pm, with its calibration basis column."""
struct CalibrationTerm <: RadianceTerm
    calibration::Int32
end
"""A solar wavelength state (stretch or residual velocity), with its state row."""
struct SolarTerm <: RadianceTerm
    position::Int32
end
"""The Lorentz half-width of the potassium line in pm."""
struct WidthTerm <: RadianceTerm end
"""A residual atmospheric velocity in m/s, which moves the gas optical depths, with its state row."""
struct AtmosphericVelocityTerm <: RadianceTerm
    position::Int32
end

radiance_term(::RelativeSIF,slot::StateSlot) = RelativeSIFTerm()
radiance_term(::Union{GasScale,ArchivedOCOSubcolumn,ProfileMode},slot::StateSlot) = GasTerm(slot.column,slot.position)
radiance_term(::GasLogScale,slot::StateSlot) = LogGasTerm(slot.column,slot.position)
radiance_term(::ReflectorPressure,slot::StateSlot) = PressureTerm(slot.position)
radiance_term(::Shift,slot::StateSlot) = ShiftTerm()
radiance_term(::WavelengthCalibration,slot::StateSlot) = CalibrationTerm(slot.calibration)

"""Order of a wavelength calibration state among the window's calibration states; zero for other kinds."""
calibration_slot(::StateKind,m,states) = 0
calibration_slot(::WavelengthCalibration,m,states) = count(k -> states[k].kind isa WavelengthCalibration,1:m)
radiance_term(::SolarWavelengthState,slot::StateSlot) = SolarTerm(slot.position)
radiance_term(::PotassiumWidth,slot::StateSlot) = WidthTerm()
radiance_term(::ResidualAtmosphericVelocity,slot::StateSlot) = AtmosphericVelocityTerm(slot.position)

"""
    depth_term(kind, slot) -> Union{RadianceTerm,Nothing}

The forward-model optical-depth term of a state of `kind` at `slot`, applied by
`add_optical_depth`, or `nothing` for a state that does not change the vertical
optical depth. Gas multipliers and the reflecting-layer pressure use their
`radiance_term`.
"""
depth_term(::StateKind,slot::StateSlot) = nothing
depth_term(kind::Union{GasScale,GasLogScale,ArchivedOCOSubcolumn,ProfileMode,ReflectorPressure},slot::StateSlot) =
    radiance_term(kind,slot)

"""
    window_terms(term, states, pos) -> Tuple

The terms `term(kind, slot)` of a window's `states`, without `nothing`.
`pos(s)` is the row of state `s` in the group state matrix.
"""
# Built by recursion over the state tuple, so each term type is inferred from
# its state's type rather than from a union over the tuple's elements.
window_terms(term,states::Tuple,pos) = state_terms(term,pos,states,1,states...)
window_terms(term,states,pos) = window_terms(term,Tuple(states),pos)
state_terms(term,pos,states,m) = ()
function state_terms(term,pos,states,m,s,rest...)
    t = term(s.kind,StateSlot(m,pos(s),calibration_slot(s.kind,m,states)))
    return prepend_term(t,state_terms(term,pos,states,m+1,rest...))
end
prepend_term(::Nothing,terms) = terms
prepend_term(t,terms) = (t,terms...)
