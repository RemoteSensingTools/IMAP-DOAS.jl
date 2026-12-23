# The `Recipe` type: windows, states, spectroscopy, solar source, solver and the
# policies (Jacobian, interpolation, acceptance) of a science recipe.

struct RecipeSnapshot
    text::String
    directory::String
    path::Union{Nothing,String}
end

"""
    Recipe(table::AbstractDict; directory=pwd())

Construct a version-1 scientific recipe from a dictionary with TOML keys.
Resolve relative spectroscopy and solar line-list files from `directory`.
"""
struct Recipe{W,S,A,L<:SolarSource,R<:AbstractRadiativeTransfer,J<:NonlinearJacobian,I<:SpectralInterpolant,
              K<:AA.AbstractSpectralInterpolation,F<:FitAcceptance}
    windows::W
    states::S
    algorithm::A
    spectroscopy::Dict{String,SpectroscopyBinding}
    solar::L
    detection::Dict{String,PotassiumDetection}
    snapshot::Union{Nothing,RecipeSnapshot}
    radiative_transfer::R
    column_ratios::Vector{ColumnRatio}
    cloud_screen::Union{Nothing,IDPCloudScreen}
    # Requested nonlinear Jacobian; see `nonlinear_jacobian` for the one used.
    nonlinear_jacobian::J
    # Interpolation of spectra evaluated at shifted or stretched wavelengths.
    spectral_interpolant::I
    # Interpolation of ABSCO tables in wavenumber onto the absorption grid.
    absco_interpolation::K
    # Which finished fits downstream products accept; see `accepted_fit`.
    acceptance::F
    function Recipe{W,S,A,L,R}(w,s,a,p,l,d,snap,rt,ratios,cloud,jacobian::J=AnalyticJacobian(),
                               interpolant::I=DEFAULT_SPECTRAL_INTERPOLANT,
                               absco::K=DEFAULT_ABSCO_INTERPOLATION,
                               acceptance::F=DEFAULT_FIT_ACCEPTANCE) where {W,S,A,L<:SolarSource,R<:AbstractRadiativeTransfer,
                                                                            J<:NonlinearJacobian,I<:SpectralInterpolant,
                                                                            K<:AA.AbstractSpectralInterpolation,F<:FitAcceptance}
        return new{W,S,A,L,R,J,I,K,F}(w,s,a,p,l,d,snap,rt,ratios,cloud,jacobian,interpolant,absco,acceptance)
    end
end

Recipe(w::W,s::S,a::A,p,l::L,d,snap,rt::R,ratios,cloud,jacobian::NonlinearJacobian=AnalyticJacobian(),
       interpolant::SpectralInterpolant=DEFAULT_SPECTRAL_INTERPOLANT,
       absco::AA.AbstractSpectralInterpolation=DEFAULT_ABSCO_INTERPOLATION,
       acceptance::FitAcceptance=DEFAULT_FIT_ACCEPTANCE) where {W,S,A,L<:SolarSource,R<:AbstractRadiativeTransfer} =
    Recipe{W,S,A,L,R}(w,s,a,p,l,d,snap,rt,ratios,cloud,jacobian,interpolant,absco,acceptance)
Recipe(w,s,a,p,l,d,snap,rt) = Recipe(w,s,a,p,l,d,snap,rt,ColumnRatio[],nothing)
Recipe{W,S,A,L,R}(w,s,a,p,l,d,snap,rt) where {W,S,A,L<:SolarSource,R<:AbstractRadiativeTransfer} =
    Recipe{W,S,A,L,R}(w,s,a,p,l,d,snap,rt,ColumnRatio[],nothing)

Recipe(windows,states,algorithm,spectroscopy,solar,detection) =
    Recipe(windows,states,algorithm,spectroscopy,solar,detection,nothing)

Recipe(windows,states,algorithm,spectroscopy,solar,detection,snapshot) =
    Recipe(windows,states,algorithm,convert(Dict{String,SpectroscopyBinding},spectroscopy),solar,detection,snapshot,NonScattering())

Recipe{W,S,A,L}(windows,states,algorithm,spectroscopy,solar,detection,snapshot=nothing) where {W,S,A,L<:SolarSource} =
    Recipe{W,S,A,L,NonScattering}(windows,states,algorithm,spectroscopy,solar,detection,snapshot,NonScattering())

Recipe{W,S,A,L,NonScattering}(windows,states,algorithm,spectroscopy,solar,detection,snapshot=nothing) where {W,S,A,L<:SolarSource} =
    Recipe{W,S,A,L,NonScattering}(windows,states,algorithm,spectroscopy,solar,detection,snapshot,NonScattering())
# A complete recipe type rebuilds a recipe with every policy it names: the
# Jacobian, the spectral and ABSCO interpolation (singletons, taken from the
# type) and the fit-acceptance policy, whose parameters are not part of the type
# and are passed with the snapshot. First-guess sources are carried by `states`.
# Column ratios and the cloud screen are not part of the type and start empty.
Recipe{W,S,A,L,NonScattering,J,I,K,F}(windows,states,algorithm,spectroscopy,solar,detection,snapshot,acceptance::F) where
        {W,S,A,L<:SolarSource,J<:NonlinearJacobian,I<:SpectralInterpolant,K<:AA.AbstractSpectralInterpolation,F<:FitAcceptance} =
    Recipe{W,S,A,L,NonScattering}(windows,states,algorithm,spectroscopy,solar,detection,snapshot,NonScattering(),
                                  ColumnRatio[],nothing,J.instance,I.instance,K.instance,acceptance)
# Shorter rebuilds of a complete type would have to invent the acceptance policy.
Recipe{W,S,A,L,NonScattering,J,I,K,F}(windows,states,algorithm,spectroscopy,solar,detection,snapshot=nothing) where
        {W,S,A,L<:SolarSource,J<:NonlinearJacobian,I<:SpectralInterpolant,K<:AA.AbstractSpectralInterpolation,F<:FitAcceptance} =
    throw(ArgumentError("rebuilding a recipe from its type needs the snapshot and the fit-acceptance policy: " *
                        "typeof(recipe)(windows, states, algorithm, spectroscopy, solar, detection, snapshot, recipe.acceptance)"))

Recipe(windows,states,algorithm,spectroscopy,solar) =
    Recipe(windows,states,algorithm,spectroscopy,solar,Dict{String,PotassiumDetection}())

Recipe(windows, states, algorithm, spectroscopy) =
    Recipe(windows, states, algorithm, spectroscopy, PreparedSolar())

"""The gases a recipe uses: the fixed absorbers of its windows and the species of its gas states."""
recipe_gases(recipe::Recipe) = union((w.fixed_gases for w in recipe.windows)...,
                                     [s.species for s in recipe.states if s.kind isa GasProfileState])

"""Resolve the named states in the order declared by a window."""
function window_states(recipe::Recipe, window::Window)
    return Tuple(only(state for state in recipe.states if state.id == id) for id in window.states)
end

function validate_window_states(window, states)
    validate_window_options(window)
    path = "windows.$(window.id)"
    relative_count = count(s -> s.kind isa RelativeSIF, states)
    if window.fit_space isa LogRadianceSpace
        relative_count == (window.emission isa ApparentSIF ? 1 : 0) ||
            throw(ArgumentError("$path.log_radiance requires one relative_sif state for apparent emission and zero for no emission"))
    elseif relative_count > 0
        throw(ArgumentError("$path.relative_sif requires fit_space = \"log_radiance\" and apparent emission"))
    end
    window.path isa DirectSun && any(s -> s.kind isa ReflectorPressure, states) &&
        throw(ArgumentError("$path.direct_sun has no reflecting boundary"))
    if any(s -> effective_oxygen_path(s.kind), states)
        "O2" in window.fixed_gases && all(in(("O2","H2O")),window.fixed_gases) ||
            throw(ArgumentError("$path effective O₂ path pressure requires fixed O₂ and allows fixed H₂O"))
    end
    isnothing(window.potassium) && any(s -> s.kind isa PotassiumWidth,states) &&
        throw(ArgumentError("$path needs a potassium line for its fitted width"))
    for kind in (Shift, SolarWavelengthState, ResidualAtmosphericVelocity, ReflectorPressure, PotassiumWidth)
        count(state -> state.kind isa kind, states) <= 1 ||
            throw(ArgumentError("$path contains multiple $kind states"))
    end
    calibration = [state.kind.order for state in states if state.kind isa WavelengthCalibration]
    allunique(calibration) || throw(ArgumentError("$path contains duplicate wavelength calibration orders"))
    if !isempty(calibration)
        all(state -> !(state.kind isa Shift) || (isfinite(state.lower) && isfinite(state.upper)),states) ||
            throw(ArgumentError("$path needs finite common shift bounds with wavelength calibration terms"))
    end
    gases = filter(state -> state.kind isa GasProfileState, states)
    shifts_absorption_wavelength(states) && isempty(gases) && isempty(window.fixed_gases) &&
        throw(ArgumentError("$path needs a fixed or fitted gas for its atmospheric velocity"))
    for species in unique(s.species for s in gases if s.kind isa ProfileMode)
        modes = filter(s->s.species==species && s.kind isa ProfileMode,gases)
        # Distinct sub-bases on disjoint pressure intervals are independent.
        for basis in unique(s.kind.basis for s in modes)
            active = filter(s->s.kind.basis===basis,modes)
            U = basis.vectors[:,[s.kind.index for s in active]]
            valid_mode_box(U,[s.lower for s in active],[s.upper for s in active]) ||
                throw(ArgumentError("$path active mode bounds allow negative gas VMR"))
        end
    end
    absorbing = union(window.fixed_gases,[s.species for s in gases])
    for name in absorbing
        isotope = isotope_for_id(name)
        if !isnothing(isotope) && gas_id(isotope.gas) in absorbing
            throw(ArgumentError("$path uses both $name and its whole-molecule absorber $(gas_id(isotope.gas))"))
        end
    end
    if !isempty(gases) && any(state -> state.kind isa ReflectorPressure, states)
        throw(ArgumentError("$path: a fitted reflecting boundary currently requires fixed gas profiles"))
    end

    for (index, gas) in pairs(gases)
        species = gas.species
        species in window.fixed_gases && throw(ArgumentError("$path both fixes and fits $species"))
        lower, upper = gas.pressure_hpa
        for other in gases[1:index-1]
            other.species == species || continue
            if gas.kind isa ArchivedOCOSubcolumn || other.kind isa ArchivedOCOSubcolumn
                gas.kind isa ArchivedOCOSubcolumn && other.kind isa ArchivedOCOSubcolumn ||
                    throw(ArgumentError("$path mixes archive OCO and physical pressure groups for $species"))
                lo, hi = gas.kind.fractions
                other_lo, other_hi = other.kind.fractions
                max(lo,other_lo) < min(hi,other_hi) &&
                    throw(ArgumentError("$path has overlapping OCO pressure group interiors for $species"))
                continue
            end
            if gas.kind isa ProfileMode && other.kind isa ProfileMode && gas.kind.basis === other.kind.basis
                gas.kind.index != other.kind.index || throw(ArgumentError("$path repeats a profile mode"))
                continue
            end
            other_lower, other_upper = other.pressure_hpa
            if max(lower, other_lower) < min(upper, other_upper)
                throw(ArgumentError("$path has overlapping pressure groups for $species"))
            end
        end
    end
    return nothing
end
