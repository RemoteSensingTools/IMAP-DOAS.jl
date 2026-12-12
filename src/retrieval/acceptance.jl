# Which finished fits feed downstream products: SIF usability, walking priors,
# column ratios, potassium detection and model comparisons all ask the same
# predicate, so one policy decides acceptance everywhere.

"""
    FitAcceptance

Policy deciding whether a finished fit is accepted for downstream products.
Select it with the recipe key `solver.acceptance`. A policy implements
[`accepted_fit`](@ref IMAPDOAS.accepted_fit); [`ConvergedOnly`](@ref) and
[`DecrementBounded`](@ref) are provided, and [`ReducedChi2Ceiling`](@ref) adds
a reduced-χ² ceiling to either (recipe key `solver.acceptance_reduced_chi2_ceiling`).
"""
abstract type FitAcceptance end

"""
    ConvergedOnly()

Accept only fits whose solver reports `OE.BatchConverged`.
"""
struct ConvergedOnly <: FitAcceptance end

"""
Default bound of [`DecrementBounded`](@ref) on the Newton decrement √d², in
posterior standard deviations of the nonlinear states.
"""
const DEFAULT_DECREMENT_BOUND = 0.05

"""
    DecrementBounded(bound=DEFAULT_DECREMENT_BOUND)

Accept converged fits, and fits that stopped because no trial step lowered the
cost (`OE.BatchNoDescent`) while the remaining Gauss–Newton step is small:
its Newton decrement √d² is at most `bound` posterior standard deviations. Such
a fit sits at the precision floor of its working arithmetic. Fits that hit the
iteration limit or failed are never accepted.
"""
struct DecrementBounded <: FitAcceptance
    bound::Float64
    function DecrementBounded(bound::Real)
        isfinite(bound) && bound > 0 ||
            throw(ArgumentError("the acceptance decrement bound must be finite and positive, got $bound"))
        return new(Float64(bound))
    end
end
DecrementBounded() = DecrementBounded(DEFAULT_DECREMENT_BOUND)

"""
Default reduced-χ² ceiling of [`ReducedChi2Ceiling`](@ref). On the CUDA
Float32 orbit 58704a run of the capped 771 nm recipe (52,577 converged fits),
the converged reduced χ² has its 99.8th percentile at 1.94 and only 18 fits
between 2 and 5; above that lies a sparse tail of up to 646 (dark-ocean scenes
with the O₂ scale at its lower bound among them). The ceiling sits five times
above the bulk and clears the broader bulk of the heritage 757 nm window (99th
percentile 5.8). CO₂ bands, whose bulk runs higher (median 3–4, 90th
percentile 14–16), should set `solver.acceptance_reduced_chi2_ceiling`.
"""
const DEFAULT_REDUCED_CHI2_CEILING = 10.0

"""
    ReducedChi2Ceiling(policy, ceiling=DEFAULT_REDUCED_CHI2_CEILING)

Accept a fit only when `policy` accepts it and its reduced χ² (`chi2`, the
squared noise-weighted residual per measurement degree of freedom) is at most
`ceiling`. Under a finite ceiling a fit without a finite reduced χ² is
rejected. Line-screen trials report no χ²; for them only `policy` decides.
`ceiling = Inf` keeps `policy`'s decision. Wrapping a ceiling in another keeps
the lower one. The ceiling is a screen for gross model failure, not a quality
filter; inspect residual structure separately.
"""
struct ReducedChi2Ceiling{P<:FitAcceptance} <: FitAcceptance
    policy::P
    ceiling::Float64
    function ReducedChi2Ceiling(policy::P, ceiling::Real) where {P<:FitAcceptance}
        !isnan(ceiling) && ceiling > 0 ||
            throw(ArgumentError("the acceptance reduced-χ² ceiling must be positive, got $ceiling"))
        return new{P}(policy,Float64(ceiling))
    end
end
ReducedChi2Ceiling(policy::FitAcceptance) = ReducedChi2Ceiling(policy,DEFAULT_REDUCED_CHI2_CEILING)
ReducedChi2Ceiling(policy::ReducedChi2Ceiling, ceiling::Real) = ReducedChi2Ceiling(policy.policy,min(policy.ceiling,ceiling))

"""Fit-acceptance policy of a recipe without `solver.acceptance`."""
const DEFAULT_FIT_ACCEPTANCE = ReducedChi2Ceiling(DecrementBounded())

"""
    accepted_fit(policy, status::OE.BatchFitStatus, newton_decrement, reduced_chi2)

Whether a fit with solver `status`, Newton decrement √d² (in posterior
standard deviations; NaN where the solver reports none) and reduced χ²
(`nothing` for a line-screen trial, which reports none) is accepted.
"""
accepted_fit(::ConvergedOnly, status::OE.BatchFitStatus, newton_decrement::Real, reduced_chi2) = status == OE.BatchConverged
accepted_fit(policy::DecrementBounded, status::OE.BatchFitStatus, newton_decrement::Real, reduced_chi2) =
    status == OE.BatchConverged || (status == OE.BatchNoDescent && newton_decrement <= policy.bound)
accepted_fit(policy::ReducedChi2Ceiling, status::OE.BatchFitStatus, newton_decrement::Real, reduced_chi2) =
    accepted_fit(policy.policy,status,newton_decrement,reduced_chi2) && below_ceiling(reduced_chi2,policy.ceiling)
below_ceiling(reduced_chi2::Real, ceiling) = isinf(ceiling) || reduced_chi2 <= ceiling
below_ceiling(::Nothing, ceiling) = true

"""Name of a fit-acceptance policy in recipes and products."""
acceptance_name(::Type{ConvergedOnly}) = "converged_only"
acceptance_name(::Type{DecrementBounded}) = "decrement_bounded"
acceptance_name(policy::Union{ConvergedOnly,DecrementBounded}) = acceptance_name(typeof(policy))
acceptance_name(policy::ReducedChi2Ceiling) = acceptance_name(policy.policy)

"""Fit-acceptance policy constructors accepted by the recipe key `solver.acceptance`."""
const FIT_ACCEPTANCES = label_table(acceptance_name, (ConvergedOnly, DecrementBounded))

# Recipe keys of the policy's parameters, read from the `[solver]` table.
acceptance_keys(::Type{ConvergedOnly}) = ()
acceptance_keys(::Type{DecrementBounded}) = ("acceptance_decrement_bound",)
acceptance_from(::Type{ConvergedOnly}, table) = ConvergedOnly()
acceptance_from(::Type{DecrementBounded}, table) =
    DecrementBounded(Float64(get(table,"acceptance_decrement_bound",DEFAULT_DECREMENT_BOUND)))

"""Recipe keys of every fit-acceptance policy's parameters."""
const ACCEPTANCE_PARAMETER_KEYS = Tuple(unique(key for policy in values(FIT_ACCEPTANCES) for key in acceptance_keys(policy)))

"""Recipe key of the reduced-χ² ceiling, which applies to every policy."""
const REDUCED_CHI2_CEILING_KEY = "acceptance_reduced_chi2_ceiling"

function parse_acceptance(table)
    policy = choice(FIT_ACCEPTANCES,get(table,"acceptance",acceptance_name(DEFAULT_FIT_ACCEPTANCE)),"solver.acceptance")
    allowed = acceptance_keys(policy)
    for key in ACCEPTANCE_PARAMETER_KEYS
        key in allowed || !haskey(table,key) ||
            throw(ArgumentError("solver.$key does not apply to solver.acceptance = $(repr(acceptance_name(policy())))"))
    end
    ceiling = get(table,REDUCED_CHI2_CEILING_KEY,DEFAULT_REDUCED_CHI2_CEILING)
    ceiling isa Real && !(ceiling isa Bool) || throw(ArgumentError("solver.$REDUCED_CHI2_CEILING_KEY must be a number (inf for none)"))
    return ReducedChi2Ceiling(acceptance_from(policy,table),ceiling)
end

acceptance_description(policy::ConvergedOnly) = acceptance_name(policy)
acceptance_description(policy::DecrementBounded) = "$(acceptance_name(policy)) (√d² ≤ $(policy.bound) σ)"
acceptance_description(policy::ReducedChi2Ceiling) = "$(acceptance_description(policy.policy)), reduced χ² ≤ $(policy.ceiling)"

"""Product attributes recording a fit-acceptance policy."""
acceptance_attributes(policy::ConvergedOnly) = ("fit_acceptance"=>acceptance_name(policy),)
acceptance_attributes(policy::DecrementBounded) =
    ("fit_acceptance"=>acceptance_name(policy), "fit_acceptance_decrement_bound"=>policy.bound)
acceptance_attributes(policy::ReducedChi2Ceiling) =
    (acceptance_attributes(policy.policy)..., "fit_acceptance_reduced_chi2_ceiling"=>policy.ceiling)
