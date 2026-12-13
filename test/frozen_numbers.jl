# Frozen numbers, tier 1 of the regression benchmark (docs/src/regression.md):
# the CPU forward designs, analytic Jacobians and fits of the fixture families
# keep the values recorded in references/frozen_numbers.toml.
#
# - Bitwise, on a platform the reference was recorded on. Rounding depends on
#   the Julia version, the CPU's vector width and the optimization level
#   (-O1 and -O2 differ in the last bits of most designs), so the reference
#   holds one table of SHA-256 digests per platform; elsewhere the bitwise
#   check is reported as skipped (broken) and the checks below still run.
# - On any platform: a weighted sum of every design and Jacobian array within
#   `FROZEN_FINGERPRINT_ULPS` rounding units of the recorded one; every Float64
#   fit against the recorded Float64 fit in posterior σ; every Float32 fit
#   against the Float64 fit of the same run.
#
# Record a deliberate change, and say in the commit why the numbers moved:
#
#     julia --project=. test/tools/record_frozen_numbers.jl
#
# test/tools/bitwise_dump.jl dumps the same entries as whole arrays, to show
# which ones changed between two source trees.
using IMAPDOAS, LinearAlgebra, Test, TOML
using SHA: SHA256_CTX, digest!, update!
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

const FROZEN_REFERENCE = joinpath(@__DIR__, "references", "frozen_numbers.toml")
"""Layout version of the reference file; a change of layout must record the reference again."""
const FROZEN_FORMAT = 2
"""Environment variable naming a file to which the test writes what it computed (used by the recorder)."""
const FROZEN_RECORD_VARIABLE = "IMAPDOAS_FROZEN_RECORD"
"""The command that records the reference, quoted in failure messages."""
const FROZEN_RECORD_COMMAND = "julia --project=. test/tools/record_frozen_numbers.jl"
"""How to accept a deliberate change, appended to every failure message."""
const FROZEN_ACCEPT = "If the change is intended, record the reference with `$FROZEN_RECORD_COMMAND` " *
                      "and say in the commit why the numbers moved (AGENTS.md, \"Refactors keep the numbers\")."
"""
Largest change of a Float64 fit from the reference, in posterior σ (state) and
relative (posterior σ). Between -O1, -O2 and AVX2 code on one machine the
largest differences are 1.8e-12σ in the state and 1.3e-14 in σ, 5,000 and
700,000 times below. A fitted state near one moves by 2.6e-9σ per rounding
unit (the rich window's solar stretch), so changes of a few units pass here
and are caught by the bitwise check.
"""
const FROZEN_FLOAT64_SIGMA = 1e-8
"""
Largest difference of a fingerprint (a weighted sum of an array) from the
reference, in rounding units of the array's precision times the sum of the
absolute weighted values. Between -O1, -O2 and AVX2 code the largest is 1.2.
"""
const FROZEN_FINGERPRINT_ULPS = 100
"""Weights of a fingerprint: 0.5 plus the fractional part of `i` times this step (the golden ratio's), for element `i`."""
const FINGERPRINT_WEIGHT_STEP = 0.6180339887498949
"""
Largest relative difference of a Float32 fit's posterior σ from the Float64
fit's. Measured over the extended cases: at most 1.2e-5 (the velocity σ of
the atmospheric-velocity case with a separate surface column), so the bound
leaves a margin of eight.
"""
const FLOAT32_SIGMA_RTOL = 1e-4
"""
Cases whose Float32 fit may stop as `no_descent` (at its lowest-cost state,
when no trial lowers the Float32 cost beyond its resolution) where the
Float64 fit converges. Their states must still agree within the tolerance,
and their acceptance must be the same.
Every other Float32 fit must end with the status of its Float64 fit.
"""
const FLOAT32_RESOLUTION_STOPS = ("atmospheric velocity with a separate surface column",)
"""Linear coefficients of the Jacobian evaluation: from `FROZEN_COEFFICIENT_FIRST` down by `FROZEN_COEFFICIENT_SPAN`."""
const FROZEN_COEFFICIENT_FIRST = 0.85
const FROZEN_COEFFICIENT_SPAN = 0.84
"""Added per sounding to the coefficients of a stacked Jacobian, so that the soundings differ."""
const FROZEN_COEFFICIENT_STEP = 0.01

"""
The fixture cases: name => precision -> (recipe, scene[, state]), every case
of `analytic_jacobian_cases` (each state kind, emission, placement, fit space
and continuum basis once).
"""
frozen_cases() = analytic_jacobian_cases()
"""
Precisions of the frozen designs: the production precision Float32, whose
compilation the suite shares with float32_purity.jl (runtests.jl runs both
files on one worker). The Float64 fits, whose modeled spectra are frozen
too, freeze Float64 arithmetic.
"""
const FROZEN_DESIGN_PRECISIONS = (Float32,)
"""
Interpolation schemes of the designs: each case with the recipes' Catmull–Rom
scheme, the linear interpolant on the cases that run its slope code
(`checked_with`, `LINEAR_SLOPE_CASES`).
"""
const FROZEN_SCHEMES = (CatmullRomInterpolant(), LinearInterpolant())
"""Stacked fixtures and the soundings they stack."""
const FROZEN_STACKED_FIXTURES = ((stacked_scenes, (1, 2, 3, 6)), (effective_surface_scenes, (1, 2, 3)))
"""Interpolation scheme of the stacked designs: the recipes' one."""
const FROZEN_STACKED_SCHEME = CatmullRomInterpolant()
"""
Cases whose fits are frozen, in Float64 and Float32. Each fitted case
compiles the solver for its own recipe types, so the default group fits the
rich window (linear radiance, with shift, calibration and stretch). The
extended group adds one case for each further way a fit can move: offset
coordinates of two columns (the one Float32 fit that may stop at its
resolution), the log-radiance fit space, and log-scaled profile states.
"""
frozen_fit_cases(::DefaultTests) = (RICH_CASE,)
frozen_fit_cases(::ExtendedTests) = (RICH_CASE, "atmospheric velocity with a separate surface column",
                                     "log radiance with relative SIF", "profile modes and log scale")

"""Linear coefficients of `b` soundings with `p` terms, distinct per sounding by `step`."""
frozen_coefficients(T, p, b, step) =
    T.(repeat([FROZEN_COEFFICIENT_FIRST - FROZEN_COEFFICIENT_SPAN * (i - 1) / max(p - 1, 1) for i in 1:p], 1, b) .+ step .* (1:b)')

"""
The state at which a group's designs are evaluated: the fixture's own check
state when it gives one (the curved reflector, whose curvature enters only
inside a layer), otherwise the initial state displaced off its kinks.
"""
evaluation_state(e, ::Type{T}, given) where T = T.(given)
evaluation_state(e, ::Type{T}) where T =
    T.(clamp.(e.args.initial .+ STATE_OFFSET_FRACTION .* e.args.steps, e.args.lo, e.args.hi))

"""Add the design and Jacobian of every group of `scene` in precision `T`, with each scheme of the case, to `designs`."""
function freeze_designs!(designs, name, scene, ::Type{T}, given...) where T
    for scheme in FROZEN_SCHEMES, (gi, prepared) in enumerate(scene.groups)
        checked_with(scheme, name) || continue
        e = group_evaluation(with_interpolant(prepared, scheme), scene, T)
        θ = evaluation_state(e, T, given...)
        D = copy(e.design!(zeros(T, e.n, e.p + e.affine, e.b), θ))
        Dj, G = zeros(T, e.n, e.p + e.affine, e.b), zeros(T, e.n, e.q, e.b)
        e.jacobian!(Dj, G, θ, frozen_coefficients(T, e.p, e.b, 0))
        designs["$name|$T|$(nameof(typeof(scheme)))|$gi"] = (D, Dj, G)
    end
    return designs
end

"""Every fit of `recipe` on `scene` as (; names, state, product_state, modeled, covariance, status, accepted)."""
frozen_fits(recipe, scene) = [(; names=String.(f.names), f.state, f.product_state, f.modeled, f.covariance, f.status, f.accepted)
                              for g in retrieve(recipe, scene) for f in g.fits]

"""
The coefficient and state columns of a stacked Jacobian in precision `T`: the
soundings `keep` of the fixture `make`, with padded grids and a separately
prepared surface column.
"""
function stacked_jacobian(make, keep, ::Type{T}) where T
    recipe, scenes = make(; precision=T)
    groups = [with_interpolant(only(scenes[k].groups), FROZEN_STACKED_SCHEME) for k in keep]
    each = [group_evaluation(g, scenes[k], T) for (g, k) in zip(groups, keep)]
    (; n, p, q, ids, affine) = first(each)
    b = length(keep)
    θ = reduce(hcat, [evaluation_state(e, T) for e in each])
    response = IMAPDOAS.design_response(CPU(), only(first(groups)))
    window = (IMAPDOAS.stacked_window_design([only(g) for g in groups], ids, CPU(), response),)
    D, G = zeros(T, n, p + affine, b), zeros(T, n, q, b)
    IMAPDOAS.group_jacobian(window, first(groups), ids, CPU(); affine_offset=affine)(D, G, θ,
                            frozen_coefficients(T, p, b, FROZEN_COEFFICIENT_STEP))
    return (D, G)
end

"""
The frozen entries of `cases`: designs in `precisions`, fits of the cases
named in `fitted` in both precisions.

- `designs`: "case|precision|scheme|group" => (design, Jacobian coefficient
  columns, Jacobian state columns) at the evaluation state;
- `fits`: (fitted case, precision) => `frozen_fits`;
- `stacked`: "fixture|precision|scheme" => `stacked_jacobian`;
- `fitted`: the names of the fitted cases, in order.
"""
function frozen_entries(cases, precisions, fitted)
    designs, stacked = Dict{String,Tuple}(), Dict{String,Tuple}()
    fits = Dict{Tuple{String,DataType},Vector}()
    for (name, make) in cases, T in (Float64, Float32)
        T in precisions || name in fitted || continue
        recipe, scene, given... = make(T)
        T in precisions && freeze_designs!(designs, name, scene, T, given...)
        name in fitted && (fits[(name, T)] = frozen_fits(recipe, scene))
    end
    for (make, keep) in FROZEN_STACKED_FIXTURES, T in precisions
        stacked["$(nameof(make))|$T|$(nameof(typeof(FROZEN_STACKED_SCHEME)))"] = stacked_jacobian(make, keep, T)
    end
    return (; designs, fits, stacked, fitted=filter(in(fitted), first.(cases)))
end
"""The frozen entries of a test group."""
frozen_entries(group=TEST_GROUP) = frozen_entries(frozen_cases(), FROZEN_DESIGN_PRECISIONS, frozen_fit_cases(group))

#### Digests and fingerprints

# The SHA-256 of an entry's bits: element type, shape and bytes of each array,
# in order, so NaN payloads and signed zeros count.
digest_parts!(ctx, x::AbstractArray{<:Number}) = (update!(ctx, codeunits(string(eltype(x), size(x)))); update!(ctx, reinterpret(UInt8, vec(collect(x)))))
digest_parts!(ctx, x::Union{Symbol,AbstractString,Bool}) = update!(ctx, codeunits(string(x)))
digest_parts!(ctx, x::Union{Tuple,NamedTuple,AbstractArray}) = foreach(v -> digest_parts!(ctx, v), x)
frozen_digest(x) = (ctx = SHA256_CTX(); digest_parts!(ctx, x); bytes2hex(digest!(ctx)))

"""The design and stacked entries under the names of their digests."""
array_entries(entries) = merge(Dict("design|$k" => v for (k, v) in entries.designs),
                               Dict("stacked|$k" => v for (k, v) in entries.stacked))
"""Every frozen entry under the name of its digest."""
named_entries(entries) = merge(array_entries(entries), Dict("fit|$case|$T" => v for ((case, T), v) in entries.fits))

"""
Fingerprint of an array: its sum weighted by fixed weights, and the sum of
the absolute weighted values, which scales its rounding error. Both in Float64.
"""
function fingerprint(x::AbstractArray)
    v = Float64.(vec(x))
    w = 0.5 .+ mod.((1:length(v)) .* FINGERPRINT_WEIGHT_STEP, 1.0)
    return [sum(w .* v), sum(abs.(w .* v))]
end

"""
The platform the bits depend on: Julia version, CPU, optimization level and
bounds checking (`Pkg.test` turns them on: 1).
"""
frozen_platform() = "Julia $(VERSION), $(Sys.ARCH) $(Sys.CPU_NAME), -O$(Base.JLOptions().opt_level), " *
                    "check-bounds $(Base.JLOptions().check_bounds)"

"""Posterior standard deviations of a fit's covariance."""
posterior_sigma(covariance) = sqrt.(max.(0, diag(covariance)))

"""What the test computed, in the layout of the reference file: digests of this platform, fingerprints and the Float64 fits."""
function frozen_record(entries)
    fits = Dict(case => [Dict("names" => f.names, "state" => collect(f.product_state), "posterior_sigma" => posterior_sigma(f.covariance),
                              "status" => string(f.status), "accepted" => f.accepted) for f in entries.fits[(case, Float64)]]
                for case in entries.fitted)
    return Dict("format" => FROZEN_FORMAT,
                "bitwise" => Dict(frozen_platform() => Dict(k => frozen_digest(v) for (k, v) in named_entries(entries))),
                "fingerprints" => Dict(k => [fingerprint(a) for a in v] for (k, v) in array_entries(entries)), "float64_fits" => fits)
end

#### Checks

# Bitwise, on a recorded platform: every entry computed here has the recorded digest.
function check_bitwise(reference, entries)
    tables = reference["bitwise"]
    platform = frozen_platform()
    if !haskey(tables, platform)
        @info "No bitwise reference for this platform; the fingerprint and σ checks still run." platform recorded=sort!(collect(keys(tables)))
        @test_skip haskey(tables, platform)
        return
    end
    recorded, named = tables[platform], named_entries(entries)
    missing_entries = sort!([k for k in keys(named) if !haskey(recorded, k)])
    changed = sort!([k for k in keys(named) if haskey(recorded, k) && recorded[k] != frozen_digest(named[k])])
    isempty(missing_entries) && isempty(changed) ||
        @error "Frozen numbers changed on $platform (recorded from $(reference["recorded_from"])). " *
               "Entries whose bits differ: $(join(changed, "; ")). Entries not recorded: $(join(missing_entries, "; ")). " *
               "The checks below say how far they moved; test/tools/bitwise_dump.jl and bitwise_compare.jl " *
               "show which arrays changed between two trees. " * FROZEN_ACCEPT
    @test isempty(missing_entries)
    @test isempty(changed)
end

# On any platform: every design and stacked array keeps its fingerprint.
function check_fingerprints(reference, entries)
    recorded, moved = reference["fingerprints"], String[]
    for (name, arrays) in array_entries(entries)
        haskey(recorded, name) || (push!(moved, "$name (not recorded)"); continue)
        for (k, (a, (sum_then, scale))) in enumerate(zip(arrays, recorded[name]))
            units = abs(first(fingerprint(a)) - sum_then) / (eps(eltype(a)) * scale)
            units <= FROZEN_FINGERPRINT_ULPS || push!(moved, "$name, array $k: $units rounding units")
        end
    end
    isempty(moved) || @error "Designs or Jacobians moved beyond $FROZEN_FINGERPRINT_ULPS rounding units: $(join(sort!(moved), "; ")). " *
                             FROZEN_ACCEPT
    @test isempty(moved)
end

# Every Float64 fit has the recorded names, status and acceptance, and its state and
# posterior σ within `FROZEN_FLOAT64_SIGMA` of the recorded fit.
function check_float64_fits(reference, entries)
    for case in entries.fitted
        @testset "$case" begin
            fits, recorded = entries.fits[(case, Float64)], get(reference["float64_fits"], case, [])
            @test length(fits) == length(recorded)
            for (f, r) in zip(fits, recorded)
                @test f.names == r["names"] && string(f.status) == r["status"] && f.accepted == r["accepted"]
                f.names == r["names"] || continue
                σ = Float64.(r["posterior_sigma"])
                moved = abs.(f.product_state .- r["state"]) ./ σ
                widened = maximum(abs.(posterior_sigma(f.covariance) .- σ) ./ σ)
                maximum(moved) <= FROZEN_FLOAT64_SIGMA && widened <= FROZEN_FLOAT64_SIGMA ||
                    @error "The Float64 fit of $case moved by $(maximum(moved)) posterior σ (state $(f.names[argmax(moved)])) " *
                           "and its posterior σ by $widened relative, beyond $FROZEN_FLOAT64_SIGMA. " * FROZEN_ACCEPT
                @test maximum(moved) <= FROZEN_FLOAT64_SIGMA
                @test widened <= FROZEN_FLOAT64_SIGMA
            end
        end
    end
end

# Every Float32 fit ends as the Float64 fit of the same case does: same
# status and acceptance, the written (Float64) state within `FLOAT32_FIT_TOLERANCE` posterior
# σ, and posterior σ within `FLOAT32_SIGMA_RTOL`.
function check_float32_fits(entries)
    for case in entries.fitted
        @testset "$case|Float32" begin
            singles, doubles = entries.fits[(case, Float32)], entries.fits[(case, Float64)]
            @test length(singles) == length(doubles)
            for (s, d) in zip(singles, doubles)
                @test s.names == d.names
                @test s.status === d.status || (case in FLOAT32_RESOLUTION_STOPS && (s.status, d.status) === (:no_descent, :converged))
                @test s.accepted == d.accepted
                σ = posterior_sigma(d.covariance)
                moved = abs.(s.product_state .- d.product_state) ./ σ
                widened = maximum(abs.(posterior_sigma(s.covariance) .- σ) ./ σ)
                maximum(moved) <= FLOAT32_FIT_TOLERANCE && widened <= FLOAT32_SIGMA_RTOL ||
                    @error "The Float32 fit of $case differs from the Float64 fit by $(maximum(moved)) posterior σ " *
                           "(state $(d.names[argmax(moved)])) and in posterior σ by $widened relative."
                @test maximum(moved) <= FLOAT32_FIT_TOLERANCE
                @test widened <= FLOAT32_SIGMA_RTOL
            end
        end
    end
end

@testset "Frozen numbers" begin
    entries = frozen_entries()
    record = get(ENV, FROZEN_RECORD_VARIABLE, "")
    isempty(record) || open(io -> TOML.print(io, frozen_record(entries)), record, "w")
    reference = TOML.parsefile(FROZEN_REFERENCE)
    @test reference["format"] == FROZEN_FORMAT
    @testset "Bitwise on $(frozen_platform())" begin
        check_bitwise(reference, entries)
    end
    @testset "Fingerprints of designs and Jacobians" begin
        check_fingerprints(reference, entries)
    end
    @testset "Float64 fits against the reference" begin
        check_float64_fits(reference, entries)
    end
    @testset "Float32 fits against Float64" begin
        check_float32_fits(entries)
    end
end
