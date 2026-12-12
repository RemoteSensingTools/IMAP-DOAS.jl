using IMAPDOAS, Test
# Fit acceptance policies, their recipe keys and product attributes, and the
# per-state bound flag.
const IAcc = IMAPDOAS
const ACCEPTANCE_TEST_CEILING = 4.0

function check_fit_acceptance()
    OE = IAcc.OE
    converged, stalled, limit = OE.BatchConverged, OE.BatchNoDescent, OE.BatchIterationLimit
    base = IAcc.DecrementBounded()
    capped = IAcc.ReducedChi2Ceiling(base,ACCEPTANCE_TEST_CEILING)
    small, large = base.bound/2, 2base.bound
    # The ceiling composes with either policy; it never accepts what the policy rejects.
    @test IAcc.accepted_fit(capped,converged,NaN,ACCEPTANCE_TEST_CEILING)
    @test !IAcc.accepted_fit(capped,converged,NaN,nextfloat(ACCEPTANCE_TEST_CEILING))
    @test IAcc.accepted_fit(capped,stalled,small,1.0) && !IAcc.accepted_fit(capped,stalled,large,1.0)
    # The decrement bound itself is accepted; the next larger decrement is not.
    @test IAcc.accepted_fit(base,stalled,base.bound,nothing) && !IAcc.accepted_fit(base,stalled,nextfloat(base.bound),nothing)
    @test !IAcc.accepted_fit(capped,limit,small,1.0)
    @test !IAcc.accepted_fit(capped,converged,NaN,NaN)
    @test IAcc.accepted_fit(base,converged,NaN,Inf)
    only_converged = IAcc.ReducedChi2Ceiling(IAcc.ConvergedOnly(),ACCEPTANCE_TEST_CEILING)
    @test !IAcc.accepted_fit(only_converged,stalled,small,1.0) && !IAcc.accepted_fit(only_converged,converged,NaN,2ACCEPTANCE_TEST_CEILING)
    # Line-screen trials report no χ²: only the wrapped policy decides.
    @test IAcc.accepted_fit(capped,converged,NaN,nothing) && !IAcc.accepted_fit(capped,limit,NaN,nothing)
    @test IAcc.accepted_fit(IAcc.ReducedChi2Ceiling(base,Inf),converged,NaN,1e300)
    # An infinite ceiling keeps the policy's decision, even without a finite χ².
    @test IAcc.accepted_fit(IAcc.ReducedChi2Ceiling(base,Inf),converged,NaN,NaN)
    # Nested ceilings keep the lower one.
    @test IAcc.ReducedChi2Ceiling(capped,2ACCEPTANCE_TEST_CEILING) === capped
    @test IAcc.ReducedChi2Ceiling(capped,ACCEPTANCE_TEST_CEILING/2).ceiling == ACCEPTANCE_TEST_CEILING/2
    # A converged fit the ceiling rejects is not reported as converged.
    @test IAcc.unaccepted_reason(converged) === :not_accepted
    @test IAcc.unaccepted_reason(limit) === IAcc.batch_status(limit)
    @test_throws ArgumentError IAcc.ReducedChi2Ceiling(base,0.0)
    @test_throws ArgumentError IAcc.ReducedChi2Ceiling(base,NaN)
    @test IAcc.DEFAULT_FIT_ACCEPTANCE === IAcc.ReducedChi2Ceiling(base,IAcc.DEFAULT_REDUCED_CHI2_CEILING)

    # Recipe keys: the ceiling applies to every policy, with a named default.
    parse(table) = IAcc.parse_acceptance(table)
    @test parse(Dict{String,Any}()) === IAcc.DEFAULT_FIT_ACCEPTANCE
    @test parse(Dict{String,Any}("acceptance_reduced_chi2_ceiling"=>ACCEPTANCE_TEST_CEILING)) === capped
    @test parse(Dict{String,Any}("acceptance"=>"converged_only","acceptance_reduced_chi2_ceiling"=>ACCEPTANCE_TEST_CEILING)) === only_converged
    @test parse(Dict{String,Any}("acceptance_reduced_chi2_ceiling"=>Inf)).ceiling == Inf
    @test_throws ArgumentError parse(Dict{String,Any}("acceptance_reduced_chi2_ceiling"=>"ten"))
    @test_throws ArgumentError parse(Dict{String,Any}("acceptance_reduced_chi2_ceiling"=>-1.0))
    @test_throws ArgumentError parse(Dict{String,Any}("acceptance_reduced_chi2_ceiling"=>true))
    @test IAcc.acceptance_name(capped) == "decrement_bounded"
    @test Dict(IAcc.acceptance_attributes(capped)) == Dict("fit_acceptance"=>"decrement_bounded",
        "fit_acceptance_decrement_bound"=>base.bound,"fit_acceptance_reduced_chi2_ceiling"=>ACCEPTANCE_TEST_CEILING)
    @test occursin("reduced χ² ≤ $(ACCEPTANCE_TEST_CEILING)",IAcc.acceptance_description(capped))

    # Bound flags: 2.5 % of a finite interval at each end; only the end itself
    # on a half-infinite interval; non-finite states are undefined.
    margin = IAcc.WALK_BOUND_MARGIN_FRACTION
    lower, upper = 0.0, 5.0
    width = upper - lower
    @test IAcc.state_bound(lower,lower,upper) === IAcc.BoundLower
    @test IAcc.state_bound(lower + margin*width,lower,upper) === IAcc.BoundLower
    @test IAcc.state_bound(lower + 2margin*width,lower,upper) === IAcc.BoundInterior
    @test IAcc.state_bound(upper - margin*width,lower,upper) === IAcc.BoundUpper
    @test IAcc.state_bound(NaN,lower,upper) === IAcc.BoundUndefined
    @test IAcc.state_bound(lower,lower,Inf) === IAcc.BoundLower && IAcc.state_bound(nextfloat(lower),lower,Inf) === IAcc.BoundInterior
    @test IAcc.state_bound(1e9,-Inf,Inf) === IAcc.BoundInterior
    @test collect(UInt8.(instances(IAcc.StateBound))) == UInt8[0,1,2,3]
    # The walking prior's rule is the interior flag.
    for x in (lower, lower + 2margin*width, upper, NaN)
        @test IAcc.inside_walk_bounds(x,lower,upper) == (IAcc.state_bound(x,lower,upper) === IAcc.BoundInterior)
    end
    return nothing
end

@testset "Fit acceptance and bound flags" begin
    check_fit_acceptance()
end
