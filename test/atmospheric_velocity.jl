# The residual atmospheric line-of-sight velocity: an independent synthetic
# spectrum with solar and gas lines (`atmosphere_data` in fixtures.jl) returns
# the injected velocity; a positive velocity moves the gas lines to longer
# wavelengths and leaves a gas-free spectrum unchanged; Float32 resolves
# 10 m/s; the velocity is distinguishable from the detector shift and from the
# solar velocity one at a time, while the three together leave one direction
# to the priors; its TOML defaults come from src/parameters and the product
# stores it like any state; its gas grid must cover its bounds. Its analytic
# Jacobian is checked in analytic_jacobian.jl.
using IMAPDOAS, LinearAlgebra, Test
import TOML
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

# A converged noise-free fit returns the injected velocity to within this
# fraction of its posterior σ: the residual error is that of the interpolated
# gas and solar tables against the analytic synthetic lines.
const ATMOSPHERE_RECOVERY_SIGMA = 0.05
# Fraction of the expected Doppler displacement within which the modeled gas
# line centroid moves, and the Float32 change of the modeled spectrum for
# 10 m/s relative to the Float64 change.
const ATMOSPHERE_CENTROID_RTOL = 0.05
const ATMOSPHERE_FLOAT32_RTOL = 0.02
# Velocity (m/s) of the sign check: its line displacement, 8 pm, is far above
# the interpolation error of the modeled centroid.
const ATMOSPHERE_SIGN_M_S = 3000.0
# A gas grid (nm) that covers the window of `atmosphere_data` with its ILS
# reach but not the Doppler reach of the velocity bounds of `atmosphere_recipe`.
const ATMOSPHERE_SHORT_GAS_NM = (769.6,771.0)
# Two states are distinguishable when their posterior correlation stays below this.
const DISTINGUISHABLE_CORRELATION = 0.9
# Velocity prior σ (m/s) far wider than the data constrain either velocity alone.
const DEGENERATE_PRIOR_M_S = 1000.0
# Agreement of the posterior σ of the atmospheric velocity with σ_prior/√2, and
# smallest posterior correlation, of the shift and two velocities.
const DEGENERATE_SIGMA_RTOL = 0.02
const DEGENERATE_CORRELATION = 0.99

state_of(fit,name) = fit.state[findfirst(==(name),fit.names)]
sigma_of(fit,name) = fit.posterior_sigma[findfirst(==(name),fit.names)]
function correlation(fit,a,b)
    i, j = findfirst(==(a),fit.names), findfirst(==(b),fit.names)
    return fit.covariance[i,j]/sqrt(fit.covariance[i,i]*fit.covariance[j,j])
end

"""
Fit `states` to the synthetic spectrum of `truth` and check that every
fitted state is the injected one. Returns the recipe, scene and fits.
"""
function check_recovery(states, truth, backend, precision; velocity_sigma="inf")
    recipe = atmosphere_recipe(states; precision, velocity_sigma)
    scene = prepare(recipe,Dict("red"=>atmosphere_data(truth));precision)
    fits = only(retrieve(recipe,scene;backend)).fits
    injected = Dict("shift"=>truth.shift_pm,"atmosphere"=>truth.atmosphere_m_s,"sun"=>truth.sun_m_s,"sif"=>truth.sif)
    for (j,fit) in pairs(fits)
        @test fit.status === :converged
        for name in states
            error = abs(state_of(fit,name) - injected[name][j])
            @test error <= ATMOSPHERE_RECOVERY_SIGMA*sigma_of(fit,name) ||
                (@info "atmospheric velocity recovery" states name j error sigma=sigma_of(fit,name); false)
        end
    end
    return recipe, scene, fits
end

"""
A known atmospheric velocity is recovered next to a detector shift, and next
to a solar velocity, with posterior correlations below
`DISTINGUISHABLE_CORRELATION`. With the shift and both velocities the data
fix only the solar and the gas line positions: the shift and the two
velocities differ only by the 0.1 % change of `λ` across the window, so with
wide Gaussian velocity priors (`DEGENERATE_PRIOR_M_S`, far wider than the
data constrain each velocity alone) the posterior is the priors' split of one
displacement, `σ = σ_prior/√2` and correlations of one. Returns the recipe,
scene and fits of the shift case.
"""
function check_atmospheric_velocity(backend; precision=Float64)
    local shift_case
    @testset "with a detector shift" begin
        shift_case = check_recovery(["shift","atmosphere","sif"],merge(ATMOSPHERE_TRUTH,(sun_m_s=(0.0,0.0),)),backend,precision)
        for fit in last(shift_case)
            ρ = correlation(fit,"shift","atmosphere")
            @info "posterior correlation, shift and atmospheric velocity" ρ σ_atmosphere_m_s=sigma_of(fit,"atmosphere")
            @test abs(ρ) < DISTINGUISHABLE_CORRELATION
        end
    end
    @testset "with a solar velocity" begin
        _, _, fits = check_recovery(["atmosphere","sun","sif"],merge(ATMOSPHERE_TRUTH,(shift_pm=(0.0,0.0),)),backend,precision)
        for fit in fits
            ρ = correlation(fit,"atmosphere","sun")
            @info "posterior correlation, atmospheric and solar velocity" ρ σ_atmosphere_m_s=sigma_of(fit,"atmosphere")
            @test abs(ρ) < DISTINGUISHABLE_CORRELATION
        end
    end
    @testset "with a detector shift and a solar velocity" begin
        prior = DEGENERATE_PRIOR_M_S
        recipe = atmosphere_recipe(["shift","atmosphere","sun","sif"]; precision, velocity_sigma=string(prior))
        scene = prepare(recipe,Dict("red"=>atmosphere_data());precision)
        for fit in only(retrieve(recipe,scene;backend)).fits
            ρ = (shift=correlation(fit,"shift","atmosphere"), sun=correlation(fit,"atmosphere","sun"))
            σ = sigma_of(fit,"atmosphere")
            @info "posterior with shift, solar and atmospheric velocity" ρ σ_atmosphere_m_s=σ prior_m_s=prior
            @test fit.status === :converged
            # One displacement for three states: the posterior is the prior's
            # split of the shift-equivalent velocity between both velocities.
            @test abs(ρ.sun) > DEGENERATE_CORRELATION && abs(ρ.shift) > DEGENERATE_CORRELATION
            @test σ ≈ prior/sqrt(2) rtol=DEGENERATE_SIGMA_RTOL
        end
    end
    return shift_case
end

"""
Sign convention: a positive velocity moves the modeled gas line toward longer
detector wavelengths by `D_t λ v/c`, and changes nothing without gas absorption.
"""
function check_atmospheric_velocity_sign()
    recipe = atmosphere_recipe(["atmosphere","sif"])
    at_rest = merge(ATMOSPHERE_TRUTH,(shift_pm=(0.0,0.0),atmosphere_m_s=(0.0,0.0),sun_m_s=(0.0,0.0)))
    flat_data = atmosphere_data(at_rest;solar_depth=0.0)
    flat_sun = prepare(recipe,Dict("red"=>flat_data))
    no_gas = prepare(recipe,Dict("red"=>atmosphere_data(at_rest;gas_scale=0.0)))
    p, v = [0.0,0.0], ATMOSPHERE_SIGN_M_S
    detector = flat_sun.groups[1][1].center_nm .+ flat_sun.groups[1][1].detector_offset_nm
    line = findall(λ -> 770.08 <= λ <= 770.24,detector)
    centroid(m) = (d = 1 .- m[line]; sum(detector[line] .* d)/sum(d))
    moved = centroid(simulate(flat_sun,p,[v,0.0])) - centroid(simulate(flat_sun,p,[0.0,0.0]))
    # The first sounding's gas line at 770.16 nm is observed at D_t · 770.16 nm.
    expected = first(flat_data["telluric_doppler_factor"])*770.16*v/ATMOSPHERE_C_M_S
    @test moved > 0
    @test moved ≈ expected rtol=ATMOSPHERE_CENTROID_RTOL
    @test simulate(no_gas,p,[v,0.0]) == simulate(no_gas,p,[0.0,0.0])
end

"""Float32 resolves the 3 × 10⁻⁸ relative shift of 10 m/s: its change of the model matches Float64."""
function check_atmospheric_velocity_float32()
    recipe = atmosphere_recipe(["atmosphere","sif"])
    change(T) = (scene = prepare(recipe,Dict("red"=>atmosphere_data());precision=T);
                 Float64.(simulate(scene,T[0.1,0.0],T[10.0,0.0]) .- simulate(scene,T[0.1,0.0],T[0.0,0.0])))
    single, double = change(Float32), change(Float64)
    @test norm(double) > 0
    @test norm(single .- double) <= ATMOSPHERE_FLOAT32_RTOL*norm(double)
end

"""
TOML defaults from src/parameters, validation, and the product columns of
`fits`, the fits of `recipe` to `scene`.
"""
function check_atmospheric_velocity_configuration(recipe, scene, fits)
    parameters = TOML.parsefile(joinpath(pkgdir(IMAPDOAS),"src","parameters","atmospheric_velocity.toml"))
    config(states; gases=["O2"]) = Dict("recipe_version"=>1,"windows"=>Dict("red"=>Dict("range_nm"=>[769.,771.],
                          "fixed_gases"=>gases,"states"=>sort!(collect(keys(states))))),"states"=>states)
    velocity = Dict{String,Any}("kind"=>"residual_atmospheric_velocity","lower"=>-100.,"upper"=>100.)
    state = only(Recipe(config(Dict("v"=>velocity))).states)
    @test state.kind isa ResidualAtmosphericVelocity
    @test (state.unit,state.mean,state.sigma,state.step) ==
          ("m/s",parameters["center_m_s"],parameters["sigma_m_s"],parameters["step_m_s"])
    @test_throws "multiple" Recipe(config(Dict("v"=>velocity,"w"=>velocity)))
    @test_throws "atmospheric velocity bounds" Recipe(config(Dict("v"=>merge(velocity,Dict("lower"=>-ATMOSPHERE_C_M_S)))))
    @test_throws "atmospheric velocity bounds" Recipe(config(Dict("v"=>delete!(copy(velocity),"upper"))))
    @test_throws "unit must" Recipe(config(Dict("v"=>merge(velocity,Dict("unit"=>"pm")))))
    @test_throws "gas for its atmospheric velocity" Recipe(config(Dict("v"=>velocity);gases=String[]))
    # The gas grid must also cover the velocity bounds when no shift or fixed
    # detector selection would check it (a gap of the support check, now closed).
    data = atmosphere_data()
    inner = findall(λ -> ATMOSPHERE_SHORT_GAS_NM[1] <= λ <= ATMOSPHERE_SHORT_GAS_NM[2],data["absorption_wavelength_nm"])
    short = merge(data,Dict("absorption_wavelength_nm"=>data["absorption_wavelength_nm"][inner],
                            "optical_depth/O2"=>data["optical_depth/O2"][inner,:]))
    @test_throws "gas grid" prepare(atmosphere_recipe(["atmosphere","sif"]),Dict("red"=>short))

    check_product_round_trip(recipe,scene,fits)
    @test fits[1].kinds[findfirst(==("atmosphere"),fits[1].names)] == "residual_atmospheric_velocity"
    @test fits[1].units[findfirst(==("atmosphere"),fits[1].names)] == "m/s"
end

@testset "Residual atmospheric velocity" begin
    recipe, scene, fits = check_atmospheric_velocity(CPU())
    extended_tests(() -> check_atmospheric_velocity(CPU();precision=Float32))
    check_atmospheric_velocity_sign()
    check_atmospheric_velocity_float32()
    check_atmospheric_velocity_configuration(recipe, scene, fits)
end
