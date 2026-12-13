# The residual atmospheric (telluric) line-of-sight velocity: an independent
# synthetic spectrum with solar and gas lines returns the injected velocity;
# a positive velocity moves the gas lines to longer wavelengths and leaves a
# gas-free spectrum unchanged; Float32 resolves 10 m/s; the velocity is
# distinguishable from the detector shift and from the solar velocity one at a
# time, while the three together leave one direction to the priors; its TOML
# defaults come from src/parameters and the product stores it like any state.
using IMAPDOAS, LinearAlgebra, Test
import TOML
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

const TELLURIC_C_M_S = 299792458.0
# Injected states of the two soundings: continuum P0 and P1, detector shift (pm),
# atmospheric and solar velocity (m/s), relative SIF.
const TELLURIC_TRUTH = (p0=(0.16,0.23), p1=(0.0008,-0.0006), shift_pm=(4.2,-3.7),
                        atmosphere_m_s=(23.0,-31.0), sun_m_s=(17.0,-12.0), sif=(-0.016,0.021))
# A converged noise-free fit returns the injected velocity to within this
# fraction of its posterior σ: the residual error is that of the interpolated
# gas and solar tables against the analytic synthetic lines.
const TELLURIC_RECOVERY_SIGMA = 0.05
# Fraction of the expected Doppler displacement within which the modeled gas
# line centroid moves, and the Float32 change of the modeled spectrum for
# 10 m/s relative to the Float64 change.
const TELLURIC_CENTROID_RTOL = 0.05
const TELLURIC_FLOAT32_RTOL = 0.02
# Two states are distinguishable when their posterior correlation stays below this.
const DISTINGUISHABLE_CORRELATION = 0.9
# Velocity prior σ (m/s) far wider than the data constrain either velocity alone.
const DEGENERATE_PRIOR_M_S = 1000.0
# Agreement of the posterior σ of the atmospheric velocity with σ_prior/√2, and
# smallest posterior correlation, of the shift and two velocities.
const DEGENERATE_SIGMA_RTOL = 0.02
const DEGENERATE_CORRELATION = 0.99

"""
Scene data of two soundings of a 1.1 nm window at 770 nm with three solar and
two gas lines, synthesized without IMAPDOAS from `states` (a NamedTuple like
`TELLURIC_TRUTH`), and the window and its synthetic functions. `gas_scale`
multiplies the gas optical depth, `solar_depth` the solar line depths.
"""
function telluric_data(states=TELLURIC_TRUTH; gas_scale=1.0, solar_depth=1.0)
    c = TELLURIC_C_M_S
    fine = collect(769.65:0.003:770.95)
    detector = fine[36:7:end-35]
    pixels = collect(780:779+length(detector))
    centered_pixel = pixels .- pixels[length(pixels) ÷ 2 + 1]
    rest = collect(769.4:0.0003:771.2)
    bell(x,c,w) = exp(-((x-c)/w)^2)
    sun(x) = 1 - solar_depth*(0.52bell(x,769.97,0.023) + 0.37bell(x,770.42,0.029) + 0.43bell(x,770.73,0.018))
    gas(x) = gas_scale*(0.18bell(x,770.16,0.025) + 0.28bell(x,770.56,0.024))
    response = [abs(λ-d) <= 0.08 ? exp(-4log(2)*((λ-d)/0.039)^2) : 0.0 for d in detector, λ in fine]
    response ./= sum(response;dims=2)
    incident, viewing = 1.4, 1.2
    earth, solar = [1.000019,0.999988], [0.999973,1.000049]
    function synthesize(j)
        λ_telluric = (fine .+ states.shift_pm[j]/1000) ./ earth[j]
        λ_gas = λ_telluric ./ (1 + states.atmosphere_m_s[j]/c)
        λ_sun = λ_telluric ./ solar[j] ./ (1 + states.sun_m_s[j]/c)
        reflected = sun.(λ_sun) .* exp.(-(incident+viewing) .* gas.(λ_gas))
        exp.(states.p0[j] .+ states.p1[j] .* centered_pixel) .* (response*reflected .+ states.sif[j])
    end
    y = hcat(synthesize(1),synthesize(2))
    return Dict{String,Any}(
        "wavelength_nm"=>fine, "detector_nm"=>detector, "detector_pixel"=>pixels,
        "response"=>response, "solar_wavelength_nm"=>rest, "solar"=>sun.(rest),
        "absorption_wavelength_nm"=>rest, "pressure_hpa"=>[800.0],
        "optical_depth/O2"=>reshape(gas.(rest),:,1), "incident_airmass"=>incident,
        "viewing_airmass"=>viewing, "telluric_doppler_factor"=>earth, "solar_doppler_factor"=>solar,
        "radiance"=>y, "noise_sigma"=>fill(0.001,size(y)))
end

"""Science TOML of the window with the named states (`shift`, `atmosphere`, `sun`, `sif`)."""
function telluric_recipe(states; precision=Float64, velocity_sigma="inf")
    tables = Dict(
        "shift" => "kind = \"shift\"\nunit = \"pm\"\nmean = 0.0\nsigma = inf\nlower = -15.0\nupper = 15.0\nstep = 0.05",
        "atmosphere" => "kind = \"residual_atmospheric_velocity\"\nmean = 0.0\nsigma = $velocity_sigma\nlower = -500.0\nupper = 500.0",
        "sun" => "kind = \"residual_solar_velocity\"\nunit = \"m/s\"\nmean = 0.0\nsigma = $velocity_sigma\nlower = -500.0\nupper = 500.0\nstep = 1.0",
        "sif" => "kind = \"relative_sif\"\nunit = \"1\"\nlower = -0.1\nupper = 0.1")
    text = """
        recipe_version = 1
        [solver]
        algorithm = "safeguarded_gauss_newton"
        jacobian = "analytic"
        max_iter = 30
        tolerance = $(precision === Float32 ? 2e-5 : 1e-9)
        [windows.red]
        range_nm = [769.75, 770.85]
        continuum_degree = 1
        fit_space = "log_radiance"
        emission = "apparent"
        fixed_gases = ["O2"]
        states = [$(join(repr.(states),", "))]
        """ * join(("[states.$s]\n" * tables[s] for s in states),"\n")
    return Recipe(TOML.parse(text))
end

state_of(fit,name) = fit.state[findfirst(==(name),fit.names)]
sigma_of(fit,name) = fit.posterior_sigma[findfirst(==(name),fit.names)]
function correlation(fit,a,b)
    i, j = findfirst(==(a),fit.names), findfirst(==(b),fit.names)
    return fit.covariance[i,j]/sqrt(fit.covariance[i,i]*fit.covariance[j,j])
end

"""
Fit `states` to the synthetic spectrum of `truth` and check that every
fitted state is the injected one. Returns the fits.
"""
function check_recovery(states, truth, backend, precision; velocity_sigma="inf")
    recipe = telluric_recipe(states; precision, velocity_sigma)
    data = telluric_data(truth)
    scene = prepare(recipe,Dict("red"=>data);precision)
    fits = only(retrieve(recipe,scene;backend)).fits
    injected = Dict("shift"=>truth.shift_pm,"atmosphere"=>truth.atmosphere_m_s,"sun"=>truth.sun_m_s,"sif"=>truth.sif)
    for (j,fit) in pairs(fits)
        @test fit.status === :converged
        for name in states
            error = abs(state_of(fit,name) - injected[name][j])
            @test error <= TELLURIC_RECOVERY_SIGMA*sigma_of(fit,name) ||
                (@info "telluric recovery" states name j error sigma=sigma_of(fit,name); false)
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
20 m/s the data give each velocity alone) the posterior is the priors' split
of one displacement, `σ = σ_prior/√2` and correlations of one.
"""
function check_telluric_velocity(backend; precision=Float64)
    @testset "with a detector shift" begin
        _, _, fits = check_recovery(["shift","atmosphere","sif"],merge(TELLURIC_TRUTH,(sun_m_s=(0.0,0.0),)),backend,precision)
        for fit in fits
            ρ = correlation(fit,"shift","atmosphere")
            @info "posterior correlation, shift and atmospheric velocity" ρ σ_atmosphere_m_s=sigma_of(fit,"atmosphere")
            @test abs(ρ) < DISTINGUISHABLE_CORRELATION
        end
    end
    @testset "with a solar velocity" begin
        _, _, fits = check_recovery(["atmosphere","sun","sif"],merge(TELLURIC_TRUTH,(shift_pm=(0.0,0.0),)),backend,precision)
        for fit in fits
            ρ = correlation(fit,"atmosphere","sun")
            @info "posterior correlation, atmospheric and solar velocity" ρ σ_atmosphere_m_s=sigma_of(fit,"atmosphere")
            @test abs(ρ) < DISTINGUISHABLE_CORRELATION
        end
    end
    @testset "with a detector shift and a solar velocity" begin
        prior = DEGENERATE_PRIOR_M_S
        recipe = telluric_recipe(["shift","atmosphere","sun","sif"]; precision, velocity_sigma=string(prior))
        scene = prepare(recipe,Dict("red"=>telluric_data());precision)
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
end

"""
Sign convention: a positive velocity moves the modeled gas line toward longer
detector wavelengths by `λ v/c`, and changes nothing without gas absorption.
"""
function check_telluric_sign()
    recipe = telluric_recipe(["atmosphere","sif"])
    at_rest = merge(TELLURIC_TRUTH,(shift_pm=(0.0,0.0),atmosphere_m_s=(0.0,0.0),sun_m_s=(0.0,0.0)))
    flat_sun = prepare(recipe,Dict("red"=>telluric_data(at_rest;solar_depth=0.0)))
    no_gas = prepare(recipe,Dict("red"=>telluric_data(at_rest;gas_scale=0.0)))
    p, v = [0.0,0.0], 3000.0
    detector = flat_sun.groups[1][1].center_nm .+ flat_sun.groups[1][1].detector_offset_nm
    line = findall(λ -> 770.08 <= λ <= 770.24,detector)
    centroid(m) = (d = 1 .- m[line]; sum(detector[line] .* d)/sum(d))
    moved = centroid(simulate(flat_sun,p,[v,0.0])) - centroid(simulate(flat_sun,p,[0.0,0.0]))
    # The first sounding's gas line at 770.16 nm is observed at D_t · 770.16 nm (D_t = 1.000019).
    expected = 1.000019*770.16*v/TELLURIC_C_M_S
    @test moved > 0
    @test moved ≈ expected rtol=TELLURIC_CENTROID_RTOL
    @test simulate(no_gas,p,[v,0.0]) == simulate(no_gas,p,[0.0,0.0])
end

"""Float32 resolves the 3 × 10⁻⁸ relative shift of 10 m/s: its change of the model matches Float64."""
function check_telluric_float32()
    recipe = telluric_recipe(["atmosphere","sif"])
    change(T) = (scene = prepare(recipe,Dict("red"=>telluric_data());precision=T);
                 Float64.(simulate(scene,T[0.1,0.0],T[10.0,0.0]) .- simulate(scene,T[0.1,0.0],T[0.0,0.0])))
    single, double = change(Float32), change(Float64)
    @test norm(double) > 0
    @test norm(single .- double) <= TELLURIC_FLOAT32_RTOL*norm(double)
end

"""TOML defaults from src/parameters, validation, and the product columns of a fit."""
function check_telluric_configuration()
    parameters = TOML.parsefile(joinpath(pkgdir(IMAPDOAS),"src","parameters","atmospheric_velocity.toml"))
    config(states) = Dict("recipe_version"=>1,"windows"=>Dict("red"=>Dict("range_nm"=>[769.,771.],
                          "states"=>sort!(collect(keys(states))))),"states"=>states)
    velocity = Dict{String,Any}("kind"=>"residual_atmospheric_velocity","lower"=>-100.,"upper"=>100.)
    state = only(Recipe(config(Dict("v"=>velocity))).states)
    @test state.kind isa ResidualAtmosphericVelocity
    @test (state.unit,state.mean,state.sigma,state.step) ==
          ("m/s",parameters["center_m_s"],parameters["sigma_m_s"],parameters["step_m_s"])
    @test_throws "multiple" Recipe(config(Dict("v"=>velocity,"w"=>velocity)))
    @test_throws "atmospheric velocity bounds" Recipe(config(Dict("v"=>merge(velocity,Dict("lower"=>-TELLURIC_C_M_S)))))
    @test_throws "atmospheric velocity bounds" Recipe(config(Dict("v"=>delete!(copy(velocity),"upper"))))
    @test_throws "unit must" Recipe(config(Dict("v"=>merge(velocity,Dict("unit"=>"pm")))))

    recipe, scene, fits = check_recovery(["shift","atmosphere","sif"],merge(TELLURIC_TRUTH,(sun_m_s=(0.0,0.0),)),CPU(),Float64)
    check_product_round_trip(recipe,scene,fits)
    @test fits[1].kinds[findfirst(==("atmosphere"),fits[1].names)] == "residual_atmospheric_velocity"
    @test fits[1].units[findfirst(==("atmosphere"),fits[1].names)] == "m/s"
end

@testset "Residual atmospheric velocity" begin
    check_telluric_velocity(CPU())
    extended_tests(() -> check_telluric_velocity(CPU();precision=Float32))
    check_telluric_sign()
    check_telluric_float32()
    check_telluric_configuration()
end
