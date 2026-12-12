using IMAPDOAS, LinearAlgebra, Test
import OptimalEstimationRetrievals as OE
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

function check_solar_stretch(backend; precision=Float64, coordinate=SolarStretch())
    velocity = coordinate isa ResidualSolarVelocity
    name, initial = velocity ? (:velocity,0.0) : (:stretch,1.0)
    bounds = velocity ? (-18000.0,18000.0) : (0.99994,1.00006)
    c = 299792458.0
    window = Window(:red; range_nm=(769.75,770.85), continuum_degree=1,
                    fit_space=LogRadianceSpace(), emission=ApparentSIF(),
                    states=(:common,name,:sif), fixed_gases=("O2",))
    common = State(:common,Shift(); prior=Uninformative(-2.0), lower=-15.0, upper=15.0)
    solar_state = State(name,coordinate; prior=Uninformative(initial),lower=bounds[1],upper=bounds[2])
    sif = State(:sif,RelativeSIF(); prior=Uninformative(0.0), lower=-0.1, upper=0.1)
    recipe = RetrievalModel((window,common,solar_state,sif);
        algorithm=OE.SafeguardedGaussNewton(max_iter=30,tol=precision === Float32 ? 2e-5 : 1e-7))

    fine = collect(769.65:0.003:770.95)
    detector = fine[36:7:end-35]
    pixels = collect(780:779+length(detector))
    centered_pixel = pixels .- pixels[length(pixels) ÷ 2 + 1]
    rest = collect(769.4:0.0003:771.2)
    bell(x,c,w) = exp(-((x-c)/w)^2)
    sun(x) = 1 - 0.52bell(x,769.97,0.023) - 0.37bell(x,770.42,0.029) - 0.43bell(x,770.73,0.018)
    gas(x) = 0.18bell(x,770.16,0.025) + 0.28bell(x,770.56,0.024)
    response = [abs(λ-d) <= 0.08 ? exp(-4log(2)*((λ-d)/0.039)^2) : 0.0
                for d in detector, λ in fine]
    response ./= sum(response;dims=2)
    incident, viewing = 1.4, 1.2
    earth = [1.000019,0.999988]
    solar = [0.999973,1.000049]
    # Each column has its own common shift, solar-only scale and fixed geometry.
    solar_truth = if velocity
        below = (Float64(prevfloat(prevfloat(1f0))) + Float64(prevfloat(1f0)))/2
        above = (Float64(nextfloat(1f0)) + Float64(nextfloat(nextfloat(1f0))))/2
        c .* ((1 .- [below,above]) ./ [below,above])
    else
        [1.000020,0.999985]
    end
    truth = [0.16 0.23; 0.0008 -0.0006; 4.2 -3.7; solar_truth[1] solar_truth[2]; -0.016 0.021]
    function synthesize(j, solar_spectrum)
        p0, p1, shift_pm, solar_coordinate, apparent = truth[:,j]
        scale = velocity ? inv(1+solar_coordinate/c) : solar_coordinate
        reflected = map(fine) do λ
            λ_atmosphere = (λ + shift_pm/1000)/earth[j]
            λ_sun = scale*λ_atmosphere/solar[j]
            solar_spectrum(λ_sun) * exp(-(incident+viewing)*gas(λ_atmosphere))
        end
        exp.(p0 .+ p1 .* centered_pixel) .* (response*reflected .+ apparent)
    end
    y = hcat(synthesize(1,sun),synthesize(2,sun))
    data = Dict{String,Any}(
        "wavelength_nm"=>fine, "detector_nm"=>detector, "detector_pixel"=>pixels,
        "response"=>response, "solar_wavelength_nm"=>rest, "solar"=>sun.(rest),
        "absorption_wavelength_nm"=>rest, "pressure_hpa"=>[800.0],
        "optical_depth/O2"=>reshape(gas.(rest),:,1), "incident_airmass"=>incident,
        "viewing_airmass"=>viewing, "telluric_doppler_factor"=>earth, "solar_doppler_factor"=>solar,
        "radiance"=>y, "noise_sigma"=>fill(0.001,size(y)))
    scene = prepare(recipe,Dict("red"=>data);precision)
    fits = only(retrieve(recipe,scene;backend)).fits
    for (j,fit) in pairs(fits)
        @test fit.status === :converged
        @test fit.names == ["red.P0","red.P1","common",String(name),"sif"]
        @test fit.units[3:5] == ["pm",velocity ? "m/s" : "1","1"]
        tolerance = velocity ? 1.0 : precision === Float32 ? 2e-7 : 2e-8
        @test all(abs.(fit.state .- truth[:,j]) .<= [8e-5,5e-6,0.015,tolerance,8e-5])
        radiance_tolerance = !velocity && precision === Float32 ? 5e-4 : 2e-5
        @test maximum(abs.(fit.modeled .- y[:,j])) < radiance_tolerance
        @test minimum(diag(fit.averaging_kernel)) > 0.99
        correlation = fit.covariance[3,4]/sqrt(fit.covariance[3,3]*fit.covariance[4,4])
        @test abs(correlation) < 0.9
    end

    # A flat solar spectrum removes all stretch sensitivity. The terrestrial
    # lines still respond to the common shift alone.
    flat = merge(data,Dict("solar"=>ones(length(rest)),
                    "radiance"=>hcat(synthesize(1,one),synthesize(2,one))))
    scene_flat = prepare(recipe,Dict("red"=>flat);precision)
    p = truth[1:2,1]
    θ = truth[3:5,1]
    perturbation = velocity ? 3000.0 : 1e-5
    @test simulate(scene_flat,p,θ) == simulate(scene_flat,p,θ .+ [0.0,perturbation,0.0])
    @test norm(simulate(scene_flat,p,θ) - simulate(scene_flat,p,θ .+ [3.0,0.0,0.0])) > 0.02
    @test all(f -> f.status === :rank_deficient,only(retrieve(recipe,scene_flat;backend)).fits)

    # This solar grid has room for geometry and the common shift, but the
    # red edge does not cover the positive stretch bound.
    short = findall(<=(last(fine)+0.027),rest)
    solar_short = merge(data,Dict("solar_wavelength_nm"=>rest[short],"solar"=>sun.(rest[short])))
    @test_throws "solar stretch bounds" prepare(recipe,Dict("red"=>solar_short);precision)
end

function check_solar_stretch_config()
    state = Dict{String,Any}("kind"=>"solar_stretch","lower"=>0.9999,"upper"=>1.0001)
    config = Dict("recipe_version"=>1,"windows"=>Dict("red"=>Dict("range_nm"=>[769.,771.],
                  "states"=>["s"])),"states"=>Dict("s"=>state))
    fitted = only(Recipe(config).states)
    @test fitted.kind isa SolarStretch
    @test (fitted.mean,fitted.sigma,fitted.unit,fitted.step) == (1.0,0.001,"1",1e-6)
    for bounds in ((0.0,1.001),(0.991,Inf))
        state["lower"],state["upper"] = bounds
        @test_throws "finite positive solar stretch bounds" Recipe(config)
    end
    state["lower"],state["upper"] = 0.9999,1.0001
    config["windows"]["red"]["states"] = ["s","another"]
    config["states"]["another"] = copy(state)
    @test_throws "multiple" Recipe(config)
end

function check_solar_velocity_config()
    c = 299792458.
    v = ResidualSolarVelocity()
    function config(states)
        Dict("recipe_version"=>1,"windows"=>Dict("red"=>Dict("range_nm"=>[769.,771.],
             "states"=>sort!(collect(keys(states))))),"states"=>states)
    end
    definition(kind,unit,lo,hi;mean=0.,sigma=3000.,step=30.) =
        Dict("kind"=>kind,"unit"=>unit,"lower"=>lo,"upper"=>hi,"mean"=>mean,"sigma"=>sigma,"step"=>step)
    in_velocity = definition("residual_solar_velocity","m/s",-45_000.,42_000.;mean=32.)
    in_stretch = definition("solar_stretch","1",0.99985,1.00015;mean=1.,sigma=.001,step=1e-7)
    @testset "Solar-only coordinate validation" begin
        state = only(Recipe(config(Dict("v"=>in_velocity))).states)
        @test state.kind isa ResidualSolarVelocity
        @test (state.unit,state.lower,state.upper,state.mean,state.sigma,state.step)==("m/s",-45_000.,42_000.,32.,3000.,30.)
        @test_throws "multiple" Recipe(config(Dict("v"=>in_velocity,"s"=>in_stretch)))
        @test_throws "multiple" Recipe(config(Dict("v"=>in_velocity,"v2"=>in_velocity)))
        @test_throws "unit must" Recipe(config(Dict("v"=>merge(in_velocity,Dict("unit"=>"1")))))
        @test_throws "finite solar velocity bounds" Recipe(config(Dict("v"=>merge(in_velocity,Dict("lower"=>-c)))))
        for vel in (-45_000.,-51.7,23.1,42_000.)
            expected = 771.17/(1+vel/c)
            result = 771 + muladd(IMAPDOAS.solar_wavelength_delta(v,vel),771.17,0.17)
            @test result ≈ expected atol=2e-13 rtol=0
            @test (vel > 0) == (result < 771.17)
            lower,upper = IMAPDOAS.solar_scale_limits(v,state.lower,state.upper,Float32)
            @test lower <= expected/771.17 <= upper
            finite_difference = (IMAPDOAS.solar_wavelength_delta(v,vel+0.5)-IMAPDOAS.solar_wavelength_delta(v,vel-0.5))
            @test finite_difference ≈ -c/(c+vel)^2 rtol=2e-11
        end
        for T in (Float32, Float64), (vmin,vmax) in ((-45_000.002,42_000.007),(-21.5,52.8))
            lower,upper = IMAPDOAS.solar_scale_limits(v,vmin,vmax,T)
            for endpoint in (vmin,vmax)
                exact = c/(c+endpoint)
                at_working_precision = 1+Float64(IMAPDOAS.solar_wavelength_delta(v,T(endpoint)))
                @test lower < exact < upper
                @test lower < at_working_precision < upper
            end
        end
    end

    @testset "Flat prepared spectrum checks velocity precision" begin
        wavelengths = collect(770.:0.1:770.5)
        detector = wavelengths[2:5]
        response = [abs(d-w)<0.01 ? 1. : 0. for d in detector, w in wavelengths]
        data = Dict("wavelength_nm"=>wavelengths,"detector_nm"=>detector,"response"=>response,
            "solar"=>ones(length(wavelengths)),"pressure_hpa"=>[800.],
            "radiance"=>ones(length(detector)),"noise_sigma"=>fill(0.001,length(detector)))
        function build(lo,hi,mean)
            window = Window(:red;range_nm=(770.,770.5),continuum_degree=0,states=(:velocity,:shift))
            velocity = State(:velocity,v;prior=Uninformative(mean),lower=lo,upper=hi)
            # Permit unbounded common shift when the flat solar table needs no envelope.
            shift = State(:shift,Shift())
            return RetrievalModel((window,velocity,shift))
        end
        @test !isnothing(prepare(build(-10_000.,12_000.,0.),Dict("red"=>data);precision=Float32))
        @test_throws "solar velocity requires distinct finite bounds" prepare(
            build(-Float64(Float32(c))+.5,1_000.,0.),Dict("red"=>data);precision=Float32)
        @test_throws "solar velocity requires distinct finite bounds" prepare(
            build(1_000.00001,1_000.00002,1_000.000015),Dict("red"=>data);precision=Float32)
    end
end

@testset "Solar stretch and residual solar velocity" begin
    check_solar_stretch(CPU())
    extended_tests(() -> check_solar_stretch(CPU();precision=Float32))
    check_solar_stretch_config()
    check_solar_stretch(CPU();coordinate=ResidualSolarVelocity())
    extended_tests(() -> check_solar_stretch(CPU();precision=Float32,coordinate=ResidualSolarVelocity()))
    check_solar_velocity_config()
end
