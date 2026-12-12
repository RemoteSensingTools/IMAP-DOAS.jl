using IMAPDOAS, LinearAlgebra, Test
import OptimalEstimationRetrievals as OE
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

function check_wavelength_calibration(backend; precision=Float64)
    window = Window(:calibration; range_nm=(769.6,771.2), reference_nm=770.0,
                    continuum_degree=1, continuum=AfterILS(), fixed_gases=("O2",),
                    states=(:cubic,:shift,:linear,:stretch,:quadratic))
    calibration(id,order) = State(id,WavelengthCalibration(order); lower=-30.0, upper=30.0)
    shift = State(:shift,Shift(); lower=-15.0, upper=15.0)
    stretch = State(:stretch,SolarStretch(); prior=Uninformative(), lower=0.99995, upper=1.00005)
    recipe = RetrievalModel((window,calibration(:cubic,3),shift,calibration(:linear,1),
                            stretch,calibration(:quadratic,2));
        algorithm=OE.SafeguardedGaussNewton(max_iter=32,tol=precision === Float32 ? 2e-5 : 1e-7))

    fine = collect(769.55:0.002:771.25)
    detector = fine[53:8:end-52]
    rest = collect(769.2:0.00025:771.6)
    bell(λ,center,width) = exp(-((λ-center)/width)^2)
    sun(λ) = 1 - 0.51bell(λ,769.91,0.023) - 0.32bell(λ,770.54,0.025) - 0.39bell(λ,771.04,0.020)
    function gas(λ)
        sum(a*bell(λ,c,w) for (a,c,w) in ((0.21,769.69,0.014),(0.14,769.78,0.018),
            (0.22,770.03,0.021),(0.12,770.27,0.018),(0.16,770.48,0.019),
            (0.27,770.65,0.026),(0.19,770.83,0.021),(0.22,771.09,0.017)))
    end
    # Hold the detector centers, response and pixel IDs at their nominal values.
    R = [abs(λ-d) <= 0.065 ? exp(-4log(2)*((λ-d)/0.036)^2) : 0.0 for d in detector, λ in fine]
    R ./= sum(R;dims=2)
    pixel = collect(775:774+length(detector))
    spacecraft, sun_target = [6600.0,-1200.0], [-4000.0,15000.0]
    c = 299792458.0
    incident, viewing = 1.4, 1.2
    truth = [0.94 0.87; -0.07 0.05; 6.0 -3.0; -2.5 4.0; 10.0 -8.0;
             1.000017 0.999987; -7.0 6.0]
    y = map(axes(truth,2)) do j
        p0, p1, cubic, common, linear, solar_scale, quadratic = truth[:,j]
        earth_factor = 1 - spacecraft[j]/c
        solar_factor = 1 + sun_target[j]/c
        high = map(fine) do λ
            x = (λ-770.4)/0.8
            calibrated = λ + (common + linear*x + quadratic*x^2 + cubic*x^3)/1000
            λgas = calibrated/earth_factor
            λsun = solar_scale*calibrated/(earth_factor*solar_factor)
            sun(λsun)*exp(-(incident+viewing)*gas(λgas))
        end
        (p0 .+ p1 .* ((detector .- 770.4)./0.8)) .* (R*high)
    end
    observed = hcat(y...)
    data = Dict{String,Any}("wavelength_nm"=>fine,"detector_nm"=>detector,"detector_pixel"=>pixel,
        "response"=>R,"solar_wavelength_nm"=>rest,"solar"=>sun.(rest),
        "absorption_wavelength_nm"=>rest,"pressure_hpa"=>[800.0],"optical_depth/O2"=>reshape(gas.(rest),:,1),
        "incident_airmass"=>incident,"viewing_airmass"=>viewing,"spacecraft_los_velocity_m_s"=>spacecraft,
        "solar_relative_velocity_m_s"=>sun_target,"radiance"=>observed,"noise_sigma"=>fill(0.0007,size(observed)))

    scene = prepare(recipe,Dict("calibration"=>data);precision)
    prepared = only(only(scene.groups))
    @test prepared.pixel == pixel
    @test prepared.response == precision.(R)
    @test prepared.telluric_doppler_factor ≈ precision.(1 .- spacecraft./c)
    @test prepared.solar_to_instrument_doppler_factor ≈ precision.((1 .- spacecraft./c).*(1 .+ sun_target./c))
    @test maximum(abs,simulate(scene,truth[1:2,1],truth[3:end,1])-y[1]) < (precision === Float32 ? 6e-4 : 2e-5)
    fits = only(retrieve(recipe,scene;backend)).fits
    for (j,fit) in pairs(fits)
        @test fit.status === :converged
        @test fit.names == ["calibration.P0","calibration.P1","cubic","shift","linear","stretch","quadratic"]
        @test fit.units[3:end] == ["pm","pm","pm","1","pm"]
        calibration_tolerance = precision === Float32 ? 0.08 : 0.025
        stretch_tolerance = precision === Float32 ? 2e-7 : 2e-8
        @test all(abs.(fit.state .- truth[:,j]) .<= [5e-5,5e-5,calibration_tolerance,calibration_tolerance,
                calibration_tolerance,stretch_tolerance,calibration_tolerance])
        @test maximum(abs,fit.modeled-y[j]) < (precision === Float32 ? 6e-4 : 2e-5)
        @test minimum(diag(fit.averaging_kernel)) > 0.99
    end

    short = filter(x->first(fine)-0.030 <= x <= last(fine)+0.030,rest)
    gas_short = merge(data,Dict("absorption_wavelength_nm"=>short,"optical_depth/O2"=>reshape(gas.(short),:,1)))
    @test_throws "gas grid" prepare(recipe,Dict("calibration"=>gas_short);precision)
end

function check_wavelength_calibration_config()
    @test_throws "positive integer" WavelengthCalibration(0)
    @test_throws "positive integer" WavelengthCalibration(true)
    @test_throws "finite wavelength calibration bounds" State(:invalid,WavelengthCalibration(2);upper=15.0)
    centered() = Dict("kind"=>"uninformative")
    term = Dict{String,Any}("kind"=>"wavelength_calibration","order"=>2,"lower"=>-20.0,"upper"=>20.0,
                            "prior"=>centered())
    states = Dict("a"=>term)
    window = Dict{String,Any}("range_nm"=>[769.,771.],"states"=>["a"])
    config = Dict("recipe_version"=>1,"windows"=>Dict("test"=>window),"states"=>states)
    a = only(Recipe(config).states)
    @test a.kind isa WavelengthCalibration && a.kind.order == 2
    @test a.unit == "pm"
    even = State(:even,WavelengthCalibration(2);lower=5.0,upper=10.0)
    limits = IMAPDOAS.detector_calibration_bounds_nm([769.0,771.0],only(Recipe(config).windows),
                                                     (even,),s->s.upper,Float64)
    @test limits == (0.0,0.01)
    rounded = IMAPDOAS.detector_calibration_bounds_nm([769.0,771.0],only(Recipe(config).windows),
                                                      (even,),s->s.upper,Float32)
    @test first(rounded) < first(limits) < last(limits) < last(rounded)
    reversed = State(:reversed,WavelengthCalibration(1);lower=-1100.0,upper=5.0)
    @test_throws "strictly monotonic" IMAPDOAS.detector_calibration_bounds_nm(
        [769.0,771.0],only(Recipe(config).windows),(reversed,),s->s.upper,Float64)
    states["b"] = copy(term)
    window["states"] = ["a","b"]
    @test_throws "duplicate wavelength calibration orders" Recipe(config)
    states["b"]["order"] = 3
    @test length(Recipe(config).states) == 2
    states["b"]["kind"] = "shift"
    @test_throws "order requires" Recipe(config)
    delete!(states["b"],"order")
    delete!(states["b"],"lower")
    @test_throws "finite common shift bounds" Recipe(config)
end

@testset "Detector wavelength calibration" begin
    check_wavelength_calibration(CPU())
    extended_tests(() -> check_wavelength_calibration(CPU();precision=Float32))
    check_wavelength_calibration_config()
end
