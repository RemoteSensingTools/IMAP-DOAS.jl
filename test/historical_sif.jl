using Test, IMAPDOAS, LinearAlgebra
import TOML
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures
# JET is in the test environment, not in examples/cuda, whose CUDA suites reuse these checks.
Base.find_package("JET") === nothing || @eval import JET

# Reconstructed continuum against the forward model's basis product (Float64 on both sides).
const HISTORICAL_CONTINUUM_RTOL = 1e-12

# Integrate independent Gaussian solar, telluric and instrument profiles on a
# 0.025 pm reference grid. A 2 pm model can converge with a biased O₂ column
# when line centers fall between its samples, as seen on OCO-2 orbit 58704a.
function check_oxygen_line_sampling()
    id = "fluorescence_771nm"
    config = TOML.parsefile(joinpath(@__DIR__,"..","examples","oco2","legacy","four_window_run.toml"))["oco"]
    spacing = get(get(config,"window_grid_step_nm",Dict()),id,config["grid_step_nm"])
    detector = collect(769.769:0.017:770.109)
    gaussian(λ,center,σ) = exp(-0.5*((λ-center)/σ)^2)
    solar(λ) = 1 - 0.6gaussian(λ,769.86,0.010) - 0.28gaussian(λ,770.05,0.014)
    depth(λ,phase) = 1.4gaussian(λ,769.918+phase,0.00070) + 0.8gaussian(λ,770.021+phase,0.0009)
    ils(λ,d) = gaussian(λ,d,0.015)
    recipe = Recipe(Dict("recipe_version"=>1,
        "windows"=>Dict(id=>Dict("range_nm"=>[769.74,770.14],"fit_space"=>"log_radiance",
            "emission"=>"apparent","continuum_degree"=>0,"states"=>["oxygen","f"])),
        "states"=>Dict("oxygen"=>Dict("kind"=>"scale","species"=>"O2","unit"=>"1","mean"=>1.0,
            "sigma"=>100.0,"lower"=>0.0,"upper"=>5.0),"f"=>Dict("kind"=>"relative_sif","unit"=>"1","sigma"=>100.0))))
    ref = collect(769.68:0.000025:770.20)
    gas, sif = 1.17, 0.012
    for phase in (0.0,0.0005,0.001)
        fine_radiance = solar.(ref) .* exp.(-2.7 .* gas .* depth.(ref,phase))
        observed = map(detector) do d
            weights = ils.(ref,d)
            dot(weights,fine_radiance)/sum(weights) + sif
        end
        for step in (spacing,0.002)
            λ = collect(769.68:step:770.20)
            response = ils.(λ',detector)
            response ./= sum(response;dims=2)
            scene = prepare(recipe,Dict(id=>Dict("wavelength_nm"=>λ,"detector_nm"=>detector,"response"=>response,
                "optical_depth/O2"=>reshape(depth.(λ,phase),:,1),"pressure_hpa"=>[650.0],"solar"=>solar.(λ),
                "incident_airmass"=>1.5,"viewing_airmass"=>1.2,"radiance"=>observed,"noise_sigma"=>fill(1e-4,length(detector)))))
            fit = only(only(retrieve(recipe,scene)).fits)
            @test fit.status == :converged
            if step == spacing
                @test fit.state ≈ [0.0,gas,sif] atol=1e-5
            else
                @test abs(fit.state[2]-gas) > 0.005
            end
        end
    end
end

function check_historical_sif(backend; precision=Float64)
    recipe = Recipe(Dict(
        "recipe_version" => 1,
        "solver" => Dict("algorithm"=>"safeguarded_gauss_newton", "max_iter"=>35, "tolerance"=>1e-5),
        "windows" => Dict("historical" => Dict("range_nm"=>[758.0,759.0],
            "fit_space"=>"log_radiance", "emission"=>"apparent", "continuum_degree"=>2, "fixed_gases"=>["O2"], "states"=>["f"])),
        "states" => Dict("f" => Dict("kind"=>"relative_sif", "unit"=>"1"))))
    n = 16
    wavelength = collect(range(758,759; length=4n+3))
    centers = 4:4:4n
    response = zeros(n,length(wavelength))
    for (i,k) in enumerate(centers)
        response[i,k-1:k+1] .= (0.18,0.66,0.16)
    end
    solar = @. 1 - 0.39*exp(-((wavelength-758.23)/0.055)^2) - 0.28*exp(-((wavelength-758.67)/0.037)^2)
    tau = @. 0.24*exp(-((wavelength-758.43)/0.038)^2)
    transmit = response * (solar .* exp.(-2.8 .* tau))

    # Use a gapped, even-length detector segment. Masking must preserve its origin.
    pixels = [30,31,33,36,39,42,47,50,54,56,59,62,65,70,79,83]
    delta = pixels .- 54
    basis = hcat(ones(n), delta, delta.^2 ./ 1000)
    continuum = [0.34,0.0017,-0.017]
    offsets = [-0.13, 0.0, 0.085]
    eligible = trues(n)
    eligible[[1, 4, 9, 12, 16]] .= false
    sigma_log = [0.004+0.00035i for i in 1:n]
    prior_precision = Diagonal([0,0,0,1.0])
    observed = zeros(n,4)
    uncertainty = ones(n,4)
    exact_model = zeros(n,length(offsets))
    for (k,f) in pairs(offsets)
        spectrum = exp.(basis * continuum) .* (transmit .+ f)
        exact_model[:,k] = spectrum
        J = hcat(basis, inv.(transmit .+ f))[eligible,:] ./ sigma_log[eligible]
        information = J' * J
        # Set a nonzero residual with the correct MAP gradient at the injected state.
        perturbation = sin.(Float64.(pixels[eligible]))
        residual = perturbation + J * (information \ (prior_precision * [continuum;f] - J' * perturbation))
        observed[eligible,k] = spectrum[eligible] .* exp.(sigma_log[eligible] .* residual)
        uncertainty[eligible,k] = sigma_log[eligible] .* observed[eligible,k]
        observed[[1,4,9,12,16],k] .= [0.,-0.5,NaN,Inf,1.]
        uncertainty[16,k] = 0
    end
    observed[:,4] .= -1
    table = Dict("wavelength_nm"=>wavelength, "detector_nm"=>wavelength[centers],
        "detector_pixel"=>pixels, "response"=>response, "solar"=>solar,
        "pressure_hpa"=>[700.0], "optical_depth/O2"=>reshape(tau,:,1),
        "incident_airmass"=>1.6, "viewing_airmass"=>1.2,
        "radiance"=>observed, "noise_sigma"=>uncertainty)
    scene = prepare(recipe,Dict("historical"=>table); precision)
    fit = only(retrieve(recipe,scene; backend)).fits
    @test fit[4].status == :no_measurements
    @test !any(fit[4].mask)
    @test !only(fit[4].sif_products).usable
    @test any(isnan,simulate(scene,continuum,[-1.0]))
    invalid_table = merge(table,Dict("prior_mean/f"=>-1.0))
    invalid_scene = prepare(recipe,Dict("historical"=>invalid_table); precision)
    invalid_fit = first(only(retrieve(recipe,invalid_scene; backend)).fits)
    @test invalid_fit.status == :invalid_model
    @test !only(invalid_fit.sif_products).usable
    state_tolerance = precision === Float32 ? 1e-4 : 3e-6
    posterior_tolerance = precision === Float32 ? 2e-3 : 1e-4
    for (k,f) in pairs(offsets)
        result = fit[k]
        x = result.state
        J = hcat(basis,inv.(transmit .+ x[end]))[eligible,:] ./ sigma_log[eligible]
        information = J' * J
        covariance = inv(information + prior_precision)
        ak = covariance * information
        @test result.status == :converged
        @test result.names == ["historical.P0","historical.P1","historical.P2","f"]
        @test result.units[end] == "1"
        @test result.nonlinear_prior_mean == [0.0]
        @test result.nonlinear_prior_sigma == [1.0]
        @test result.mask == eligible
        @test x ≈ [continuum;f] atol=state_tolerance
        @test result.covariance ≈ covariance rtol=posterior_tolerance
        @test result.averaging_kernel ≈ ak rtol=posterior_tolerance
        @test simulate(scene,continuum,[f]; sounding=k) ≈ exact_model[:,k] rtol=5eps(precision)
        @test result.modeled ≈ simulate(scene,x[1:3],x[4:4]; sounding=k) rtol=5eps(precision)
        @test result.residual[eligible] ≈ (observed[:,k]-result.modeled)[eligible] atol=5eps(precision)
        @test all(isnan,result.residual[.!eligible])
        log_residual = log.(observed[eligible,k] ./ result.modeled[eligible]) ./ sigma_log[eligible]
        @test result.fit_residual[eligible] ≈ log_residual .* sigma_log[eligible] atol=5eps(precision)
        @test result.fit_noise_sigma[eligible] ≈ sigma_log[eligible] rtol=5eps(precision)
        @test result.chi2 ≈ sum(abs2,log_residual)/(count(eligible)-tr(ak)) rtol=posterior_tolerance
        @test result.chi2_nminus1 ≈ sum(abs2,log_residual)/(count(eligible)-1) rtol=posterior_tolerance
        product = only(result.sif_products)
        @test product.usable
        @test product.relative_amplitude ≈ x[4]
        @test product.relative_sigma ≈ sqrt(covariance[4,4]) rtol=posterior_tolerance
        @test product.amplitude ≈ exp(x[1])*x[4]
        @test product.sigma_legacy ≈ exp(x[1])*product.relative_sigma
        # The reconstructed detector-polynomial continuum in log space is the
        # forward model's exp(P) at every detector sample, and exp(P)(1+f) with SIF.
        window = only(only(scene.groups))
        model = continuum_model(result,window)
        detector = window.center_nm .+ Float64.(window.detector_offset_nm)
        reported = result.product_state
        @test fitted_continuum(model,detector) ≈ exp.(basis*reported[1:3]) rtol=HISTORICAL_CONTINUUM_RTOL
        @test fitted_continuum(model,detector,WithFluorescence()) ≈ exp.(basis*reported[1:3]) .* (1 + reported[4]) rtol=HISTORICAL_CONTINUUM_RTOL
        @test only(result.continuum).with_sif.normalized ≈ only(result.continuum).no_sif.normalized*(1 + reported[4]) rtol=HISTORICAL_CONTINUUM_RTOL
        # Detector coordinate and relative SIF through the product (all soundings, failed ones as NaN).
        k == 1 && check_product_round_trip(recipe,scene,fit)
        @test product.reference_pixel == 54
        gradient = exp(x[1]) .* [x[4],0,0,1]
        @test product.sigma ≈ sqrt(dot(gradient,covariance,gradient)) rtol=posterior_tolerance
    end
end


function check_mixed_fit_spaces(backend)
    recipe,scene,a,b = mixed_fit_scene()
    fit = only(only(retrieve(recipe,scene;backend)).fits)
    @test fit.status === :converged
    @test fit.modeled ≈ [a;b]
    @test fit.state[only(findall(==("o2"),fit.names))] ≈ 1
    @test only(filter(p -> p.window=="a",fit.sif_products)).relative_amplitude ≈ 0.02
    @test fit.fit_noise_sigma ≈ [0.001 ./ a;fill(0.001,24)]
    @test fit.fit_residual ≈ [log.(a) .- log.(fit.modeled[1:24]); fit.residual[25:end]] atol=1e-13
end

# Float64 retrievals and the Float32 type checks; the other precision repeats
# run in the extended group and on the GPU.
@testset "Historical 757 nm log-radiance retrieval" begin
    check_historical_sif(CPU())
    extended_tests(() -> check_historical_sif(CPU();precision=Float32))
    check_mixed_fit_spaces(CPU())
    function mixed_types(precision)
        recipe,scene,a,b = mixed_fit_scene(;precision)
        fits = @inferred retrieve(recipe,scene)
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false retrieve(recipe,scene)
        fit = only(only(fits).fits)
        @test fit.status === :converged
        @test eltype(fit.state) === precision
        @test fit.iterations isa Int32
        @test fit.modeled ≈ precision.([a;b])
        @test fit.fit_noise_sigma ≈ precision.([0.001 ./ a;fill(0.001,24)])
    end
    mixed_types(Float32)
    extended_tests(() -> mixed_types(Float64))
    _,scene,_,_ = mixed_fit_scene()
    group = only(scene.groups)
    history = IMAPDOAS.walk_history(Float64)
    @inferred IMAPDOAS.layout(group)
    JET.@test_opt target_modules=(IMAPDOAS,) IMAPDOAS.group_inputs(group,scene,history;acceptance=IMAPDOAS.DEFAULT_FIT_ACCEPTANCE)
    check_oxygen_line_sampling()
end

@testset "Independent log-radiance and radiance groups retain their types" begin
    function independent(precision)
        recipe,scene,_,_ = mixed_fit_scene(;precision,independent=true)
        groups = scene.groups
        @test groups isa AbstractVector && length(groups) == 2
        @test isequal(groups[[2,1]],[groups[2],groups[1]])
        fits = @inferred retrieve(recipe,scene)
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false retrieve(recipe,scene)
        @test all(isconcretetype,Base.uniontypes(eltype(fits)))
        @test [only(g.fits).status for g in fits] == [:converged,:no_measurements]
        manual = SpectralScene(Tuple(groups),scene.frame,scene.footprint)
        @test retrieve(recipe,manual) isa Tuple
    end
    independent(Float64)
    extended_tests(() -> independent(Float32))
end
