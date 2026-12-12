using Test, LinearAlgebra, IMAPDOAS
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures
# JET is in the test environment, not in examples/cuda, whose CUDA suites reuse these checks.
Base.find_package("JET") === nothing || @eval import JET

function profile_prior_fixture()
    p = [0.,500.,1100.]
    μ = [1.,1.]
    S = [0.16 0.08;0.08 0.09]
    prior = ProfilePrior(μ,S;reason="synthetic atmospheric covariance")
    profile = GasProfile(:co2,:CO2,PressureLayers(p);prior)
    band(state) = Window(:fts;range_nm=(1600.,1601.),path=DirectSun(),states=(state,))
    full = RetrievalModel((band(profile),profile))
    # Rotating both the full parameter space and the prior into all EOF modes.
    rotated = eigenprofile(:rotated,:CO2,PressureLayers(p),S;nmodes=2)
    modes = RetrievalModel((band(rotated),rotated))
    # Only the first layer absorbs at this line. Positive prior correlation
    # moves the unresolved second coordinate by the Gaussian conditional mean.
    λ = collect(range(1600,1601;length=51))
    τ = @. 0.4exp(-((λ-1600.52)/0.1)^2)
    observed = @. 1.3exp(-1.18τ)
    noise = 0.001
    g = Dict("detector_nm"=>λ,"wavelength_nm"=>λ,"solar"=>ones(length(λ)),
        "response"=>Matrix{Float64}(I,length(λ),length(λ)),"incident_airmass"=>1.0,
        "radiance"=>observed,"noise_sigma"=>fill(noise,length(λ)),"pressure_hpa"=>[300.,800.],
        "optical_depth/CO2"=>hcat(τ,zero(τ)), "prior_vmr/CO2"=>fill(400e-6,2),"dry_air_column"=>[1.,2.])
    return (;p,μ,S,band,full,modes,λ,τ,observed,noise,g)
end

"""A Float32 repeat: in the extended group on the CPU, always on a device."""
precision_repeat(f,::CPU) = extended_tests(f)
precision_repeat(f,backend) = f()

function check_profile_prior(backend)
    (;p,μ,S,band,full,modes,λ,τ,observed,noise,g) = profile_prior_fixture()
    if backend isa CPU
        batch = merge(g,Dict("radiance"=>hcat(observed,fill(NaN,length(λ))),
                             "noise_sigma"=>fill(noise,length(λ),2)))
        function check_batch(precision)
            scene = prepare(full,Dict("fts"=>batch);precision)
            groups = @inferred retrieve(full,scene)
            fit,failed = only(groups).fits
            @test fit.status === :converged
            @test failed.status === :no_measurements
            @test eltype(fit.covariance) === precision
            @test fit.iterations isa Int32
            @test fit.state[3] ≈ 1 + S[2,1]/S[1,1]*(fit.state[2]-1)
        end
        check_batch(Float64)
        extended_tests(() -> check_batch(Float32))
    end
    comparison = compare_models((layers=full,modes),Dict("fts"=>g);backend)
    rows = comparison.summary
    @test all(r->r.status==:converged && r.common_channels==51,rows)
    result = only(only(comparison.fits.layers).fits)
    physical = profile_diagnostics(comparison,:layers,:fts,Gas(:CO2))
    @test physical.posterior_vmr ≈ 400e-6 .* result.state[2:3]
    @test physical.covariance ≈ (400e-6)^2 .* result.covariance[2:3,2:3]
    c,a,b = result.state
    @test b ≈ 1 + S[2,1]/S[1,1]*(a-1) atol=1e-6
    J = hcat(exp.(-a .* τ),-c .* τ .* exp.(-a .* τ),zero(τ)) ./ noise
    P = zeros(3,3)
    P[2:3,2:3] .= inv(S)
    posterior = inv(J'*J+P)
    @test result.covariance ≈ posterior rtol=5e-6
    @test result.averaging_kernel ≈ posterior*(J'*J) rtol=1e-5
    @test only(filter(r->r.model==:layers,rows)).common_rms_sigma ≈ sqrt(sum(abs2,result.residual./noise)/length(λ))
    @test occursin("Prior covariance",sprint(show,MIME"text/plain"(),full))
    @test occursin("(0.0, 500.0] hPa",sprint(inspect,full))
    spec = Dict("recipe_version"=>1, "profiles"=>Dict("co2"=>Dict("species"=>"CO2","pressure_edges_hpa"=>p,
        "prior"=>Dict("kind"=>"profile_gaussian","mean"=>μ,"covariance"=>[collect(S[i,:]) for i in 1:2]))),
        "windows"=>Dict("fts"=>Dict("states"=>["co2"],"range_nm"=>[1600.,1601.],"path"=>"direct_sun")))
    r = Recipe(spec)
    @test first(r.windows).states == ["co2_layer1","co2_layer2"]
    @test getproperty.(r.states,:step) == (0.001,0.001)
    @test only(only(retrieve(r,prepare(r,Dict("fts"=>g));backend)).fits).state ≈ result.state
    explicit_step = Float64(cbrt(eps(Float32)))
    spec["profiles"]["co2"]["step"] = explicit_step
    explicit = Recipe(spec)
    @test getproperty.(explicit.states,:step) == (explicit_step,explicit_step)
    explicit_scene = prepare(explicit,Dict("fts"=>g);precision=Float32,backend)
    explicit_args = IMAPDOAS.group_inputs(only(explicit_scene.groups),explicit_scene,nothing;use_walk=false,acceptance=IMAPDOAS.DEFAULT_FIT_ACCEPTANCE)
    @test explicit_args.steps == fill(Float32(explicit_step),2)
    # The Float32 fit with that step; the CUDA suite fits it on the device.
    function check_explicit_fit()
        explicit_fit = only(only(retrieve(explicit,explicit_scene;backend)).fits)
        @test explicit_fit.status === :converged
        @test explicit_fit.state ≈ result.state rtol=1e-3
    end
    precision_repeat(check_explicit_fit,backend)
    eof = eigenprofile(:eof,:CO2,PressureLayers(p),S;nmodes=1)
    # Rotating both the full parameter space and prior must leave the physical
    # MAP, layer covariance and reconstructed spectral radiance invariant.
    rotated_profile = profile_diagnostics(comparison,:modes,:fts,:CO2)
    @test rotated_profile.posterior_vmr ≈ physical.posterior_vmr rtol=1e-7
    @test rotated_profile.covariance ≈ physical.covariance rtol=1e-5
    rotated_fit = only(only(comparison.fits.modes).fits)
    @test rotated_fit.modeled ≈ result.modeled rtol=1e-7
    @test rotated_fit.dof ≈ result.dof rtol=1e-5
    @test size(eof.basis.vectors)==(2,1)
    @test S*eof.basis.vectors ≈ eof.basis.vectors * eof.states[1].prior.block.covariance
    @test_throws ArgumentError eigenprofile(:eof,:CO2,PressureLayers(p),ones(2,2);nmodes=2)
    # Removing a compensating positive mode must preserve the physical bound.
    paired = GasProfile(:paired,:CO2,ProfileModes(p,[-2. 2.;0. 1.]);lower=1.,upper=1.1)
    w1 = band(first(paired.states))
    w2 = Window(:other;range_nm=(1600.,1601.),states=(last(paired.states),))
    @test_throws "negative gas VMR" RetrievalModel((w1,w2,paired))
    @test_throws ArgumentError ProfilePrior(μ,[1. 2;2 1])
    @test_throws ArgumentError ProfileModes(p,ones(2,2))
    @test_throws ArgumentError GasProfile(:x,:CO2,ProfileModes(p,[1.;2.;;]);lower=-1.,upper=1.)
end

@testset "Typed layer and EOF comparisons" begin
    (;full,modes,g) = profile_prior_fixture()
    models = (layers=full,eof=modes)
    observations = Dict("fts"=>g)
    # Float32 runs in the extended group.
    for T in comparison_precisions()
        scenes = map(model->prepare(model,observations;precision=T),models)
        fits = map((model,scene)->retrieve(model,scene),models,scenes)
        comparison = @inferred IMAPDOAS.comparison_rows(scenes,fits)
        @test all(r -> r.common_channels == 51 && r.common_rms_sigma isa T,comparison.summary)
        for variant in keys(models)
            profile = @inferred profile_diagnostics(comparison,variant,:fts,:CO2)
            scene = scenes[variant]
            group = only(scene.groups)
            fit = only(only(fits[variant]).fits)
            @test profile == profile_diagnostics(fit,only(group),:CO2)
            @test profile.posterior_vmr isa Vector{Float64}
            linear,_ = IMAPDOAS.layout(group)
            n = length(linear)
            modeled = @inferred simulate(scene,fit.state[1:n],fit.state[n+1:end])
            @test modeled isa Vector{T}
        end
    end
    invalid = merge(g,Dict("radiance"=>fill(NaN,length(g["radiance"]))))
    for T in comparison_precisions()
        failed = compare_models(models,Dict("fts"=>invalid);precision=T)
        @test length(failed.summary) == 2
        @test all(r -> r.common_channels == 0 && r.common_rms_sigma isa T &&
                      isnan(r.common_rms_sigma),failed.summary)
    end

    skipped = IMAPDOAS.SpectralScene((),4,3,Int64(6),UInt64(1),:invalid_meteorology)
    empty = IMAPDOAS.comparison_rows((layers=skipped,eof=skipped),(layers=(),eof=()))
    @test isempty(empty.summary) && empty.input_status === :invalid_meteorology
    @test isempty(empty.profile_inputs.layers)
end

@testset "Correlated profile retrieval" begin
    check_profile_prior(CPU())
end
@testset "Correlated profile CPU inference" begin
    (;full,g) = profile_prior_fixture()
    function check_inference(precision)
        scene = prepare(full,Dict("fts"=>g);precision)
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false retrieve(full,scene)
    end
    check_inference(Float64)
    extended_tests(() -> check_inference(Float32))
end
