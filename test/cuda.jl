# Instantiate examples/cuda first. Add --profile for
# measured transfer bytes.
import Pkg
Pkg.activate(joinpath(@__DIR__, "..", "examples", "cuda"))
using CUDA: CUDA, CuArray
using IMAPDOAS
using LinearAlgebra
using Printf
using SparseArrays
using Test
using TOML: parsefile

CUDA.functional() || error("GPU validation requires a working CUDA device")
CUDA.allowscalar(false)
println("Device ", CUDA.name(CUDA.device()), "; CUDA.jl ", pkgversion(CUDA),
        "; CPU ", Sys.CPU_NAME, "; Julia threads ", Threads.nthreads(),
        "; BLAS threads ", BLAS.get_num_threads())
const EXAMPLES = joinpath(@__DIR__, "..", "examples")
include(joinpath(EXAMPLES, "oco2", "compare_golden.jl"))

function transfer_report(job)
    trace = CUDA.@profile external=false job()
    host, device = trace.host, trace.device
    start = findfirst(==("cuCtxSynchronize"), host.name)
    finish = findlast(==("cuCtxSynchronize"), host.name)
    groups = Dict{String,Tuple{Int,Int}}()
    for i in eachindex(device.id)
        host.id[start] < device.id[i] < host.id[finish] || continue
        name = device.name[i]
        startswith(name, "[copy ") || continue
        count, bytes = get(groups,name,(0,0))
        groups[name] = (count+1, bytes+device.size[i])
    end
    for (name,(count,bytes)) in sort!(collect(groups);by=first)
        println(name, " ",count," transfers, ",bytes," bytes")
    end
end

function compare_backends(label, run)
    scenes = prepare(run)
    cpu() = retrieve_batch(run.recipe,scenes;backend=CPU())
    gpu() = CUDA.@sync retrieve_batch(run.recipe,scenes;backend=NVIDIA())
    baseline, actual = cpu(), gpu()
    t_cpu, t_gpu = minimum(@elapsed(cpu()) for _ in 1:3), minimum(@elapsed(gpu()) for _ in 1:3)
    @printf("%s prepared retrieval, best of three warm runs: CPU %.6f s, CUDA %.6f s\n",label,t_cpu,t_gpu)
    if "--profile" in ARGS
        transfer_report(gpu)
    end
    for (i, groups) in pairs(baseline), (j, group) in pairs(groups), (k,ref) in pairs(group.fits)
        fit = actual[i][j].fits[k]
        @test fit.status == ref.status
        @test fit.mask == ref.mask
        @test fit.used_previous == ref.used_previous
        @test fit.names == ref.names
        sd = sqrt.(diag(ref.covariance))
        state_error = maximum(abs,(fit.state-ref.state)./sd)
        covariance_error = maximum(abs,(fit.covariance-ref.covariance)./(sd*sd'))
        @printf("  %s state/σ %.3g  covariance/(σᵢσⱼ) %.3g  Δχ² %.3g\n",
                join(group.windows,"+"),state_error,covariance_error,abs(fit.chi2-ref.chi2))
        @test state_error < 0.01
        @test covariance_error < 0.01
        @test maximum(abs,(fit.averaging_kernel-ref.averaging_kernel).*(sd'./sd)) < 0.01
        @test abs(fit.chi2-ref.chi2) < 0.002
        noise = reduce(vcat,(w.noise[:,k] for w in scenes[i].groups[j]))[fit.mask]
        @test norm((fit.modeled-ref.modeled)[fit.mask]./noise)/sqrt(length(noise)) < 0.002
    end
end

# A copy of `run` on another backend and precision with that backend's default
# batch size; every other field of the run (fire IDs, layer optics, product,
# emission screen) is kept.
on_backend(run, backend, precision; overrides...) =
    IMAPDOAS.with_fields(run; backend, precision, sounding_batch_size=IMAPDOAS.default_sounding_batch_size(backend), overrides...)

function compare_float32(label, run)
    cpu64 = on_backend(run,CPU(),Float64)
    baseline = retrieve_batch(run.recipe,prepare(cpu64); backend=CPU())
    for backend in (CPU(),NVIDIA())
        candidate = on_backend(run,backend,Float32)
        scenes = prepare(candidate)
        actual = retrieve_batch(run.recipe,scenes;backend)
        maxstate = maxcov = maxak = maxmodel = maxchi = 0.0
        for (i, groups) in pairs(baseline), (j, group) in pairs(groups), (k, ref) in pairs(group.fits)
            fit = actual[i][j].fits[k]
            @test fit.status == ref.status
            @test fit.used_previous == ref.used_previous
            sd = sqrt.(diag(ref.covariance))
            maxstate = max(maxstate,maximum(abs,(fit.state-ref.state)./sd))
            maxcov = max(maxcov,maximum(abs,(fit.covariance-ref.covariance)./(sd*sd')))
            maxak = max(maxak,maximum(abs,(fit.averaging_kernel-ref.averaging_kernel).*(sd'./sd)))
            noise = reduce(vcat,(w.noise[:,k] for w in scenes[i].groups[j]))[fit.mask]
            maxmodel = max(maxmodel,norm((fit.modeled-ref.modeled)[fit.mask]./noise)/sqrt(length(noise)))
            maxchi = max(maxchi,abs(fit.chi2-ref.chi2))
        end
        @printf("%s Float32 %s vs Float64 CPU: max state/σ %.5g covariance %.5g AK %.5g model/noise RMS %.5g Δχ² %.5g\n",
                label, nameof(typeof(backend)), maxstate,maxcov,maxak,maxmodel,maxchi)
        @test maxstate <= 0.1
        @test maxcov <= 0.1
        @test maxak <= 0.1
        @test maxmodel <= 0.02
        @test maxchi <= 0.02
    end
end

# The CPU test files supply the checks; their own test sets run in runtests.jl.
include("fixtures.jl"); using .TestFixtures
include(drop_testsets, "historical_sif.jl")
include(drop_testsets, "sequence_priors.jl")
include(drop_testsets, "width.jl")
include(drop_testsets, "potassium_detection.jl")
include(drop_testsets, "effective_surface_emission.jl")
include(drop_testsets, "solar_stretch.jl")
include(drop_testsets, "atmospheric_velocity.jl")
include(drop_testsets, "continuum_polynomial.jl")
include(drop_testsets, "transport.jl")
include(drop_testsets, "wavelength_calibration.jl")
include(drop_testsets, "spectral_shapes.jl")
include(drop_testsets, "prepared_retrieval.jl")
include(drop_testsets, "profile_prior.jl")
include(drop_testsets, "profile_modes_physics.jl")
include(drop_testsets, "archived_oco_subcolumns.jl")
include(drop_testsets, "truth_recovery.jl")
include(drop_testsets, "direct_sun.jl")
include(drop_testsets, "stacked_retrieval.jl")
include(drop_testsets, "batched_layer_optics.jl")
include(drop_testsets, "analytic_jacobian.jl")
include(drop_testsets, "analytic_fits.jl")
include("cuda_fp32.jl")
@testset "Independent synthetic spectra and known states" begin
    check_truth_recovery(NVIDIA())
    check_full_state(NVIDIA())
    check_continuum_polynomials(NVIDIA())
    check_spectral_shapes(NVIDIA())
    check_prepared_retrieval(NVIDIA())
    check_profile_prior(NVIDIA())
    check_profile_modes_physics(NVIDIA())
    check_transport(NVIDIA())
    check_wavelength_calibration(NVIDIA())
    check_solar_stretch(NVIDIA())
    check_solar_stretch(NVIDIA();coordinate=ResidualSolarVelocity())
    check_atmospheric_velocity(NVIDIA())
    check_direct_sun_recovery(NVIDIA())
end

@testset "Analytic nonlinear Jacobians on the device" begin
    check_analytic_jacobians(NVIDIA())
    check_analytic_fits(NVIDIA())
    check_float32_fit(NVIDIA())
    check_stacked_jacobian(NVIDIA())
    # The cut of device reflecting layers, and an atmospheric velocity on them, against central differences, in Float64.
    for case in ((; reflector=IMAPDOAS.EffectiveOxygenPath(), emission=SurfaceSIF(), curved=true, atmosphere=REFLECTOR_ATMOSPHERE),
                 (; reflector=IMAPDOAS.PhysicalReflectorPressure(), emission=ApparentSIF()))
        check_reflector_derivative(NVIDIA(); architecture=IMAPDOAS.AA.GPU(), case...)
    end
end

@testset "End-to-end device retrievals" begin
    @testset "Footprint sequence priors" begin
        check_sequence_retrieval(NVIDIA())
    end
    @testset "Historical 757 nm log-radiance retrieval" begin
        check_historical_sif(NVIDIA())
        check_mixed_fit_spaces(NVIDIA())
    end
    @testset "Fitted intrinsic potassium linewidth" begin
        check_potassium_width(NVIDIA())
    end
    @testset "Effective reflected and physical surface paths" begin
        check_effective_surface_emission(NVIDIA())
    end
    @testset "Sparse response retains empty columns" begin
        R = sparse([1,2,3],[2,5,4],[0.8,0.6,0.7],3,7)
        gpu_R = IMAPDOAS.to_backend(NVIDIA(),R)
        probe = ones(7,4)
        @test size(gpu_R) == size(R)
        @test Array(gpu_R*CuArray(probe)) ≈ R*probe
    end
    @testset "Native HITRAN line-by-line GPU preparation" begin
        run = read_run(joinpath(EXAMPLES,"spectroscopy","run.toml"))
        job = on_backend(run,NVIDIA(),Float64)
        scene = only(prepare(job))
        fit = only(only(retrieve(job.recipe,scene;backend=NVIDIA())).fits)
        @test fit.status == :converged
        @test fit.state[end] ≈ 1.04 atol=1e-5
        println("Native CUDA line-by-line CO₂ scale ",fit.state[end])
    end
    @testset "OCO-2" begin
        run = read_run(joinpath(EXAMPLES,"oco2","run_nvidia.toml"))
        compare_backends("OCO-2",run)
        compare_float32("OCO-2",run)
        # Exercise the terrestrial Voigt kernel with measured ILS and actual Doppler.
        science = parsefile(run.recipe_path)
        settings = parsefile(joinpath(EXAMPLES,"oco2","potassium_fp4.toml"))
        science["windows"]["w770"]["potassium"] = merge(settings["windows"]["w770"]["potassium"],Dict("fire_only"=>false))
        line_recipe = Recipe(science;directory=dirname(run.recipe_path))
        compare_backends("OCO-2 K I D1",on_backend(run,NVIDIA(),Float64;recipe=line_recipe))
        # The golden reference is the original solver: finite-difference Jacobians
        # and linear spectral interpolation.
        reference = parsefile(run.recipe_path)
        reference["solver"]["jacobian"] = "finite_difference"
        reference["spectral_interpolation"] = "linear"
        golden = Recipe(reference;directory=dirname(run.recipe_path))
        mktempdir() do tmp
            # The comparisons read the spectra and averaging kernels of the product.
            product = ColumnarOutput(IMAPDOAS.RetrievalIO.CDF5(),AllSpectra())
            result = on_backend(run,NVIDIA(),run.precision;recipe=golden,output=joinpath(tmp,"result.nc"),product)
            OCO2GoldenCheck.compare_golden(result.scene,run_retrieval(result))
            # The default solver (analytic Jacobians, Catmull–Rom) against its
            # recorded CPU Float64 fits.
            default = on_backend(run,NVIDIA(),run.precision;output=joinpath(tmp,"default.nc"),product)
            @test isfinite(OCO2GoldenCheck.compare_reference(run_retrieval(default)))
        end
    end
end
