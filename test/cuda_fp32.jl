# Run from the package checkout with julia --project=examples/cuda test/cuda_fp32.jl.
# On the L40S, evaluate CPU-generated reference spectra with Float32 device fits.
using CUDA: CUDA
using IMAPDOAS, LinearAlgebra, Test

# Double-precision PTX lines of the kernels compiled in `dir`.
f64_lines(dir) = sum(f -> count(l -> occursin(r"\.f64\b",l),eachline(f)),filter(endswith(".asm"),readdir(dir;join=true));init=0)
"""Kernel name of a dumped PTX file: `gpu_radiance_basis!_12.asm` → `gpu_radiance_basis!`."""
kernel_name(file) = replace(file, r"_\d+\.asm$" => "")

"""
IMAPDOAS kernels a native run must launch: optical depths from the ABSCO
tables, layer columns, the radiance basis and the footprint convolution. Their
absence would mean the run took another path than the one checked.
"""
const NATIVE_KERNELS = ("gpu__weighted_absco_nodes!", "gpu_accumulate_layer_columns!", "gpu_optical_layers!",
                        "gpu_radiance_basis!", "footprint_convolution_kernel!")

"""
Every kernel that a Float32 `cuda_footprint` run of a native OCO recipe
compiles has no double-precision PTX: the recipes and orbit of the regression
benchmarks (benchmarks/regression/config.toml, or the file named by
IMAPDOAS_BENCHMARK_CONFIG) run on the warm-up frames, each in a fresh process
(test/tools/native_device_code.jl). Without the orbit data the check is
skipped with a message.
"""
function check_native_device_code()
    B = RegressionBenchmarks
    path = get(ENV, "IMAPDOAS_BENCHMARK_CONFIG", B.DEFAULT_CONFIG)
    config = B.read_config(path)
    o = config.orbit
    absent = filter(!ispath, [o.l1b; o.met; collect(values(config.spectroscopy))])
    if !isempty(absent)
        @info "Skipping the device code of the native recipes: their inputs are missing; set the paths in $path" absent
        @test_skip isempty(absent)
        return nothing
    end
    dump = joinpath(@__DIR__, "tools", "native_device_code.jl")
    @testset "$name" for name in o.recipes
        dir = mktempdir()
        @test success(pipeline(`$(Base.julia_cmd()) --project=$(Base.active_project()) $dump $path $name $dir`;
                               stdout, stderr))
        kernels = filter(endswith(".asm"), readdir(dir))
        names = sort!(unique(kernel_name.(kernels)))
        f64 = f64_lines(dir)
        @info "device code of a native run" recipe=name kernels=length(kernels) f64 names
        @test issubset(NATIVE_KERNELS, names)
        @test f64 == 0
    end
end

# Data paths of the regression benchmarks, for the native runs above.
module RegressionBenchmarks
include(joinpath(@__DIR__, "..", "benchmarks", "regression", "common.jl"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    CUDA.functional() || error("a CUDA device is required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    include("fixtures.jl"); using .TestFixtures
    include("footprint_response.jl")
    include(drop_testsets, "historical_sif.jl")
    include(drop_testsets, "width.jl")
    include(drop_testsets, "potassium_detection.jl")
    include(drop_testsets, "effective_surface_emission.jl")
    include(drop_testsets, "wavelength_calibration.jl")
    include(drop_testsets, "solar_stretch.jl")
    include(drop_testsets, "atmospheric_velocity.jl")
    include(drop_testsets, "profile_modes_physics.jl")
    include(drop_testsets, "archived_oco_subcolumns.jl")
    include(drop_testsets, "stacked_retrieval.jl")
    include(drop_testsets, "batched_layer_optics.jl")
    include("batched_layer_run.jl")
    include(drop_testsets, "analytic_jacobian.jl")
    include(drop_testsets, "truth_recovery.jl")
end

# Every kernel compiled for the deferred design and its layer sums is pure
# Float32: the PTX has no double-precision instruction or register.
function check_device_code(backend; architecture)
    _, deferred = production_layer_scenes(backend;architecture)
    ws = windows_of(deferred)
    _, states = IMAPDOAS.layout((first(ws),))
    ids = String[s.id for s in states]
    θ = IMAPDOAS.to_backend(backend,repeat(Float32[0.4,1.0,0.1],1,length(ws)))
    dir = mktempdir()
    CUDA.@device_code dir=dir begin
        design = IMAPDOAS.stacked_window_design(ws,ids,backend,IMAPDOAS.shared_response!(IdDict{Any,Any}(),backend,first(ws)))
        design(θ)
        # The analytic Jacobian of the same stacked design.
        group = (first(ws),)
        p = size(design.work.detector,2)
        jacobian! = IMAPDOAS.group_jacobian((design,),group,ids,backend)
        n, b = size(design.work.detector,1), size(θ,2)
        jacobian!(CUDA.zeros(Float32,n,p,b),CUDA.zeros(Float32,n,length(ids),b),θ,CUDA.ones(Float32,p,b))
        CUDA.synchronize()
    end
    kernels = filter(endswith(".asm"),readdir(dir;join=true))
    @test any(f -> occursin("accumulate_layer_columns",f),kernels)
    @test any(f -> occursin("weighted_absco_nodes",f),kernels)
    # The design alone and the design with its analytic derivatives.
    @test count(f -> occursin("radiance_basis",f),kernels) >= 2
    @test isempty(filter(f -> occursin(r"\.f64\b",read(f,String)),kernels))
    check_jacobian_device_code(backend)
end

# The design and analytic Jacobian kernels of every fixture state kind, with
# each interpolation scheme, are pure Float32. Kernels already compiled for an
# earlier case are not dumped again, so a case lists only its new kernels.
function check_jacobian_device_code(backend)
    for (name,make) in analytic_jacobian_cases(), scheme in (CatmullRomInterpolant(),LinearInterpolant())
        recipe, scene = make(Float32)
        dir = mktempdir()
        CUDA.@device_code dir=dir analytic_jacobian_errors(recipe,scene;backend,reference_scene=make(Float64)[2],interpolant=scheme)
        kinds = unique(string(nameof(typeof(s.kind))) for s in recipe.states)
        kernels = count(endswith(".asm"),readdir(dir))
        f64 = f64_lines(dir)
        @info "device code" name scheme=IMAPDOAS.interpolation_name(scheme) kinds kernels f64
        @test f64 == 0
    end
end

@testset "Float32 CUDA retrievals of known spectra" begin
    gpu = NVIDIA()
    # Each native recipe in a process of its own.
    @testset "Native recipes compile to Float32 device code" check_native_device_code()
    # Compile the production layer-sum kernels first, so their code is dumped.
    check_device_code(gpu; architecture=IMAPDOAS.AA.GPU())
    check_profile_modes_physics(gpu; precision=Float32)
    check_wavelength_calibration(gpu; precision=Float32)
    check_solar_stretch(gpu; precision=Float32)
    check_solar_stretch(gpu; precision=Float32,coordinate=ResidualSolarVelocity())
    check_atmospheric_velocity(gpu; precision=Float32)
    check_historical_sif(gpu; precision=Float32)
    recipe,scene,first_radiance,second_radiance = mixed_fit_scene(;precision=Float32)
    groups = @inferred retrieve(recipe,scene;backend=gpu)
    fit = only(only(groups).fits)
    @test fit.status === :converged && eltype(fit.state) === Float32
    @test fit.modeled ≈ Float32.([first_radiance;second_radiance])
    check_screened_width(gpu,Float32)
    check_effective_surface_emission(gpu; precision=Float32)
    # Independent soundings in one device solve reproduce one-sounding solves.
    check_stacked_retrieval(gpu; precision=Float32)
    check_stacked_streaming(gpu; precision=Float32)
    check_first_guess(gpu; precision=Float32)
    check_full_state(gpu; precision=Float32)
    check_stacked_reflector(gpu; precision=Float32, tol=1e-3)
    # Device layer sums of differing atmospheres and grids match host layer depths.
    device = IMAPDOAS.AA.GPU()
    check_layer_sums(gpu; precision=Float32, architecture=device, rtol=2e-6)
    check_layer_sums(gpu; precision=Float32, archived=true, architecture=device, rtol=2e-6)
    check_layer_sums(gpu; precision=Float32, architecture=device, rtol=2e-6, oxygen_layers=nothing)
    check_layer_sums(gpu; precision=Float32, architecture=device, rtol=2e-6,
                     absco_interpolation=IMAPDOAS.AA.LinearSpectralInterpolation())
    # These Float32 fits stop within about 0.02σ of CPU Float64 host-layer fits.
    check_layer_sum_fits(gpu; precision=Float32, table=Float32, architecture=device, tol=0.05)
    check_layer_sum_fits(gpu; precision=Float32, table=Float32, archived=true, architecture=device, tol=0.05)
    check_layer_sum_failures(gpu; architecture=device)
    # Only Float32 values and integer indices reach the device.
    check_device_precision(gpu; architecture=device)
    check_production_layer_sums(gpu; architecture=device, rtol=2e-6, tol=0.05)
    check_scene_resolution(gpu; precision=Float32, tol=0.05, table=Float32, nodes=Float32, architecture=device, rounded=true)
    # Device reflecting layers of a fitted boundary: the layer depths, the cut
    # and its pressure derivative against host layers, noise-free recovery of
    # the reflector pressure, and screening of negative effective O₂ slabs.
    for case in ((; reflector=IMAPDOAS.EffectiveOxygenPath(), emission=SurfaceSIF(), curved=true),
                 (; reflector=IMAPDOAS.PhysicalReflectorPressure(), emission=ApparentSIF()))
        check_reflector_layer_sums(gpu; precision=Float32, architecture=device, rtol=2e-6, case...)
        check_reflector_fits(gpu; precision=Float32, architecture=device, tol=0.05, recovery=REFLECTOR_RECOVERY_SIGMA_FLOAT32, case...)
    end
    # Device layers, virtual layer and surface column on the widened gas grid of an atmospheric velocity.
    check_reflector_layer_sums(gpu; precision=Float32, architecture=device, rtol=2e-6, atmosphere=REFLECTOR_ATMOSPHERE,
                               reflector=IMAPDOAS.EffectiveOxygenPath(), emission=SurfaceSIF(), curved=true)
    check_reflector_screening(gpu; precision=Float32, architecture=device)
    # Device Float32 analytic Jacobians of every derivative against CPU Float64.
    check_analytic_jacobians(gpu; precision=Float32, rtol=FLOAT32_JACOBIAN_RTOL)
    check_stacked_jacobian(gpu; precision=Float32)
end
