# Run from the package checkout with julia --project=examples/cuda test/cuda_fp32.jl.
# On the L40S, evaluate CPU-generated reference spectra with Float32 device fits.
using CUDA: CUDA
using IMAPDOAS, LinearAlgebra, Test

if abspath(PROGRAM_FILE) == @__FILE__
    CUDA.functional() || error("a CUDA device is required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    include("historical_sif.jl")
    include("width.jl")
    include("effective_surface_emission.jl")
    include("wavelength_calibration.jl")
    include("solar_stretch.jl")
    include("profile_modes_physics.jl")
end

@testset "Float32 CUDA retrievals of known spectra" begin
    gpu = NVIDIA()
    check_profile_modes_physics(gpu; precision=Float32)
    check_wavelength_calibration(gpu; precision=Float32)
    check_solar_stretch(gpu; precision=Float32)
    check_solar_stretch(gpu; precision=Float32,coordinate=ResidualSolarVelocity())
    check_historical_sif(gpu; precision=Float32)
    recipe,scene,first_radiance,second_radiance = mixed_fit_scene(;precision=Float32)
    groups = @inferred retrieve(recipe,scene;backend=gpu)
    fit = only(only(groups).fits)
    @test fit.status === :converged && eltype(fit.state) === Float32
    @test fit.modeled ≈ Float32.([first_radiance;second_radiance])
    check_float32_width(gpu)
    check_screened_width(gpu,Float32)
    check_effective_surface_emission(gpu; precision=Float32)
end
