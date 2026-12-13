# Dump the device code of one native OCO recipe, for test/cuda_fp32.jl.
#
#     julia --project=examples/cuda test/tools/native_device_code.jl CONFIG RECIPE DIR
#
# Runs recipe RECIPE of the regression benchmark configuration CONFIG
# (benchmarks/regression/config.toml) on its orbit's warm-up frames with
# `cuda_footprint` in Float32, and writes the PTX of every kernel the run
# compiles into DIR. It runs in a fresh process: `CUDA.@device_code` dumps only
# kernels compiled inside it, and a kernel compiled earlier in a process is not
# compiled again.
include(joinpath(@__DIR__, "..", "..", "benchmarks", "regression", "common.jl"))

function main((path, name, dir))
    # Fast math would let the compiler use approximate instructions the PTX check does not see.
    CUDA.math_mode() == CUDA.FAST_MATH && error("CUDA fast math is on; the device-code check needs the default math mode")
    config = read_config(path)
    o = config.orbit
    output = joinpath(mktempdir(), "device-code-$name.nc")
    run = stage_run(config, name, o.l1b, o.met, output, o.warmup_frames, o.run_settings)
    CUDA.@device_code dir=dir run_retrieval(run)
    return 0
end

run_entry(main, ARGS)
