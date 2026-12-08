# Profile one representative native selection, including L1B access and output.
using CUDA, IMAPDOAS, InstrumentOperator, LinearAlgebra, NVTX

function marked(f, stage)
    range = NVTX.range_start(;message=String(stage))
    try
        return f()
    finally
        NVTX.range_end(range)
    end
end

function profile_native(path)
    run = read_run(path)
    run.backend isa NVIDIA && run.precision === Float32 ||
        throw(ArgumentError("select the CUDA backend and Float32 in the run TOML"))
    BLAS.set_num_threads(1)
    CUDA.allowscalar(false)
    mktempdir(mkpath(dirname(run.output))) do dir
        warm = Run(run.recipe,run.recipe_path,run.scene,joinpath(dir,"warm.h5"),
                   run.backend,run.precision,run.fire_sounding_ids)
        run_retrieval(warm;measure=marked)
    end
    GC.gc()
    CUDA.synchronize()
    CUDA.@profile external=true begin
        marked(:native_retrieval) do
            run_retrieval(run;measure=marked)
            CUDA.synchronize()
        end
    end
    return run.output
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==1 || error("usage: profile_native.jl run.toml")
    println(profile_native(only(ARGS)))
end
