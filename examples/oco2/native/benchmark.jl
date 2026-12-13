# julia -t 8 --project=examples/oco2/native examples/oco2/native/benchmark.jl WARM.toml RUN.toml
using IMAPDOAS, InstrumentOperator, LinearAlgebra, Statistics

function benchmark_native(warm, job; stream=false)
    BLAS.set_num_threads(1)
    mktempdir() do dir
        # The warm-up keeps its own inputs and takes every execution setting of the timed run.
        run_retrieval(IMAPDOAS.with_fields(job;recipe=warm.recipe,recipe_path=warm.recipe_path,scene=warm.scene,
                                           fire_sounding_ids=warm.fire_sounding_ids,output=joinpath(dir,"warm.nc")))
    end
    GC.gc()
    if stream
        seconds = @elapsed run_retrieval(job)
        println("backend,threads,end_to_end_s")
        println(join((nameof(typeof(job.backend)),Threads.nthreads(:default),seconds),','))
        return
    end
    preparation = @elapsed scenes = prepare(job)
    function solve()
        retrieve_batch(job.recipe,scenes;backend=job.backend)
    end
    fits = solve()
    times = [@elapsed(solve()) for _ in 1:3]
    completed = [fit.status === :converged for scene in fits for group in scene for fit in group.fits]
    total = @elapsed run_retrieval(job)
    println("backend,threads,soundings,fits,converged,prepare_s,median_solve_s,end_to_end_s,soundings_per_s")
    println(join((nameof(typeof(job.backend)),Threads.nthreads(:default),length(scenes),length(completed),
                 count(completed),preparation,median(times),total,length(scenes)/total),','))
end

if abspath(PROGRAM_FILE) == @__FILE__
    stream = !isempty(ARGS) && first(ARGS) == "--stream"
    files = stream ? ARGS[2:end] : ARGS
    length(files)==2 || error("usage: benchmark.jl [--stream] WARM.toml RUN.toml")
    job = read_run(files[2])
    if job.backend isa NVIDIA
        import CUDA
        CUDA.allowscalar(false)
    end
    benchmark_native(read_run(files[1]),job;stream)
end
