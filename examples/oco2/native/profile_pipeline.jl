# julia -t 8 --project=examples/oco2/native profile_pipeline.jl WARM.toml RUN.toml
using IMAPDOAS, InstrumentOperator, LinearAlgebra, Statistics

function profile_pipeline(warm, job; repeats=3, keep=false)
    keep && ispath(job.output) && error("output already exists: $(job.output)")
    BLAS.set_num_threads(1)
    times = Dict{Symbol,Tuple{Int,Float64}}()
    guard = ReentrantLock()
    function measure(f, stage)
        start = time_ns()
        value = f()
        elapsed = (time_ns() - start) * 1e-9
        lock(guard) do
            calls, seconds = get(times,stage,(0,0.0))
            times[stage] = (calls + 1, seconds + elapsed)
        end
        return value
    end
    mktempdir(dirname(job.output)) do dir
        temp_run(r) = Run(r.recipe,r.recipe_path,r.scene,joinpath(dir,"output.h5"),
                          job.backend,job.precision,r.fire_sounding_ids)
        function timed(r; retain=false,kw...)
            GC.gc()
            seconds = @elapsed run_retrieval(temp_run(r);kw...)
            bytes = filesize(joinpath(dir,"output.h5"))
            if retain
                mv(joinpath(dir,"output.h5"),r.output)
            else
                rm(joinpath(dir,"output.h5"))
            end
            return (;seconds,bytes)
        end
        first_call = timed(warm)
        timed(warm;measure) # compile the instrumented path as well
        empty!(times)
        elapsed = [timed(job).seconds for _ in 1:repeats]
        measured = timed(job;measure,retain=keep)
        println("# Julia ",VERSION,", CPU ",first(Sys.cpu_info()).model,", BLAS threads ",BLAS.get_num_threads(),", warm repetitions ",repeats)
        println("backend,threads,first_warmup_s,warm_median_s,instrumented_wall_s,soundings,output_bytes")
        println(join((nameof(typeof(job.backend)),Threads.nthreads(:default),first_call.seconds,
            median(elapsed),measured.seconds,times[:write_sounding][1],measured.bytes),','))
        println("stage,calls,cumulative_seconds")
        for (stage,(calls,seconds)) in sort!(collect(times);by=first)
            println(join((stage,calls,seconds),','))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    keep = !isempty(ARGS) && first(ARGS) == "--keep"
    runs = keep ? ARGS[2:end] : ARGS
    length(runs) == 2 || error("usage: profile_pipeline.jl [--keep] WARM.toml RUN.toml")
    warm,job = read_run.(runs)
    if job.backend isa NVIDIA
        import CUDA
        CUDA.allowscalar(false)
    end
    profile_pipeline(warm,job;keep)
end
