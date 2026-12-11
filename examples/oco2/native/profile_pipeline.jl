# julia -t 8 --project=examples/oco2/native profile_pipeline.jl WARM.toml RUN.toml
using IMAPDOAS, InstrumentOperator, LinearAlgebra, Statistics

product_bytes(path) = isdir(path) ?
    sum((filesize(joinpath(dir,file)) for (dir,_,files) in walkdir(path) for file in files); init=0) : filesize(path)

function profile_pipeline(warm, job; repeats=3, keep=false)
    keep && ispath(job.output) && error("output already exists: $(job.output)")
    warm.backend === job.backend && warm.precision === job.precision ||
        throw(ArgumentError("warm-up and timed runs must use the same backend and precision"))
    BLAS.set_num_threads(1)
    times = Dict{Symbol,Tuple{Int,Float64}}()
    guard = ReentrantLock()
    function measure(f, stage)
        start = time_ns()
        value = f()
        stage_seconds = (time_ns() - start) * 1e-9
        lock(guard) do
            calls, seconds = get(times,stage,(0,0.0))
            times[stage] = (calls + 1, seconds + stage_seconds)
        end
        return value
    end
    synchronize() = job.backend isa NVIDIA ? CUDA.synchronize() : nothing
    function run_timed(r;kw...)
        GC.gc()
        synchronize()
        seconds = @elapsed begin
            run_retrieval(r;kw...)
            synchronize()
        end
        bytes = product_bytes(r.output)
        if r.product isa ColumnarOutput && r.product.spectra isa SampledSpectra
            spectra = IMAPDOAS.spectra_table_path(r.output)
            ispath(spectra) && (bytes += product_bytes(spectra))
        end
        return (;seconds,bytes)
    end
    # Keep all output settings, including batch size, layer optics and product
    # format. Each trial owns its output directory and any companion products.
    function temporary_run(r;kw...)
        mktempdir(mkpath(dirname(r.output))) do dir
            trial = IMAPDOAS.with_fields(r;output=joinpath(dir,basename(r.output)))
            return run_timed(trial;kw...)
        end
    end
    first_call = temporary_run(warm)
    temporary_run(warm;measure) # compile the instrumented path as well
    empty!(times)
    wall_samples = [temporary_run(job).seconds for _ in 1:repeats]
    measured = keep ? run_timed(job;measure) : temporary_run(job;measure)
    println("# Julia ",VERSION,", CPU ",first(Sys.cpu_info()).model,", BLAS threads ",BLAS.get_num_threads(),", warm repetitions ",repeats)
    println("backend,threads,first_warmup_s,warm_median_s,instrumented_wall_s,soundings,output_bytes")
    println(join((nameof(typeof(job.backend)),Threads.nthreads(:default),first_call.seconds,
        median(wall_samples),measured.seconds,get(times,:write_sounding,(0,0.0))[1],measured.bytes),','))
    println("stage,calls,cumulative_seconds")
    for (stage,(calls,seconds)) in sort!(collect(times);by=first)
        println(join((stage,calls,seconds),','))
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
