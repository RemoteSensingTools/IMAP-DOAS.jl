# Warm wall-clock timing for chronologically ordered, two-window SIF retrievals.
using IMAPDOAS, LinearAlgebra, Statistics
const ON_GPU = get(ARGS, 1, "") == "cuda"
if ON_GPU
    import CUDA
    CUDA.functional(true) || error("CUDA unavailable")
    CUDA.allowscalar(false)
end
barrier(::CPU) = nothing
barrier(::NVIDIA) = CUDA.synchronize()

function elapsed(f, backend)
    GC.gc()
    barrier(backend)
    t = time_ns()
    value = f()
    barrier(backend)
    return value, (time_ns() - t) / 1e9
end

function benchmark(recipe_file, outdir, inputs, backend)
    recipe = read_recipe(recipe_file)
    mkpath(outdir)
    BLAS.set_num_threads(1)
    times = joinpath(outdir, "timing.csv")
    ispath(times) && error("choose a fresh benchmark directory")
    println("Julia ", VERSION, ", threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads(),
            ", CPU ", Sys.cpu_info()[1].model, ON_GPU ? ", GPU "*CUDA.name(CUDA.device()) : "")
    # Warm the actual detector representation, including SpikeEOF and the product writer.
    warm = abspath(first(inputs))
    mktempdir(outdir) do tmp
        run_retrieval(Run(recipe; scene=warm, output=joinpath(tmp,"warm.nc"), backend, precision=Float64))
    end
    open(times,"w") do io
        println(io,"orbit,backend,soundings,windows,rep,prepare_s,solve_s,prepare_fit_write_s")
        for file in inputs
            orbit = basename(dirname(abspath(file)))
            job = Run(recipe; scene=abspath(file), output=joinpath(outdir,orbit*".nc"), backend, precision=Float64)
            for rep in 1:3
                scenes, t_prep = elapsed(() -> prepare(job), backend)
                fits, t_solve = elapsed(() -> retrieve_batch(recipe, scenes; backend), backend)
                count_fits = sum(length(group.fits) for s in fits for group in s)
                # One pass additionally times the public prepared-HDF5 scene → columnar product entry point.
                t_run = rep == 3 ? last(elapsed(() -> run_retrieval(job), backend)) : NaN
                println(io, join((orbit,nameof(typeof(backend)),length(scenes),count_fits,rep,t_prep,t_solve,t_run),','))
                flush(io)
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)>=4 && ARGS[1] in ("cpu","cuda") ||
        error("usage: benchmark_replay.jl cpu|cuda RECIPE.toml NEW_DIRECTORY ORBIT/scene.h5 ...")
    benchmark(ARGS[2], ARGS[3], ARGS[4:end], ON_GPU ? NVIDIA() : CPU())
end
