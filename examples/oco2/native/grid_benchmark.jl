# Warm end-to-end OCO benchmark at several high-resolution wavelength spacings.
using IMAPDOAS, InstrumentOperator, LinearAlgebra, TOML

"""Read a modified run beside its source TOML to preserve relative input paths."""
function grid_run(source, output, step_pm, windows; warm_frames=nothing)
    settings = TOML.parsefile(source)
    oco = settings["oco"]
    haskey(oco,"continue_from") && error("Use a fresh sequence for a grid comparison.")
    if isempty(windows)
        pop!(oco,"window_grid_step_nm",nothing)
        oco["grid_step_nm"] = step_pm / 1000
    else
        overrides = get!(oco,"window_grid_step_nm",Dict{String,Any}())
        for window in windows
            overrides[window] = step_pm / 1000
        end
    end
    if !isnothing(warm_frames)
        frames = oco["frames"]
        oco["frames"] = first(frames,min(length(frames),warm_frames))
    end
    settings["output"] = output
    # The grid comparisons read the spectra and the prior trace.
    settings["product"] = Dict("spectra" => "all", "omit" => String[])
    mktemp(dirname(abspath(source))) do path, io
        TOML.print(io,settings)
        flush(io)
        read_run(path)
    end
end

function benchmark_grids(source, directory, steps; windows=(), repeats=3, warm_frames=nothing)
    all(s -> isfinite(s) && s > 0,steps) && allunique(steps) || error("Use distinct, positive grid spacings in pm.")
    repeats > 0 || error("Use at least one timed run.")
    mkpath(directory)
    jobs = [grid_run(source,abspath(directory,"grid_$(s)pm.nc"),s,windows) for s in steps]
    timing = joinpath(directory,"timings.csv")
    any(ispath,[timing; [job.output for job in jobs]]) && error("Choose a fresh output directory.")
    BLAS.set_num_threads(1)
    mktempdir(directory) do scratch
        trial = joinpath(abspath(scratch),"trial.nc")
        run_retrieval(grid_run(source,trial,first(steps),windows;warm_frames))
        rm(trial)
        open(timing,"w") do io
            println(io,"repeat,order,step_pm,wall_s")
            for r in 1:repeats
                order = isodd(r) ? eachindex(steps) : reverse(eachindex(steps))
                for (position,i) in enumerate(order)
                    job = r == repeats ? jobs[i] : grid_run(source,trial,steps[i],windows)
                    GC.gc()
                    seconds = @elapsed run_retrieval(job)
                    println(io,join((r,position,steps[i],seconds),','))
                    flush(io)
                    r == repeats || rm(trial)
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) >= 4 || error("usage: grid_benchmark.jl RUN.toml NEW_DIR STEP_PM STEP_PM ...")
    if read_run(ARGS[1]).backend isa NVIDIA
        import CUDA
        CUDA.allowscalar(false)
    end
    benchmark_grids(ARGS[1],ARGS[2],parse.(Float64,ARGS[3:end]))
end
