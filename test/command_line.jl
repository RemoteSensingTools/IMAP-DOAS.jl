# The command line `bin/imap-doas` in a process of its own: an error in the input prints its message
# without a stack trace, and every product format of a run file is available without another package.
# writers.jl checks the exit status of a run by its fits.
using Test, IMAPDOAS

const COMMAND = joinpath(@__DIR__, "..", "bin", "imap-doas")
"""Exit status, standard output and standard error of `imap-doas args...` with the environment variables `env`."""
function command_line(args...; env=())
    out, err = IOBuffer(), IOBuffer()
    process = run(pipeline(ignorestatus(addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) $COMMAND $args`,env...));
                           stdout=out, stderr=err))
    return (; status=process.exitcode, out=String(take!(out)), err=String(take!(err)))
end

@testset "Command line" begin
    mktempdir() do dir
        help = command_line("--help")
        @test help.status == 0 && occursin("usage: imap-doas", help.out) && isempty(help.err)
        missing_file = command_line("run", joinpath(dir, "missing.toml"))
        @test missing_file.status == 1 && isempty(missing_file.out)
        @test startswith(missing_file.err, "imap-doas: no such file: $(joinpath(dir, "missing.toml"))\n")
        @test occursin("IMAPDOAS_STACK_TRACE=1", missing_file.err) && !occursin("Stacktrace", missing_file.err)
        traced = command_line("run", joinpath(dir, "missing.toml"); env=("IMAPDOAS_STACK_TRACE" => "1",))
        @test traced.status == 1 && occursin("no such file", traced.err) && occursin("Stacktrace", traced.err)
        # Pinned bug: a run file with this format always failed, because nothing had loaded NCDatasets.
        recipe = joinpath(@__DIR__, "..", "examples", "spectroscopy", "recipe.toml")
        run_file = joinpath(dir, "run.toml")
        write(run_file, """
            run_version = 1
            recipe = "$(relpath(recipe, dir))"
            scene = "scene.h5"
            output = "result.nc"
            [product]
            format = "netcdf4"
            """)
        @test command_line("inspect", run_file).status == 0
    end
    # Errors of tasks are input errors when each of them is; other errors keep their stack trace.
    failed(error) = (task = Threads.@spawn throw(error); wait(task; throw=false); TaskFailedException(task))
    message(errors...) = IMAPDOAS.input_error_message(CompositeException(Any[failed.(errors)...]))
    @test message(ArgumentError("a"), DimensionMismatch("b")) == "a\nb"
    @test message(ArgumentError("a"), ErrorException("b")) === nothing
    # A missing method of a new component, met while a TOML file is read, is no input error: it names the file and stays itself.
    unexpected = try IMAPDOAS.reading_toml(() -> sqrt("a"), "recipe.toml") catch err; err end
    @test unexpected.error isa MethodError && IMAPDOAS.input_error_message(unexpected) === nothing
    @test startswith(sprint(showerror, unexpected), "while reading recipe.toml: MethodError")
end
