# Runs one test file in a module of its own, so test files share no names.
# runtests.jl includes this file in its own process and on every worker.
using Logging: ConsoleLogger, with_logger
using Test: TestSetException

"""
Include the test file at `path` in a fresh module; return whether it passed. A
failing test set has already printed its summary; any other error is printed
here.
"""
function run_test_file(path)
    name = Symbol("test_", splitext(basename(path))[1])
    mod = Core.eval(Main, Expr(:module, true, name, Expr(:block)))
    try
        Base.include(mod, path)
        return true
    catch err
        cause = err isa LoadError ? err.error : err
        cause isa TestSetException || (showerror(stderr, err, catch_backtrace()); println(stderr))
        return false
    end
end

"""Run the test file at `path` with its output and log messages written to the file `log`."""
function run_test_file(path, log)
    open(log, "w") do io
        redirect_stdio(; stdout=io, stderr=io) do
            with_logger(() -> run_test_file(path), ConsoleLogger(io))
        end
    end
end

"""
Run the test files at `paths` in order in this process, each with its output
written to its file in `logs`; return each file's outcome and seconds.
"""
run_test_files(paths, logs) = map(paths, logs) do path, log
    seconds = @elapsed passed = run_test_file(path, log)
    (; passed, seconds)
end
