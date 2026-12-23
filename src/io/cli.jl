# Command line of `bin/imap-doas`: validate, inspect or run a TOML file, the exit status, and which
# errors are reported by their message alone.

"""Exit status of a run whose product holds no accepted fit. The product is written."""
const NO_ACCEPTED_FIT_STATUS = 2
"""Environment variable that makes the command line print the stack trace of an input error as well."""
const STACK_TRACE_VARIABLE = "IMAPDOAS_STACK_TRACE"
const COMMAND_LINE_HELP = """
    usage: imap-doas {validate|inspect|run} FILE.toml

      validate  read a recipe or run file; for a run, also prepare its spectra
      inspect   print the model of a recipe or run file
      run       fit the spectra of a run file and print the path of the product

    Exit status:
      0  done; for run, the product holds at least one accepted fit
      1  error
      2  the run finished and wrote its product, but no fit in it was accepted

    An error in the input prints its message only; with $STACK_TRACE_VARIABLE=1 in the environment
    it prints its stack trace too."""

"""
    main(args) -> status

Validate, inspect or run a recipe or run file, as `bin/imap-doas` does (`main(["--help"])` prints the
usage). Returns the exit status: 0, or 2 when a run finished without a single accepted fit.
"""
function main(args=ARGS)
    any(in(("--help","-h")),args) && (println(COMMAND_LINE_HELP); return 0)
    length(args)==2 || throw(ArgumentError("expected a command and a file\n$COMMAND_LINE_HELP"))
    action,path = args
    action in ("validate","inspect","run") || throw(ArgumentError("unknown command $action\n$COMMAND_LINE_HELP"))
    isfile(path) || throw(ArgumentError("no such file: $path"))
    action=="run" && return run_status(read_run(path))
    if haskey(parsefile(path),"run_version")
        r = read_run(path)
        action=="inspect" ? inspect(r.recipe) : validate(r)
    else
        r = read_recipe(path)
        action=="inspect" && inspect(r)
    end
    action=="validate" && println("Valid: ",path)
    return 0
end

"""Run `r`, print the path of its product and, on standard error, how many soundings were fitted."""
function run_status(r::Run)
    path = run_retrieval(r)
    println(path)
    product = ColumnarProduct(r.product.format,path)
    written = written_rows(product)
    fitted, accepted = fit_counts(product,written)
    println(stderr,"soundings: $(count(written)), with a fit: $fitted, with an accepted fit: $accepted")
    accepted > 0 && return 0
    println(stderr,"No fit was accepted. See status and <group>__status in the product.")
    return NO_ACCEPTED_FIT_STATUS
end

"""
    input_error_message(error) -> message or nothing

The message of an error that the input explains (a wrong key, a missing file, a full disk, values
outside the declared product), which needs no stack trace; `nothing` for every other error. An
error of several tasks is an input error when that holds for each of them.
"""
input_error_message(e) = nothing
input_error_message(e::Union{ArgumentError,DimensionMismatch}) = string(e.msg)
input_error_message(e::Union{SystemError,Base.IOError,TOML.ParserError,ProductSchemaViolation}) = sprint(showerror,e)
input_error_message(e::TaskFailedException) = input_error_message(e.task.result)
function input_error_message(e::CompositeException)
    messages = map(input_error_message,e.exceptions)
    return any(isnothing,messages) ? nothing : join(unique(messages),"\n")
end
