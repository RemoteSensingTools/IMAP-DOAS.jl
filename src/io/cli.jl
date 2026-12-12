# Command-line entry point of `bin/imap-doas`: validate, inspect or run a TOML file.

"""Validate, inspect, or execute a versioned recipe/run file."""
function main(args=ARGS)
    length(args)==2 || throw(ArgumentError("usage: imap-doas {validate|inspect|run} FILE.toml"))
    action,path = args
    if action in ("validate","inspect")
        t = parsefile(path)
        if haskey(t,"run_version")
            r = read_run(path)
            action=="inspect" ? inspect(r.recipe) : validate(r)
        else
            r = read_recipe(path)
            action=="inspect" && inspect(r)
        end
        action=="validate" && println("Valid: ",path)
    elseif action=="run"
        println(run_retrieval(read_run(path)))
    else
        throw(ArgumentError("unknown action $action"))
    end
    nothing
end
