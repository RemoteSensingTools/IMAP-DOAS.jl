"""Print the same window groups and state order used by the retrieval."""
function inspect(io::IO,r::Recipe)
    println(io,"IMAP-DOAS    ",nameof(typeof(r.algorithm)),"    max_iter=",r.algorithm.max_iter,"    tolerance=",r.algorithm.tol)
    for ids in connected_windows(r.windows)
        ws = Tuple(r.windows[k] for k in ids)
        println(io,"Fit ",join([w.id for w in ws]," + "))
        for w in ws
            println(io,"  ",w.id,"   ",w.range_nm," nm   report ",w.reference_nm," nm")
            println(io,"    ",nameof(typeof(w.continuum))," Legendre 0:",w.degree,"   ",nameof(typeof(w.emission)),
                    "   fixed gases ",join(w.fixed_gases,", "))
        end
        grouped = map(w->(;w,states=window_states(r, w)),ws)
        linear,states = layout(grouped)
        println(io,"  Linear: ",join(linear,", "))
        for s in states
            println(io,"  ",s.id,"  ",nameof(typeof(s.kind))," ",s.species,"  prior ",s.mean," ± ",s.sigma,
                    " ",s.unit,"   bounds ",(s.lower,s.upper),"   windows ",join([w.id for w in ws if s.id in w.states],", "))
        end
    end
    nothing
end
inspect(r::Recipe) = inspect(stdout,r)
"""Validate a run file, including its input spectral dimensions and model bindings."""
function validate(r::Run)
    isfile(r.scene) || throw(ArgumentError("scene does not exist: $(r.scene)"))
    prepare(r)
    r
end
function write_result(g::Group,fit)
    for key in (:state,:units,:names,:covariance,:averaging_kernel,:modeled,:residual,:chi2,:dof,:iterations,:detector_nm,:window_channel_count,:nonlinear_prior_mean,:nonlinear_prior_sigma,:nonlinear_initial)
        g[string(key)] = getproperty(fit,key)
    end
    g["mask"] = UInt8.(fit.mask)
    attributes(g)["status"] = String(fit.status)
    attributes(g)["previous_frame_prior"] = Int(fit.used_previous)
    for (id,product) in fit.columns, key in propertynames(product)
        g["columns/$id/$key"] = getproperty(product,key)
    end
end
"""Run the retrieval and atomically write a new HDF5 result with its science provenance."""
function run_retrieval(r::Run)
    r.output in (r.scene,r.recipe_path) && throw(ArgumentError("output overlaps an input"))
    ispath(r.output) && throw(ArgumentError("output already exists: $(r.output)"))
    scenes = prepare(r)
    fits = retrieve_batch(r.recipe,scenes;backend=r.backend)
    mkpath(dirname(r.output))
    tmp,handle = mktemp(dirname(r.output))
    close(handle)
    try
        h5open(tmp,"w") do f
            a = attributes(f)
            a["package"] = "IMAP-DOAS.jl $(pkgversion(@__MODULE__))"
            a["scene"] = r.scene
            a["scene_sha256"] = bytes2hex(open(sha256,r.scene))
            a["recipe_sha256"] = bytes2hex(open(sha256,r.recipe_path))
            for (id,source) in r.recipe.spectroscopy
                if hasproperty(source,:path)
                    a["spectroscopy_$(id)_sha256"] = bytes2hex(open(sha256,source.path))
                end
            end
            a["recipe_toml"] = read(r.recipe_path,String)
            a["backend"] = string(nameof(typeof(r.backend)))
            a["precision"] = string(r.precision)
            a["atmospheric_absorption_version"] = string(pkgversion(AA))
            a["optimal_estimation_version"] = string(pkgversion(OE))
            for (i,groups) in pairs(fits),group in groups,(j,fit) in pairs(group.fits)
                id = join(group.windows,"+")
                g = create_group(f,"soundings/$i/$id/$j")
                attributes(g)["frame"] = group.frame
                attributes(g)["footprint"] = group.footprint
                write_result(g,fit)
            end
        end
        mv(tmp,r.output)
    finally
        isfile(tmp) && rm(tmp)
    end
    r.output
end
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
