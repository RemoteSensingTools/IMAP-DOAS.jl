# Usage: julia --project=test examples/oco2/native/check_inference.jl [--driver] small-cpu-run.toml
using IMAPDOAS, InstrumentOperator, JET

audit_modules() = (IMAPDOAS, Base.get_extension(IMAPDOAS, :IMAPDOASInstrumentOperatorExt))

"""Trace both file entry points, printing every JET finding before returning the pass status."""
function check_driver(path)
    job = read_run(path)
    job.backend isa CPU || throw(ArgumentError("use a CPU run TOML for this host inference check"))
    types = Tuple{typeof(job)}
    passed = true
    for entry in (prepare, run_retrieval)
        report = JET.report_opt(entry, types; target_modules=audit_modules(), skip_noncompileable_calls=false)
        result = Base.infer_return_type(entry, types)
        count = length(JET.get_reports(report))
        println(entry, " (", job.precision, ") findings=", count, " inferred=", result)
        show(stdout, MIME"text/plain"(), report)
        println()
        passed &= iszero(count) && isconcretetype(result)
    end
    return passed
end

"""Audit each distinct prepared window and inverse-problem layout in a small CPU selection."""
function check_inference(path)
    run = read_run(path)
    run.backend isa CPU || throw(ArgumentError("use a CPU run TOML for this host inference check"))
    modules = audit_modules()
    analyzed = Set{Tuple}()
    function check(label, f, args...)
        types = Tuple{map(Core.Typeof,args)...}
        signature = (typeof(f),types)
        signature in analyzed && return
        push!(analyzed,signature)
        report = JET.report_opt(f,types;target_modules=modules,skip_noncompileable_calls=false)
        result_type = Base.infer_return_type(f,types)
        println(label," (",run.precision,")")
        show(stdout,MIME"text/plain"(),report)
        println()
        isempty(JET.get_reports(report)) || error("Inference check failed for $label")
        isconcretetype(result_type) || error("Julia inferred an abstract result for $label")
        if result_type <: AbstractVector
            all(isconcretetype,Base.uniontypes(eltype(result_type))) ||
                error("Julia inferred abstract collection elements for $label")
        end
    end
    history = IMAPDOAS.walk_history(run.precision)
    scenes = prepare(run)
    any(s -> s.status === :ready,scenes) || error("The selected soundings contain no ready windows")
    check("Complete batch",retrieve_batch,run.recipe,scenes)
    for scene in scenes
        scene.status === :ready || continue
        check("Complete retrieval",retrieve,run.recipe,scene)
        if !isempty(run.recipe.column_ratios)
            fits = retrieve(run.recipe,scene)
            for ratio in run.recipe.column_ratios
                check("Column ratio $(ratio.id)",column_ratio,ratio,fits)
            end
        end
        for group in scene.groups
            fit_inputs(group,scene,history) = IMAPDOAS.group_inputs(group,scene,history;run.recipe.acceptance)
            args = fit_inputs(group,scene,history)
            check("Fit inputs",fit_inputs,group,scene,history)
            for window in group
                ids = [state.id for state in args.states]
                cols = axes(args.y,2)
                check("$(window.window.id) forward model construction",IMAPDOAS.window_design,window,ids,CPU(),cols)
                design = IMAPDOAS.window_design(window,ids,CPU(),cols)
                check("$(window.window.id) forward model",design,args.initial)
            end
        end
    end
    # Frames of one footprint share detector sampling and are fitted by one batched solve.
    ready = filter(s -> s.status === :ready,scenes)
    for fp in unique(s.footprint for s in ready)
        same = filter(s -> s.footprint == fp && typeof(s) == typeof(first(ready)),ready)
        isempty(same) && continue
        for g in eachindex(first(same).groups)
            groups = [s.groups[g] for s in same]
            inputs = [IMAPDOAS.group_inputs(x,s,history;run.recipe.acceptance) for (x,s) in zip(groups,same)]
            stacked_fit(args...) = IMAPDOAS.stacked_fit(args...;jacobian=IMAPDOAS.nonlinear_jacobian(run.recipe))
            check("Stacked fit",stacked_fit,groups,inputs,run.recipe.algorithm,CPU(),IdDict{Any,Any}())
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE)==@__FILE__
    if length(ARGS) == 2 && first(ARGS) == "--driver"
        check_driver(last(ARGS)) || exit(1)
    elseif length(ARGS) == 1
        check_inference(only(ARGS))
    else
        error("usage: check_inference.jl [--driver] small-cpu-run.toml")
    end
end
