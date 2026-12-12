# The prior audit of the sounding-HDF5 product: per nonlinear state, where its prior
# center, uncertainty and first guess came from (`explain_prior`).

# One HDF5 compound row per nonlinear state. Source strings repeat across an
# orbit, so the writer stores them once and each row refers to their indices.
struct PriorAuditRow
    base_mean::Float64
    base_sigma::Float64
    lower::Float64
    upper::Float64
    previous_frame::Int64
    previous_sounding_id::Int64
    mean_source::UInt32
    sigma_source::UInt32
    sequence_status::UInt32
    initial_source::UInt32
    warm_started::UInt8
end

function write_prior_trace(g, trace, sources)
    isempty(trace) && return
    code(label) = get!(() -> UInt32(length(sources)+1),sources,label)
    g["prior_trace"] = [PriorAuditRow(t.base_mean,t.base_sigma,t.lower,t.upper,
        t.previous_frame,t.previous_sounding_id,code(t.mean_source),code(t.sigma_source),
        code(t.sequence_status),code(t.initial_source),t.warm_started) for t in trace]
end

source_description(x::Specified) = string(x.value)
source_description(x::SceneField) = x.path
source_description(x::PhysicalEstimate) = string(nameof(typeof(x.provider)))
source_description(x) = string(nameof(typeof(x)))
source_description(::Nothing) = "supplied by provider"
prior_description(p::Uninformative) = "zero precision"
prior_description(p::GaussianPrior) = string(source_description(p.center)," ± ",source_description(p.uncertainty))
sequence_description(::Independent) = "independent"
sequence_description(p::PreviousAccepted) = "previous accepted frame, process σ=$(p.process_sigma)"

function prior_rule(state)
    rule = Dict{String,Any}("quantity"=>string(nameof(typeof(state.kind))),
        "configured"=>prior_description(state.prior),
        "unit"=>state.unit, "law"=>string(nameof(typeof(state.prior))),
        "sequence"=>string(nameof(typeof(state.sequence))), "legacy_overrides"=>state.legacy_prior)
    for (label,source) in prior_law_audit!(rule,state.prior)
        provider_audit!(rule,label,source)
    end
    kind_audit!(rule,state.kind)
    if !isempty(state.species)
        rule["species"] = state.species
        layer_audit!(rule,state.kind,state)
    end
    isnothing(state.prior.reason) || (rule["reason"] = state.prior.reason)
    isnothing(state.sequence.reason) || (rule["sequence_reason"] = state.sequence.reason)
    sequence_audit!(rule,state.sequence)
    return rule
end

# Each prior law records its own fields and returns its value sources by label.
function prior_law_audit!(rule,p::ProfileMarginal)
    rule["profile"] = p.profile
    rule["covariance_state_ids"] = p.ids
    rule["prior_covariance_row"] = p.block.covariance[p.index,:]
    return ()
end
prior_law_audit!(rule,p::GaussianPrior) = (("center",p.center),("uncertainty",p.uncertainty))
prior_law_audit!(rule,p::Uninformative) = (("initial",p.initial),)

# A physical provider records its module, version and inputs; other sources add nothing.
provider_audit!(rule,label,source) = nothing
function provider_audit!(rule,label,source::PhysicalEstimate)
    provider = typeof(source.provider)
    rule[label*"_provider"] = string(parentmodule(provider),".",nameof(provider))
    version = pkgversion(parentmodule(provider))
    isnothing(version) || (rule[label*"_provider_version"] = string(version))
    evidence = provider_provenance(source.provider)
    isempty(evidence) || (rule[label*"_provider_inputs"] = evidence)
    return nothing
end

kind_audit!(rule,kind::StateKind) = nothing
function kind_audit!(rule,kind::ProfileMode)
    rule["pressure_edges_hpa"] = kind.basis.pressure_edges_hpa
    rule["fractional_vmr_mode"] = kind.basis.vectors[:,kind.index]
    rule["mode_index"] = kind.index
    return nothing
end

# The layers of a gas state: pressure fractions of an archived subcolumn, else hPa bounds.
layer_audit!(rule,kind::StateKind,state) = (rule["pressure_hpa"] = collect(state.pressure_hpa); nothing)
layer_audit!(rule,kind::ArchivedOCOSubcolumn,state) = (rule["oco_pressure_fractions"] = collect(kind.fractions); nothing)

sequence_audit!(rule,sequence) = nothing
function sequence_audit!(rule,sequence::PreviousAccepted)
    rule["process_sigma"] = sequence.process_sigma
    rule["accept_chi2"] = sequence.accept_chi2
    return nothing
end

function write_prior_index(file,recipe,ids,sources)
    g = create_group(file,"prior_audit")
    try
        g["sounding_ids"] = ids
        isempty(sources) || (g["sources"] = sort!(collect(keys(sources));by=s->sources[s]))
        attributes(g)["version"] = 1
        rules = Dict(s.id=>prior_rule(s) for s in recipe.states)
        attributes(g)["rules_toml"] = sprint(io -> TOML.print(io,rules;sorted=true))
    finally
        close(g)
    end
end

function read_prior_explanation(file,index,state,column)
    haskey(file,"prior_audit") || throw(ArgumentError("product has no prior audit (requires a new retrieval)"))
    column > 0 || throw(ArgumentError("column must be positive"))
    haskey(file,"soundings/$index") || throw(ArgumentError("unknown sounding index $index"))
    sounding = file["soundings/$index"]
    audit = file["prior_audit"]
    read(attributes(audit)["version"]) == 1 || throw(ArgumentError("unsupported prior audit version"))
    linear_match = false
    for window in keys(sounding)
        path = "$window/$column"
        haskey(sounding,path) || continue
        group = sounding[path]
        names = read(group["names"])
        state in names || continue
        # A generated linear coefficient can share its name with a fitted state.
        if !haskey(group,"prior_trace")
            linear_match = true
            continue
        end
        rows = read(group["prior_trace"])
        nlinear = length(names) - length(rows)
        j = findnext(==(state),names,nlinear+1)
        if isnothing(j)
            linear_match = true
            continue
        end
        k = j - nlinear
        row = rows[k]
        labels = read(audit["sources"])
        center = read(group["nonlinear_prior_mean"])[k]
        sigma = read(group["nonlinear_prior_sigma"])[k]
        sequence = labels[row.sequence_status]
        mean_source = labels[row.mean_source]
        sigma_source = labels[row.sigma_source]
        rule = TOML.parse(read(attributes(audit)["rules_toml"]))[state]
        meta = attributes(file)
        provenance = Dict(name=>read(meta[name]) for name in keys(meta) if
            endswith(name,"_sha256") || name in ("scene","l1b","met","package","recipe_source","recipe_path","recipe_directory","atmospheric_absorption_version","optimal_estimation_version"))
        fixed_inputs = haskey(meta,"native_fixed_inputs_toml") ? TOML.parse(read(meta["native_fixed_inputs_toml"])) : nothing
        a = attributes(sounding)
        return (; state, window, column, sounding_id=read(a["sounding_id"]),
            frame=read(a["frame"]), footprint=read(a["footprint"]), unit=rule["unit"], rule, provenance, fixed_inputs,
            base_center=isfinite(row.base_sigma) ? row.base_mean : nothing,
            base_initial=row.base_mean, base_sigma=row.base_sigma,
            base_center_source=mean_source, base_sigma_source=sigma_source,
            center=isfinite(sigma) ? center : nothing, sigma,
            center_source=sequence == "previous_accepted" ? "previous_posterior" : mean_source,
            sigma_source=sequence == "previous_accepted" ? "posterior_plus_process_variance" : sigma_source,
            initial=read(group["nonlinear_initial"])[k],
            initial_source=labels[row.initial_source] == "base" ? mean_source : labels[row.initial_source], bounds=(row.lower,row.upper),
            sequence_status=sequence, previous_frame=row.previous_frame,
            previous_sounding_id=row.previous_sounding_id, warm_started=Bool(row.warm_started),
            fitted=read(group["state"])[j], posterior_sigma=sqrt(max(0,group["covariance"][j,j])))
    end
    linear_match && throw(ArgumentError("$state is a projected linear coefficient"))
    throw(ArgumentError("no fitted nonlinear state '$state' at sounding index $index, column $column"))
end

"""
    explain_prior(result_file, sounding_id, state; column=1)
    explain_prior(result_file, state; sounding_index=1, column=1)

Read a fitted nonlinear state's prior, uncertainty, origin, bounds and starting
value from a retrieval product. `center === nothing` denotes zero prior
precision. For a walking prior, `rule` and `previous_frame` identify how the
previous posterior entered the fit. `sounding_index` selects a one-based output
record, including prepared scenes without unique mission sounding IDs.
"""
function explain_prior(file::AbstractString,id::Integer,state::AbstractString;column::Integer=1)
    h5open(file,"r") do f
        haskey(f,"prior_audit/sounding_ids") || throw(ArgumentError("product has no prior audit (requires a new retrieval)"))
        matches = findall(==(id),read(f["prior_audit/sounding_ids"]))
        isempty(matches) && throw(ArgumentError("unknown sounding ID $id"))
        length(matches)==1 || throw(ArgumentError("sounding ID $id repeats; use sounding_index"))
        read_prior_explanation(f,only(matches),state,column)
    end
end

function explain_prior(file::AbstractString,state::AbstractString;sounding_index::Integer=1,column::Integer=1)
    h5open(f->read_prior_explanation(f,sounding_index,state,column),file,"r")
end
