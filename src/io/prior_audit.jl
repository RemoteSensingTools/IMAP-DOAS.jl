# The prior audit of a retrieval product: per nonlinear state, where its prior
# center, uncertainty and first guess came from (`explain_prior`). The recipe
# rules are written once per product (`prior_rule`); the per-row trace codes
# its source labels (`register_codes!`).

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

"""
    explain_prior(format, product, sounding_id, state)
    explain_prior(format, product, state; sounding_index=1)

Read a fitted nonlinear state's prior, uncertainty, origin, bounds and starting
value from a columnar retrieval product. `sounding_index` selects a one-based
product row, including prepared scenes without unique mission sounding IDs.
`center === nothing` denotes zero prior precision. For a walking prior, `rule`
and `previous_frame` identify how the previous posterior entered the fit.

The product must keep the prior trace (`product.omit` without `prior_trace`).
`window` is the fit group that fitted the state. Products store the posterior
standard deviation in Float32, so `posterior_sigma` has Float32 precision.
"""
function explain_prior(format::RetrievalIO.ProductFormat, path::AbstractString, id::Integer, state::AbstractString)
    p = ColumnarProduct(format, path)
    matches = findall(==(id), stored(p, "sounding_id"))
    isempty(matches) && throw(ArgumentError("unknown sounding ID $id"))
    length(matches) == 1 || throw(ArgumentError("sounding ID $id repeats; use sounding_index"))
    return prior_explanation(p, only(matches), state)
end
explain_prior(format::RetrievalIO.ProductFormat, path::AbstractString, state::AbstractString; sounding_index::Integer=1) =
    prior_explanation(ColumnarProduct(format, path), sounding_index, state)

"""Global attributes `explain_prior` returns as provenance besides the input SHA-256s (`*_sha256`)."""
const PRIOR_PROVENANCE_ATTRIBUTES = ("scene", "l1b", "met", "package", "recipe_source", "recipe_path", "recipe_directory",
                                     "atmospheric_absorption_version", "optimal_estimation_version")
"""SHA-256 attributes of the product itself rather than of its inputs."""
const PRODUCT_SHA256_ATTRIBUTES = ("schema_sha256",)

function prior_explanation(p, row, state)
    haskey(p.attributes, "prior_audit_rules_toml") || throw(ArgumentError("product has no prior audit (requires a new retrieval)"))
    product_attribute(p, "prior_audit_version") == COLUMNAR_PRIOR_AUDIT_VERSION || throw(ArgumentError("unsupported prior audit version"))
    ids = stored(p, "sounding_id")
    row in eachindex(ids) && stored(p, RetrievalIO.ROW_WRITTEN_VARIABLE)[row] == 1 ||
        throw(ArgumentError("unknown sounding index $row"))
    linear_match = false
    for g in text_list(product_attribute(p, FIT_GROUPS_ATTRIBUTE))
        n(x) = group_column(g, x)
        stored(p, n("fit_present"))[row] == 1 || continue
        names = stored(p, n(STATE_SUFFIX))
        j = findfirst(==(state), names)
        (isnothing(j) || stored(p, n("state_fitted"))[j, row] != 1) && continue
        # A generated linear coefficient can share its name with a fitted state.
        k = n(NONLINEAR_SUFFIX) in p.names ? findfirst(==(state), stored(p, n(NONLINEAR_SUFFIX))) : nothing
        if isnothing(k)
            linear_match = true
            continue
        end
        trace(key) = stored(p, n("prior_" * key), "the product leaves out the prior trace (product.omit)")[k, row]
        labels = text_list(product_attribute(p, "prior_audit_sources"))
        sequence = labels[trace("sequence_status")]
        mean_source, sigma_source = labels[trace("mean_source")], labels[trace("sigma_source")]
        initial_source = labels[trace("initial_source")]
        base_mean, base_sigma = trace("base_mean"), trace("base_sigma")
        center, sigma = stored(p, n("nonlinear_prior_mean"))[k, row], stored(p, n("nonlinear_prior_sigma"))[k, row]
        provenance = Dict(name => value for (name, value) in p.attributes if
            (endswith(name, "_sha256") && !(name in PRODUCT_SHA256_ATTRIBUTES)) || name in PRIOR_PROVENANCE_ATTRIBUTES)
        fixed = get(p.attributes, "native_fixed_inputs_toml", nothing)
        rule = TOML.parse(product_attribute(p, "prior_audit_rules_toml"))[state]
        return (; state, window=g, sounding_id=ids[row], frame=Int(stored(p, "frame")[row]),
            footprint=Int(stored(p, "footprint")[row]), unit=rule["unit"], rule, provenance,
            fixed_inputs=isnothing(fixed) ? nothing : TOML.parse(fixed),
            base_center=isfinite(base_sigma) ? base_mean : nothing, base_initial=base_mean, base_sigma,
            base_center_source=mean_source, base_sigma_source=sigma_source,
            center=isfinite(sigma) ? center : nothing, sigma,
            center_source=sequence == "previous_accepted" ? "previous_posterior" : mean_source,
            sigma_source=sequence == "previous_accepted" ? "posterior_plus_process_variance" : sigma_source,
            initial=stored(p, n("nonlinear_initial"))[k, row],
            initial_source=initial_source == "base" ? mean_source : initial_source,
            bounds=(trace("lower"), trace("upper")), sequence_status=sequence,
            previous_frame=Int(trace("previous_frame")), previous_sounding_id=trace("previous_sounding_id"),
            warm_started=Bool(trace("warm_started")), fitted=stored(p, n("state"))[j, row],
            posterior_sigma=Float64(stored(p, n("posterior_sigma"))[j, row]))
    end
    linear_match && throw(ArgumentError("$state is a projected linear coefficient"))
    throw(ArgumentError("no fitted nonlinear state '$state' in product row $row"))
end
