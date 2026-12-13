# Summarize fitted nonlinear states and their priors from a native orbit product.
import IMAPDOAS
using IMAPDOAS: read_fit, text_list
using IMAPDOAS.RetrievalIO: read_attributes, read_variable, variable_names
using Statistics: median, quantile
using TOML

const FORMAT = IMAPDOAS.RetrievalIO.CDF5()

"""Report fitted values and departures from finite prior centers, grouped by state and sequence decision."""
function summarize_priors(product, destination)
    # Each sample holds the fitted coordinate, prior center and prior standard deviation.
    samples = Dict{NTuple{5,String},Vector{NTuple{3,Float64}}}()
    attributes = read_attributes(FORMAT, product)
    sources = text_list(attributes["prior_audit_sources"])
    rules = TOML.parse(attributes["prior_audit_rules_toml"])
    names = variable_names(FORMAT, product)
    rows = eachindex(read_variable(FORMAT, product, "sounding_id"))
    traced = 0
    for window in text_list(attributes["fit_groups"])
        # The prior trace is stored per declared nonlinear state; products written with its default omit lack it.
        "$(window)__prior_sequence_status" in names || continue
        traced += 1
        declared = read_variable(FORMAT, product, "$(window)__nonlinear_states")
        base_mean, base_sigma, sequence_status = (read_variable(FORMAT, product, "$(window)__prior_$key")
                                                  for key in ("base_mean", "base_sigma", "sequence_status"))
        for (row, fit) in zip(rows, read_fit(FORMAT, product, rows, window))
            (isnothing(fit) || fit.status != "converged") && continue
            for (k, id) in enumerate(fit.nonlinear)
                i = findfirst(==(id), declared)
                fitted = fit.state[findfirst(==(id), fit.names)]
                sequence = sources[sequence_status[i,row]]
                for (law, center, sigma) in (("base",base_mean[i,row],base_sigma[i,row]),
                                             ("applied",fit.nonlinear_prior_mean[k],fit.nonlinear_prior_sigma[k]))
                    key = (String(window),String(id),rules[id]["unit"],String(sequence),law)
                    push!(get!(() -> NTuple{3,Float64}[],samples,key),(fitted,center,sigma))
                end
            end
        end
    end
    traced > 0 || error("$(basename(product)) has no prior trace; write it with [product] omit = []")
    open(destination,"w") do io
        println(io,"window\tstate\tunit\tsequence\tprior\tconverged\tfinite_priors\tmedian_fitted\tmedian_departure\tp95_abs_departure\tmedian_prior_sigma\tp95_abs_departure_in_sigma")
        for key in sort!(collect(keys(samples)))
            values = samples[key]
            eligible = filter(x -> isfinite(x[2]) && 0 < x[3] < Inf,values)
            delta = [x[1]-x[2] for x in eligible]
            sigmas = last.(eligible)
            stats = isempty(delta) ? ("NA","NA","NA","NA") :
                (median(delta),quantile(abs.(delta),0.95),median(sigmas),quantile(abs.(delta ./ sigmas),0.95))
            println(io,join((key...,length(values),length(delta),median(first.(values)),stats...),'\t'))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: summarize_priors.jl NATIVE.nc SUMMARY.tsv")
    summarize_priors(ARGS...)
end
