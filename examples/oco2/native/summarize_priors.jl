# Summarize fitted nonlinear states and their priors from a native HDF5 orbit.
using HDF5: h5open, read_attribute
using Statistics: median, quantile
using TOML

"""Report fitted values and departures from finite prior centers, grouped by state and sequence decision."""
function summarize_priors(product, destination)
    # Each sample holds the fitted coordinate, prior center and prior standard deviation.
    samples = Dict{NTuple{5,String},Vector{NTuple{3,Float64}}}()
    h5open(product,"r") do file
        audit = file["prior_audit"]
        sources = read(audit,"sources")
        rules = TOML.parse(read_attribute(audit,"rules_toml"))
        soundings = file["soundings"]
        for slot in keys(soundings)
            sounding = soundings[slot]
            for window in keys(sounding)
                path = window * "/1"
                haskey(sounding,path * "/prior_trace") || continue
                group = sounding[path]
                if read_attribute(group,"status") != "converged"
                    close(group)
                    continue
                end
                rows = read(group,"prior_trace")
                ids = last(read(group,"names"),length(rows))
                fitted = last(read(group,"state"),length(rows))
                centers = read(group,"nonlinear_prior_mean")
                sigmas = read(group,"nonlinear_prior_sigma")
                for i in eachindex(rows)
                    id, row = ids[i], rows[i]
                    sequence = sources[row.sequence_status]
                    for (law, center, sigma) in (("base",row.base_mean,row.base_sigma),
                                                 ("applied",centers[i],sigmas[i]))
                        key = (window,id,rules[id]["unit"],sequence,law)
                        push!(get!(() -> NTuple{3,Float64}[],samples,key),(fitted[i],center,sigma))
                    end
                end
                close(group)
            end
            close(sounding)
        end
    end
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
    length(ARGS) == 2 || error("usage: summarize_priors.jl NATIVE.h5 SUMMARY.tsv")
    summarize_priors(ARGS...)
end
