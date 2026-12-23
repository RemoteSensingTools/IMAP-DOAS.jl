# Comparison of fits from different models of the same soundings (`compare_models`)
# and posterior gas profiles on a common pressure grid (`profile_diagnostics`).

struct ModelComparison{F,R,P}
    sounding_id::Int64
    frame::Int
    footprint::Int
    input_status::Symbol
    fits::F
    summary::R
    profile_inputs::P
end

function Base.show(io::IO,::MIME"text/plain",c::ModelComparison)
    println(io,"Matched retrievals   sounding ",c.sounding_id,"   frame ",c.frame,"   footprint ",c.footprint,"   ",c.input_status)
    println(io,"model   windows   column   status   common channels   total DOFS   reduced χ²   common RMS/σ")
    for r in c.summary
        println(io,r.model,"   ",join(r.windows,"+"),"   ",r.sounding,"   ",r.status,"   ",r.common_channels,
                "   ",round(r.dof;digits=3),"   ",round(r.reduced_chi2;digits=4),"   ",round(r.common_rms_sigma;digits=4))
    end
end
Base.show(io::IO,c::ModelComparison) = print(io,"ModelComparison(",join(keys(c.fits),", "),", ",length(c.summary)," rows)")

"""
    compare_models(models::NamedTuple, observations; backend=CPU(), precision=Float64)

Fit named model variants to the same in-memory window observations. Returns complete retrievals in `.fits` and a table in `.summary`. Models must use
the same fit groups and physical detector samples. For each group and sounding,
`common_rms_sigma` uses the intersection of accepted channels and radiance noise
from the first model. Each model's reduced χ² retains its own fit domain and
weights. Failed fits and groups with no common channels report a NaN RMS in
the arithmetic precision of the residual and reference noise.
"""
function compare_models(models::NamedTuple, observations::AbstractDict; backend=CPU(), precision=Float64)
    length(models)>=2 || throw(ArgumentError("compare_models requires at least two named variants"))
    scenes = map(m -> prepare(m,observations;backend,precision,shared_with=values(models)),models)
    fits = NamedTuple{keys(models)}(map((m,s) -> retrieve(m,s;backend),values(models),values(scenes)))
    return comparison_rows(scenes,fits)
end

"""
    compare_models(models::NamedTuple, input; backend=CPU(), precision=Float64)

Compare models on a prepared HDF5 file or a selected native OCO input. Returns one comparison per sounding,
including its native ID, frame and footprint. Each model carries its own
sequence history through the sounding series.
"""
function compare_models(models::NamedTuple,input::Union{AbstractString,OCOInput};backend=CPU(),precision=Float64,fire_sounding_ids=Set{Int64}())
    length(models)>=2 || throw(ArgumentError("compare_models requires at least two named variants"))
    series = map(m->prepare(m,input;backend,precision,fire_sounding_ids,shared_with=values(models)),models)
    fits = NamedTuple{keys(models)}(map((m,ss)->retrieve_batch(m,ss;backend),values(models),values(series)))
    scene_key(s) = (s.sounding_id,s.frame,s.footprint)
    base = first(series)
    first_keys = map(scene_key,base)
    indices = map(series) do ss
        other = map(scene_key,ss)
        other==first_keys && return collect(eachindex(ss))
        allunique(other) && allunique(first_keys) && Set(other)==Set(first_keys) ||
            throw(ArgumentError("comparison needs matching sounding IDs, frames and footprints"))
        positions = Dict(k=>i for (i,k) in pairs(other))
        return [positions[k] for k in first_keys]
    end
    return map(eachindex(base)) do j
        ix = map(v->v[j],indices)
        scenes = NamedTuple{keys(models)}(map(getindex,values(series),values(ix)))
        results = NamedTuple{keys(models)}(map(getindex,values(fits),values(ix)))
        comparison_rows(scenes,results)
    end
end

comparison_groups(groups::PreparedWindowGroups) = groups.windows
comparison_groups(groups) = groups

function comparison_rows(scenes,fits)
    reference = first(scenes)
    reference_windows = comparison_groups(reference.groups)
    name(g) = sort!(String[w.window.id for w in g])
    reference_groups = Set{Vector{String}}(name(g) for g in reference_windows)
    for scene in scenes
        Set{Vector{String}}(name(g) for g in comparison_groups(scene.groups))==reference_groups ||
            throw(ArgumentError("comparison models must fit the same groups of windows"))
    end
    blocks = map(reference_windows) do rg
        ids = map(w -> w.window.id,Tuple(rg))
        sorted_ids = name(rg)
        variants = map(keys(scenes),values(scenes),values(fits)) do model,scene,results
            groups = comparison_groups(scene.groups)
            i = only(findall(g->name(g)==sorted_ids,groups))
            g = groups[i]
            # A Julia model may declare the same joint windows in any order.
            starts = cumsum([1;[length(w.detector_offset_nm) for w in g]])
            order = Int[]
            for w in rg
                k = only(findall(v->v.window.id==w.window.id,g))
                v = g[k]
                w.detector_ids==v.detector_ids && w.detector_nm==v.detector_nm &&
                    isequal(w.y,v.y) || throw(ArgumentError("unmatched detector samples or radiances in $(w.window.id)"))
                append!(order,starts[k]:starts[k+1]-1)
            end
            (; model, fits=results[i].fits, order)
        end
        map(eachindex(first(variants).fits)) do j
            σ = reduce(vcat,(w.noise[:,j] for w in rg))
            common = isfinite.(σ) .& (σ .> 0)
            for v in variants
                common .&= v.fits[j].mask[v.order]
            end
            map(variants) do v
                fit = v.fits[j]
                T = promote_type(eltype(fit.residual),eltype(σ))
                rms = fit.accepted && any(common) ?
                    sqrt(sum(abs2,fit.residual[v.order[common]] ./ σ[common])/count(common)) : T(NaN)
                (;model=v.model,windows=ids,sounding=j,status=fit.status,
                    channels=count(fit.mask),common_channels=count(common),dof=fit.dof,
                    reduced_chi2=fit.chi2,common_rms_sigma=rms)
            end
        end
    end
    rows = isempty(blocks) ? NamedTuple[] : collect(Iterators.flatten(Iterators.flatten(blocks)))
    # Retain just the profile metadata for on-demand diagnostics. ILS matrices
    # and layer spectra can be released when the comparison finishes.
    profile_inputs = map(scenes) do scene
        groups = comparison_groups(scene.groups)
        isempty(groups) && return Dict{String,NamedTuple}()
        Dict(w.window.id=>(;w.window,w.pressure_hpa,w.vmr,w.states,w.dry_air_column_molec_cm2,w.archived_layers) for g in groups for w in g)
    end
    return ModelComparison(reference.sounding_id,reference.frame,reference.footprint,reference.status,fits,rows,profile_inputs)
end

"""
    profile_diagnostics(comparison, variant::Symbol, window, gas; sounding=1)

Read a model variant's posterior profile on the physical pressure grid used
in a matched comparison. `sounding` selects a measurement column within the
scene. For example, `profile_diagnostics(result, :layers, :weak, Gas(:CO2))`
returns VMR and its covariance without preparing the spectroscopy again.
"""
function profile_diagnostics(c::ModelComparison,variant::Symbol,window,gas;sounding=1)
    haskey(c.fits,variant) || throw(ArgumentError("unknown comparison variant $variant"))
    return comparison_profile(c.fits,c.profile_inputs,variant,String(window),gas,sounding)
end

function comparison_profile(fits,inputs,variant,id,gas,sounding)
    return variant_profile(fits[variant],inputs[variant],variant,id,gas,sounding)
end

function comparison_profile(fits::NamedTuple{K},inputs::NamedTuple{K},variant,id,gas,sounding) where K
    return comparison_profile(K,values(fits),values(inputs),variant,id,gas,sounding)
end

comparison_profile(::Tuple{},::Tuple{},::Tuple{},variant,id,gas,sounding) =
    throw(ArgumentError("unknown comparison variant $variant"))

function comparison_profile(names::Tuple,fits::Tuple,inputs::Tuple,variant,id,gas,sounding)
    first(names) === variant &&
        return variant_profile(first(fits),first(inputs),variant,id,gas,sounding)
    return comparison_profile(Base.tail(names),Base.tail(fits),Base.tail(inputs),variant,id,gas,sounding)
end

function variant_profile(fits,inputs,variant,id,gas,sounding)
    prepared = get(inputs,id,nothing)
    isnothing(prepared) && throw(ArgumentError("no prepared window $id for $variant"))
    group = only(g for g in fits if id in g.windows)
    return profile_diagnostics(group.fits[sounding],prepared,gas)
end
