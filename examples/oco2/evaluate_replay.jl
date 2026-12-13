#!/usr/bin/env julia
"""Run paired OCO fluorescence comparisons on complete mechanistic replay scenes."""
module OCOReplayEvaluation
using HDF5
using IMAPDOAS
using LinearAlgebra: diag, dot
using Statistics: mean
using TOML

# The retrieval product: CDF-5 with all spectra (written by `evaluate`).
const FORMAT = IMAPDOAS.RetrievalIO.CDF5()

attr(group, name) = read(attributes(group)[name])
identity_key(group) = (Int(attr(group,"frame")), Int(attr(group,"footprint")), Int64(attr(group,"sounding_id")))
function groups_by_identity(parent)
    result = Dict{Tuple{Int,Int,Int64},String}()
    for key in keys(parent)
        id = identity_key(parent[key])
        haskey(result,id) && error("duplicate frame, footprint and sounding ID: $id")
        result[id] = key
    end
    result
end
"""Product rows by frame, footprint and sounding ID."""
function rows_by_identity(column)
    result = Dict{Tuple{Int,Int,Int64},Int}()
    for row in eachindex(column("sounding_id"))
        id = (Int(column("frame")[row]), Int(column("footprint")[row]), Int64(column("sounding_id")[row]))
        haskey(result,id) && error("duplicate frame, footprint and sounding ID: $id")
        result[id] = row
    end
    result
end

function relative_sif(state, covariance, window)
    lo,hi = window.range_nm
    x = (window.reference_nm - (lo+hi)/2) / ((hi-lo)/2)
    basis = [IMAPDOAS.legendre(n,x) for n in 0:window.degree]
    n = length(basis)
    continuum = dot(basis,state[1:n])
    gradient = zeros(length(state))
    gradient[n+1] = inv(continuum)
    relative = state[n+1] / continuum
    gradient[1:n] .= -relative .* basis ./ continuum
    (; relative, sigma=sqrt(max(0,dot(gradient,covariance,gradient))))
end

function reference_state(ref, data, id)
    state = read(ref["state"])
    gas = id == "w758" ? "h2o_slant_kg_m2" : "reflector_pressure_hpa"
    names = read(ref["state_names"])
    names[end-2:end] == ["sif","shift_nm",gas] || error("unexpected reference state layout for $id")
    jac = ones(length(state))
    jac[end-1] = 1000
    state[end-1] *= jac[end-1]
    initial_gas = read(ref["gas_initial"])
    if id == "w758"
        anchor = read(data["h2o_anchor_kg_m2"])
        jac[end] = inv(state[end])
        state[end] = log(state[end]/anchor)
        initial_gas = log(initial_gas/anchor)
    end
    (; state, covariance=read(ref["posterior_covariance"]) .* (jac * jac'), initial_gas)
end

# `fit` is the product's fit (`read_fit`), `stored_pixel` its detector pixels and
# `previous_prior` its `previous_frame_prior` flag.
function compare_fit(fit, stored_pixel, previous_prior, data, ref, window, shift)
    id = window.id
    y, noise, wavelength = (vec(read(data[k])) for k in ("radiance","noise_sigma","detector_nm"))
    isnothing(fit.spectra) && error("the product keeps no spectra (product.spectra = \"all\")")
    mask = Bool.(fit.spectra.mask)
    mask_source = haskey(ref,"mask") ? "reference" : "scene"
    reference_mask = haskey(ref,"mask") ? Bool.(read(ref["mask"])) : isfinite.(y) .& isfinite.(noise) .& (noise .> 0)
    mask == reference_mask || error("$id detector mask mismatch")
    n = length(mask)
    mask_count = count(mask)
    all(isfinite,noise[mask]) && all(>(0),noise[mask]) && mask_count>0 || error("$id invalid reference weights")
    actual_wave = fit.spectra.detector_nm
    actual_wave == wavelength || error("$id wavelength mismatch (recipe may clip retained channels)")
    pixels_available = haskey(data,"detector_pixel")
    if pixels_available
        pixel = read(data["detector_pixel"])
        pixel == stored_pixel && all(>(0),diff(pixel)) || error("$id detector pixel mismatch")
    end
    state = fit.state
    names = fit.names
    expected_names = vcat(["$id.P$k" for k in 0:window.degree], ["$id.sif"], window.states)
    names == expected_names || error("$id unexpected state layout: $names")
    # States by name; the reference uses the same order (checked above and in `reference_state`).
    shift_index = only(findall(==(shift.id),names))
    gas_index = only(findall(==(last(window.states)),names))
    model, ref_model = fit.spectra.modeled, read(ref["fitted_radiance"])
    length(ref_model) == n || error("$id reference fitted spectrum length differs")
    x = reference_state(ref,data,id)
    cov = fit.covariance
    reference_sigma = sqrt.(diag(x.covariance))
    posterior_positive = all(>(0),reference_sigma)
    rel = relative_sif(state,cov,window)
    ref_rel = relative_sif(x.state,x.covariance,window)
    ref_sif = read(ref["relative_sif"])
    isfinite(ref_rel.relative) && !isapprox(ref_rel.relative,ref_sif;atol=5e-12,rtol=1e-10) &&
        error("$id reporting wavelength or reference continuum differs")
    chi2, ref_chi2 = fit.chi2, read(ref["reduced_chi2"])
    dof, ref_dof = fit.dof, read(ref["effective_parameter_count"])
    delta = (model[mask] .- ref_model[mask]) ./ noise[mask]
    ref_prior_sigma = 1000*read(ref["shift_sigma_nm"])
    prior, sigma, initial = fit.nonlinear_prior_mean, fit.nonlinear_prior_sigma, fit.nonlinear_initial
    status = fit.status
    # The nonlinear prior and initial vectors follow the window's nonlinear states.
    shift_state, gas_state = (only(findall(==(s),window.states)) for s in (shift.id,last(window.states)))
    upper = IMAPDOAS.quantity(data,"prior_upper/$(shift.id)",shift.upper)
    # The walking prior's rule: the recipe's fit acceptance, the χ² ceiling and the bound margin.
    accepted = fit.accepted && chi2 <= shift.accept_chi2 &&
               IMAPDOAS.inside_walk_bounds(state[shift_index],shift.lower,upper)
    (; window=id, channels=n, used=mask_count, mask_source, mask_equal=true, wavelength_equal=true,
       detector_pixel_checked=pixels_available, status, reference_converged=Bool(read(ref["converged"])),
       iterations=fit.iterations, reference_iterations=read(ref["iterations"]),
       chi2, reference_chi2=ref_chi2, delta_chi2=chi2-ref_chi2, dof, reference_dof=ref_dof,
       relative_sif=rel.relative, reference_relative_sif=ref_sif, delta_relative_sif=rel.relative-ref_sif,
       relative_sif_sigma=rel.sigma, reference_relative_sif_sigma=ref_rel.sigma,
       state_max_sigma=posterior_positive ? maximum(abs,(state-x.state)./reference_sigma) : NaN,
       covariance_max_scaled=posterior_positive ? maximum(abs,(cov-x.covariance)./(reference_sigma*reference_sigma')) : NaN,
       ak_diag_max=maximum(abs,diag(fit.averaging_kernel)-read(ref["averaging_kernel_diagonal"])),
       model_rms_sigma=sqrt(mean(abs2,delta)), model_max_sigma=maximum(abs,delta),
       previous_prior, reference_previous_prior=isfinite(ref_prior_sigma),
       next_prior_accepted=accepted, reference_next_prior_accepted=Bool(read(ref["shift_chain_accepted"])),
       shift_prior_pm=prior[shift_state], reference_shift_prior_pm=1000*read(ref["shift_prior_nm"]),
       shift_prior_sigma_pm=sigma[shift_state], reference_shift_prior_sigma_pm=ref_prior_sigma,
       shift_initial_pm=initial[shift_state], reference_shift_initial_pm=1000*read(ref["shift_initial_nm"]),
       shift_pm=state[shift_index], reference_shift_pm=x.state[shift_index],
       gas_initial=initial[gas_state], reference_gas_initial=x.initial_gas, gas_state=state[gas_index], reference_gas_state=x.state[gas_index])
end

function compare(scene, result, recipe, dest)
    variables = Dict{String,Any}()
    column(name) = get!(() -> IMAPDOAS.RetrievalIO.read_variable(FORMAT,result,name),variables,name)
    product = IMAPDOAS.ColumnarProduct(FORMAT,result)
    solutions = rows_by_identity(column)
    rows = collect(eachindex(column("sounding_id")))
    fits = Dict(w.id => read_fit(FORMAT,result,rows,w.id) for w in recipe.windows)
    h5open(scene,"r") do source
        inputs = source["soundings"]
        scenes = groups_by_identity(inputs)
        keys(scenes) == keys(solutions) || error("sounding identities differ")
        for (oracle, filename) in (("reference","paired.csv"),("historical","historical.csv"))
            open(joinpath(dest,filename),"w") do io
                firstrow = true
                for ident in sort(collect(keys(scenes)))
                    node = inputs[scenes[ident]]
                    r = solutions[ident]
                    for w in recipe.windows
                        fit = fits[w.id][r]
                        isnothing(fit) && error("$(w.id) has no fit for input $ident")
                        shift = only(s for s in IMAPDOAS.window_states(recipe,w) if s.kind isa Shift)
                        pixel = IMAPDOAS.window_pixels(product,w.id,"detector_pixel",1,r)
                        previous_prior = Bool(column("$(w.id)__previous_frame_prior")[r])
                        fields = compare_fit(fit,pixel,previous_prior,node["windows/$(w.id)"],node["$oracle/$(w.id)"],w,shift)
                        row = (; frame=ident[1], footprint=ident[2], sounding_id=ident[3], fields...)
                        firstrow && println(io,join(keys(row),','))
                        println(io,join(values(row),','))
                        firstrow = false
                    end
                end
            end
        end
    end
end

function evaluate(scene, destination, recipe_path=joinpath(@__DIR__,"recipe.toml"))
    ispath(destination) && error("choose a new output directory")
    root = abspath(destination)
    mkpath(dirname(root))
    recipe = read_recipe(recipe_path)
    h5open(scene,"r") do f
        for (key,node) in pairs(groups_by_identity(f["soundings"])), w in recipe.windows
            wavelength = read(f["soundings/$node/windows/$(w.id)/detector_nm"])
            mapped = f["soundings/$node/windows/$(w.id)"]
            fixed = Bool(IMAPDOAS.quantity(mapped,"fixed_detector_pixels",false))
            fixed || all(x -> w.range_nm[1] <= x <= w.range_nm[2],wavelength) ||
                error("$key $(w.id): mechanistic channels span $(extrema(wavelength)), outside recipe $(w.range_nm)")
        end
    end
    mktempdir(dirname(root)) do temp
        runfile = joinpath(temp,"run.toml")
        # compare_fit and compare_idp.jl read the spectra.
        settings = Dict("run_version"=>1,"recipe"=>abspath(recipe_path),"scene"=>abspath(scene),
                        "output"=>"result_cpu.nc","backend"=>"cpu","precision"=>"Float64",
                        "product"=>Dict("spectra"=>"all"))
        open(io -> TOML.print(io,settings;sorted=true),runfile,"w")
        result = run_retrieval(read_run(runfile))
        compare(scene,result,recipe,temp)
        mv(temp,root)
    end
    println(joinpath(root,"paired.csv"))
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (2,3) || error("usage: evaluate_replay.jl SCENE.h5 NEW_DIRECTORY [RECIPE.toml]")
    OCOReplayEvaluation.evaluate(ARGS...)
end
