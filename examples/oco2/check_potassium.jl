"""Compare independently retrieved SIF and K I D1 against a broadband-only fit."""
module OCOPotassium
using IMAPDOAS, TOML, HDF5

function run_arm(scene_file, config, settings, arm, width, backend, fire_ids)
    table = deepcopy(config)
    w = table["windows"]["w770"]
    table["windows"] = Dict("w770"=>w)
    table["states"] = Dict(id=>table["states"][id] for id in w["states"])
    classified = arm == :classified
    if arm in (:protected, :protected_no_line, :classified)
        w["spike_eof"] = merge(settings["spike_eof"],Dict("fire_only"=>classified))
    end
    if arm in (:line, :protected, :classified)
        w["potassium"] = merge(settings["potassium"],Dict("lorentz_hwhm_nm"=>width,"fire_only"=>classified))
    end
    recipe = Recipe(table; directory=@__DIR__)
    scenes = classified ? prepare(recipe,scene_file;fire_sounding_ids=fire_ids) : prepare(recipe,scene_file)
    all(s->s.footprint==4,scenes) || error("this demonstration calibrates its protection for FP4")
    return zip(scenes,retrieve_batch(recipe,scenes;backend))
end

function export_fit(group, scene, fit, arm, width)
    w = only(only(scene.groups))
    spike = w.spike
    (isnothing(spike) || !spike.available) && error("supply a scene with raw SpikeEOF and nominal noise")
    use = fit.mask
    sif = findfirst(==("w770.sif"),fit.names)
    sif_product = only(fit.sif_products)
    idx = findfirst(==("w770.potassium_area"),fit.names)
    # L1B is photons per µm. Converting joules to mW cancels µm to nm.
    factor = w.radiance_scale * 6.62607015e-34 * 299792458 / (770.108e-9)
    area = sigma = corr = NaN
    if !isnothing(idx)
        product = fit.potassium_products["w770"]
        area,sigma = product.area_mw_m2_sr,product.sigma_mw_m2_sr
        if !isnothing(sif)
            corr = fit.covariance[sif,idx]/sqrt(fit.covariance[sif,sif]*fit.covariance[idx,idx])
        end
    end
    energy = @. w.radiance_scale * 6.62607015e-34 * 299792458 / (fit.detector_nm*1e-9)
    group["detector_pixel"] = w.pixel
    group["wavelength_nm"] = fit.detector_nm
    group["measured"] = vec(w.y).*energy
    group["modeled"] = fit.modeled.*energy
    group["residual"] = fit.residual.*energy
    group["sigma_nominal"] = vec(spike.nominal).*energy
    group["sigma_effective"] = vec(w.noise).*energy
    group["protected"] = UInt8.(spike.protected)
    group["spike_score"] = vec(spike.score)
    group["mask"] = UInt8.(use)
    index(name) = only(findall(==(name),fit.names))
    return (; sounding_id=scene.sounding_id,frame=scene.frame,footprint=scene.footprint,arm,
            lorentz_hwhm_nm=width,status=fit.status,shift_pm=fit.state[index("shift770")],
            pressure_hpa=fit.state[index("pressure770")],chi2=fit.chi2,
            measurement_chisq=sum(abs2,fit.residual[use]./vec(w.noise)[use]),pixels=count(use),dof=fit.dof,
            is_fire=scene.is_fire,sif_usable=sif_product.usable,sif_reason=sif_product.reason,
            additive_sif_mw_m2_sr_nm=sif_product.amplitude*factor,k_area_mw_m2_sr=area,k_area_sigma=sigma,
            k_snr=area/sigma,sif_k_correlation=corr,triggers=count(spike.triggered),
            protected_triggers=count(vec(spike.triggered) .& spike.protected),inflated=count(spike.inflated))
end

function study(scene_file,outdir;backend=CPU(),scan=false,fire_table=nothing)
    config = TOML.parsefile(joinpath(@__DIR__,"recipe.toml"))
    settings = TOML.parsefile(joinpath(@__DIR__,"potassium_fp4.toml"))["windows"]["w770"]
    nominal = settings["potassium"]["lorentz_hwhm_nm"]
    fire_ids = isnothing(fire_table) ? Int64[] : IMAPDOAS.fire_ids(TOML.parsefile(fire_table)["fire"])
    arms = [:heritage,:protected_no_line,:line,:protected]
    isnothing(fire_table) || push!(arms,:classified)
    mkpath(outdir)
    any(f->isfile(joinpath(outdir,f)),("fits.csv","spectra.h5")) && error("choose a fresh output directory")
    rows = NamedTuple[]
    h5open(joinpath(outdir,"spectra.h5"),"w") do h
        attributes(h)["spectral_radiance_units"] = "mW m-2 sr-1 nm-1"
        attributes(h)["backend"] = string(nameof(typeof(backend)))
        attributes(h)["potassium_config_toml"] = read(joinpath(@__DIR__,"potassium_fp4.toml"),String)
        attributes(h)["residual"] = "measured minus modeled"
        isempty(fire_ids) || (attributes(h)["fire_sounding_ids"] = sort!(collect(fire_ids)))
        for arm in arms
            widths = scan && arm in (:protected,:classified) ? [nominal/2,nominal,2nominal,3nominal] : [nominal]
            for width in widths, (scene,result) in run_arm(scene_file,config,settings,arm,width,backend,fire_ids)
                fit = only(only(result).fits)
                g = create_group(h,"$(scene.sounding_id)/$(arm)/$(width)")
                push!(rows,export_fit(g,scene,fit,arm,width))
                close(g)
            end
        end
    end
    open(joinpath(outdir,"fits.csv"),"w") do io
        println(io,join(keys(first(rows)),','))
        foreach(r->println(io,join(values(r),',')),rows)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    using IMAPDOAS, LinearAlgebra
    length(ARGS)>=2 || error("check_potassium.jl SCENE.h5 OUTPUT_DIR [--width-scan] [--cuda] [--fire-table RUN.toml]")
    BLAS.set_num_threads(1)
    if "--cuda" in ARGS
        import CUDA
        CUDA.functional(true) || error("CUDA unavailable")
        CUDA.allowscalar(false)
    end
    i = findfirst(==("--fire-table"),ARGS)
    table = isnothing(i) ? nothing : ARGS[i+1]
    OCOPotassium.study(ARGS[1],ARGS[2];fire_table=table,backend="--cuda" in ARGS ? NVIDIA() : CPU(),scan="--width-scan" in ARGS)
end
