#!/usr/bin/env julia
# Measured and injected SIF comparisons with the same OCO-2/3 wavelength definitions.
import AtmosphericAbsorption as AA
import IMAPDOAS as IMAP
import InstrumentOperator as IO
using LinearAlgebra, SHA, Statistics, TOML

const OCO = Base.get_extension(IMAP,:IMAPDOASInstrumentOperatorExt)
const WINDOWS = (
    (id="heritage", range=(769.55,770.38), reference=771.0),
    (id="red", range=(771.08,771.73), reference=771.405),
    (id="extended", range=(771.08,772.48), reference=771.405),
    (id="tail", range=(772.00,772.30), reference=772.15),
)
const ABSCO_COVERAGE = (12920.0,13050.0)
const GRID_STEP_NM = 0.000125
const SCENARIOS = (
    (name="zero", sif=0.0, oxygen=1.0, water=1.0),
    (name="positive", sif=0.005, oxygen=1.0, water=1.0),
    (name="negative", sif=-0.005, oxygen=1.0, water=1.0),
    (name="oxygen_plus10", sif=0.0, oxygen=1.10, water=1.0),
    (name="water_plus20", sif=0.0, oxygen=1.0, water=1.20),
    (name="both", sif=0.0, oxygen=1.10, water=1.20),
)

function recipe(window, solar, files, gases)
    state(gas) = Dict("kind"=>"scale","species"=>gas,"mean"=>1.0,"sigma"=>Inf,
                      "lower"=>0.0,"upper"=>5.0,"step"=>0.002)
    states = Dict("shift"=>Dict("kind"=>"shift","mean"=>0.0,"sigma"=>Inf,
                                "lower"=>-20.0,"upper"=>20.0,"step"=>0.05))
    for gas in gases
        states[gas] = state(gas)
    end
    settings = Dict("range_nm"=>collect(window.range),"reference_nm"=>window.reference,
                    "continuum"=>"pre_ils","continuum_degree"=>2,"instrument"=>"measured",
                    "emission"=>"apparent","states"=>vcat(gases,"shift"),
                    "fixed_gases"=>setdiff(["O2","H2O"],gases))
    return IMAP.Recipe(Dict("recipe_version"=>1,"windows"=>Dict(window.id=>settings),"states"=>states,
                            "solar"=>Dict("source"=>"toon","file"=>solar),
                            "spectroscopy"=>Dict(gas=>Dict("source"=>"absco","file"=>path) for (gas,path) in pairs(files)),
                            "solver"=>Dict("max_iter"=>25,"tolerance"=>1e-5)))
end

function oco_input(l1b,met,maps=Dict{String,Dict{Int,UnitRange{Int}}}())
    IMAP.OCOInput(l1b,met,nothing,nothing,GRID_STEP_NM,Dict{String,UnitRange{Int}}(),Dict{String,Float64}(),
                  maps,nothing,nothing,IMAP.StrictDetectorQuality(),IMAP.ArchivedOCOAirMass(),IMAP.HydrostaticOCOAtmosphere())
end

function fixed_maps(orbit)
    Dict(window.id=>Dict(fp=>begin
        detector = OCO.native_calibration(orbit,1,fp)
        selected = findall(x -> first(window.range)<=x<=last(window.range),detector.wave_nm)
        !isempty(selected) && selected==first(selected):last(selected) || throw(ArgumentError("noncontiguous detector interval"))
        first(selected):last(selected)
    end for fp in axes(orbit.ids,1)) for window in WINDOWS)
end

function sample_scenes(orbit,l1b,input,stride)
    # Within each observed surface and footprint, alternate dry/wet quartiles.
    # This deterministic selection retains real scenes across the moisture range.
    surfaces = IO.NCDataset(l1b,"r") do file
        file.group["SoundingGeometry"]["sounding_land_water_indicator"][:,:]
    end
    candidates = Dict{Tuple{Int,Int},Vector{NamedTuple}}()
    for frame in first(axes(orbit.ids,2)):stride:last(axes(orbit.ids,2)), fp in axes(orbit.ids,1)
        surface = Int(coalesce(surfaces[fp,frame],-127))
        id = orbit.ids[fp,frame]
        surface in (0,1,3) && id>0 && iszero(orbit.quality[fp,frame]) &&
            first(Tuple(orbit.met_location[fp,frame]))>0 || continue
        coordinates = OCO.native_coordinates(orbit,fp,frame)
        0<=coordinates.solar_zenith<=70 && 0<=coordinates.viewing_zenith<85 || continue
        try
            profile = OCO.native_profile(orbit,fp,frame;atmosphere=input.atmosphere)
            atmosphere = OCO.native_atmosphere(input.atmosphere,profile,coordinates)
            geometry = OCO.native_geometry(coordinates,input.geometry)
            push!(get!(Vector{NamedTuple},candidates,(fp,surface)),(;id,frame,fp,surface,atmosphere,geometry))
        catch err
            err isa IMAP.InvalidSounding || rethrow()
        end
    end
    selected = map(sort!(collect(keys(candidates)))) do key
        items = sort!(candidates[key];by=x -> (x.atmosphere.water_kg_m2,x.id))
        fraction = isodd(first(key)) ? 0.25 : 0.75
        index = round(Int,1+fraction*(length(items)-1))
        items[index]
    end
    return sort!(selected;by=x -> (x.frame,x.fp))
end

function prepared(model,optics,scene,source)
    IMAP.read_sounding(Dict("windows/$(only(model.windows).id)"=>optics),model,Float64,
                       scene.frame,scene.fp,source;sounding_id=scene.id)
end

function with_radiance(scene,y)
    window = only(only(scene.groups))
    data = merge(window,(y=reshape(y,:,1),))
    return IMAP.SpectralScene(((data,),),scene.frame,scene.footprint,scene.sounding_id,scene.quality_flag,scene.status,scene.is_fire)
end

function fit_response(model,data,y=nothing;reference_continuum=nothing)
    fitted_data = isnothing(y) ? data : with_radiance(data,y)
    fit = only(only(IMAP.retrieve(model,fitted_data)).fits)
    w = only(only(data.groups))
    name = w.window.id
    sif_index = only(findall(==("$name.sif"),fit.names))
    amp = fit.state[sif_index]
    midpoint = sum(w.window.range_nm)/2
    offset = (w.window.reference_nm-midpoint)/((last(w.window.range_nm)-first(w.window.range_nm))/2)
    reflected = sum(IMAP.basis_value(w.window.polynomial.basis,k,offset)*fit.state[k+1] for k in 0:w.window.degree)
    continuum = isnothing(reference_continuum) ? reflected+amp : reference_continuum
    precision = continuum > 0 ? 100*sqrt(max(0,fit.covariance[sif_index,sif_index]))/continuum : NaN
    apparent = continuum > 0 ? 100*amp/continuum : NaN
    absorption = findfirst(==("O2"),fit.names)
    oxygen = isnothing(absorption) ? 1.0 : fit.state[absorption]
    sif_dofs = fit.averaging_kernel[sif_index,sif_index]
    rms = sqrt(mean(abs2,fit.residual[fit.mask]./w.noise[fit.mask,1]))
    return (;status=fit.status,sif_pp=apparent,sigma_pp=precision,sif_dofs,oxygen,rms)
end

function include_spatial_flags!(optics, band, detector)
    for (i,pixel) in pairs(detector.pixels)
        radiance, noise = band.radiance[pixel], band.noise[pixel]
        band.flags[pixel]==2 && isfinite(radiance) && radiance>0 && isfinite(noise) && noise>0 || continue
        optics["noise_sigma"][i] = noise/band.radiance_scale
        optics["noise_sigma_nominal"][i] = optics["noise_sigma"][i]
        optics["detector_usable"][i] = true
    end
    return optics
end

function write_fit(io,label,scene,name,policy,experiment,injected,n,total,fit)
    status,sif,sigma,dofs,oxygen,rms = isnothing(fit) ? (:insufficient_detector_support,NaN,NaN,NaN,NaN,NaN) :
        (fit.status,fit.sif_pp,fit.sigma_pp,fit.sif_dofs,fit.oxygen,fit.rms)
    println(io,join((label,scene.id,scene.frame,scene.fp,scene.surface,scene.atmosphere.water_kg_m2,
                     scene.geometry.incident+scene.geometry.viewing,name,policy,experiment,injected,n,total,status,
                     sif,sigma,dofs,oxygen,rms),','))
end

function score_window(io,label,scene,input,band,detector,model,truth,fixed,source,absorption)
    name = only(truth.windows).id
    optics = OCO.native_window(truth,input,only(truth.windows),detector,band,scene.atmosphere,scene.geometry)
    for policy in ("strict","flag2_experiment")
        if policy=="flag2_experiment"
            startswith(label,"oco2") && name in ("extended","tail") || continue
            include_spatial_flags!(optics,band,detector)
        end
        n,total = count(optics["detector_usable"]),length(detector.pixels)
        if n<12
            write_fit(io,label,scene,name,policy,"measured",NaN,n,total,nothing)
            continue
        end
        for (gas,lut) in pairs(absorption)
            key = "optical_depth/$gas"
            get!(optics,key) do
                IMAP.depth_from(lut,optics,gas,optics["absorption_wavelength_nm"],optics["pressure_hpa"];
                                model.absco_interpolation)
            end
        end
        data = prepared(model,optics,scene,source)
        real = fit_response(model,data)
        write_fit(io,label,scene,name,policy,"measured",NaN,n,total,real)
        truth_data = prepared(truth,optics,scene,source)
        fixed_data = prepared(fixed,optics,scene,source)
        window = only(only(truth_data.groups))
        continuum = median(window.y[isfinite.(window.noise)])
        isfinite(continuum) && continuum>0 || throw(ArgumentError("invalid native continuum in controlled simulation"))
        for spec in SCENARIOS
            # Nonlinear coordinates follow the explicitly listed window states.
            simulated = IMAP.simulate(truth_data,[continuum,0.0,0.0,spec.sif*continuum],[spec.oxygen,spec.water,0.0])
            fit = fit_response(model,data,simulated;reference_continuum=continuum)
            write_fit(io,label,scene,name,policy,spec.name,100*spec.sif,n,total,fit)
            if spec.name in ("oxygen_plus10","both")
                frozen = fit_response(fixed,fixed_data,simulated;reference_continuum=continuum)
                write_fit(io,label,scene,name,policy,spec.name*"_fixed_o2",100*spec.sif,n,total,frozen)
            end
        end
    end
    flush(io)
end

file_digest(path) = bytes2hex(open(sha256,path))

function run_study(args)
    length(args)>=7 && (length(args)-3)%4==0 ||
        throw(ArgumentError("usage: study_red_layers.jl WORK ABSCO_DIR TOON.gz LABEL L1B MET STRIDE [LABEL L1B MET STRIDE ...]"))
    work,absco,solar = abspath.(args[1:3])
    mkpath(work)
    output = joinpath(work,"red_layers.csv")
    ispath(output) && throw(ArgumentError("use a fresh red study output directory"))
    pairs_input = [Tuple(args[i:i+3]) for i in 4:4:length(args)]
    allunique(first,pairs_input) || throw(ArgumentError("repeat labels are ambiguous"))
    files = Dict(gas=>joinpath(absco,lowercase(gas)*"_v52.hdf") for gas in ("O2","H2O"))
    absorption = Dict(gas=>AA.read_absco(path;wavenumber_range=ABSCO_COVERAGE,architecture=AA.CPU(),broadener_vmr=:all,
                                         exact_wavenumbers=true)
                      for (gas,path) in pairs(files))
    provenance = Dict{String,Any}(name=>Dict("path"=>path,"sha256"=>file_digest(path))
                                for (name,path) in pairs(merge(files,Dict("solar"=>solar))))
    definitions = Dict(window.id=>(recipe(window,solar,files,["O2"]),recipe(window,solar,files,["O2","H2O"]),
                                    recipe(window,solar,files,String[]))
                       for window in WINDOWS)
    source = IMAP.prepare_sources(first(first(values(definitions))),Dict(),IMAP.CPU())
    open(output,"w") do io
        println(io,"instrument,sounding_id,subset_frame,footprint,surface,water_kg_m2,airmass,window,mask,experiment,injected_pp,good_pixels,native_pixels,status,sif_pp,sigma_pp,sif_dofs,o2_scale,rms_sigma")
        for (label,l1b,met,step) in pairs_input
            stride = parse(Int,step)
            stride>0 || throw(ArgumentError("frame stride must be positive"))
            l1b,met = abspath(l1b),abspath(met)
            provenance[label] = Dict("l1b"=>l1b,"l1b_sha256"=>file_digest(l1b),"met"=>met,"met_sha256"=>file_digest(met),"stride"=>stride)
            OCO.with_oco(oco_input(l1b,met)) do orbit
                maps = fixed_maps(orbit)
                input = oco_input(l1b,met,maps)
                detectors = Dict((id,fp)=>OCO.native_detector(only(definitions[id][1].windows),input,
                    k-> OCO.native_calibration(orbit,k,fp),(1,),fp,Float64) for (id,by_fp) in maps for fp in keys(by_fp))
                map_table = Dict(id=>Dict(string(fp)=>[first(p),last(p)] for (fp,p) in by_fp) for (id,by_fp) in maps)
                open(file->TOML.print(file,map_table;sorted=true),joinpath(work,"$label-pixels.toml"),"w")
                scenes = sample_scenes(orbit,l1b,input,stride)
                println("$label matched and selected $(length(scenes)) surface-by-footprint scenes")
                for scene in scenes
                    band = try
                        OCO.native_band(orbit,1,scene.fp,scene.frame)
                    catch err
                        err isa IMAP.InvalidSounding || rethrow()
                        println("$label sounding $(scene.id) skipped: $(err.reason)")
                        continue
                    end
                    for window in WINDOWS
                        model,truth,fixed = definitions[window.id]
                        score_window(io,label,scene,input,band,detectors[(window.id,scene.fp)],model,truth,fixed,source,absorption)
                    end
                end
            end
        end
    end
    open(io->TOML.print(io,provenance;sorted=true),joinpath(work,"red_layers_inputs.toml"),"w")
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && run_study(ARGS)
