#!/usr/bin/env julia
# Stage the supported native 758/770 nm radiance recipe from local inputs.
using HDF5
using SHA
using TOML

const MISSION_POTASSIUM_POLICY = joinpath(@__DIR__,"..","potassium_detection.toml")
const OCO2_L1B_SCIENCE_11R_DOI = "10.5067/H93644NLXWX9"

function stage_mission_l2h(args)
    length(args)>=6 || throw(ArgumentError(
        "usage: stage_mission_l2h.jl WORK L1B MET TOON_TABULATION_H5 GGG2020_ATM161 O2_ABSCO_JLS [--frames=1,2] [--footprints=4] [--fire-sounding-ids=...] [--effective-oxygen-path] [--potassium]"))
    work,l1b,met,solar,water,oxygen = abspath.(args[1:6])
    all(isfile,(l1b,met,solar,water,oxygen)) || throw(ArgumentError("the input files must exist locally"))
    options = Dict{String,Vector{Int}}()
    effective_oxygen_path = false
    potassium = false
    for argument in args[7:end]
        if argument == "--effective-oxygen-path"
            effective_oxygen_path && throw(ArgumentError("duplicate staging option $argument"))
            effective_oxygen_path = true
            continue
        end
        if argument == "--potassium"
            potassium && throw(ArgumentError("duplicate staging option $argument"))
            potassium = true
            continue
        end
        m = match(r"^--(frames|footprints|fire-sounding-ids)=([0-9]+(?:,[0-9]+)*)$",argument)
        isnothing(m) && throw(ArgumentError("invalid staging option $argument"))
        key,value = m.captures
        haskey(options,key) && throw(ArgumentError("duplicate staging option $key"))
        indices = parse.(Int,split(value,','))
        all(>(0),indices) && allunique(indices) || throw(ArgumentError("$key must contain positive distinct values"))
        options[key] = indices
    end
    mkpath(work)
    mktempdir(work) do staging
        write_mission_stage(staging,l1b,met,solar,water,oxygen,options;effective_oxygen_path,potassium)
        outputs = readdir(staging)
        inputs = (l1b,met,solar,water,oxygen,joinpath(@__DIR__,"mission_detector.toml"))
        potassium && (inputs = (inputs...,MISSION_POTASSIUM_POLICY))
        for file in outputs
            target = joinpath(work,file)
            isdir(target) && throw(ArgumentError("stage output is a directory: $target"))
            isfile(target) && any(source -> samefile(source,target),inputs) &&
                throw(ArgumentError("stage output overlaps an input: $target"))
        end
        # Replace files only after every input was read and the new stage was built.
        for file in outputs
            Base.rename(joinpath(staging,file),joinpath(work,file))
        end
    end
    println(joinpath(work,"run.toml"))
end

function mission_potassium_policy(l1b, options)
    get(options,"footprints",nothing) == [4] || throw(ArgumentError("--potassium requires --footprints=4"))
    h5open(l1b,"r") do h
        a = attributes(h)
        raw = haskey(a,"identifier_product_doi") ? read(a["identifier_product_doi"]) : ""
        doi = raw isa AbstractVector && length(raw)==1 ? only(raw) : raw
        doi == OCO2_L1B_SCIENCE_11R_DOI ||
            throw(ArgumentError("--potassium requires the OCO-2 L1B Science 11r product"))
        haskey(h,"SpikeEOF/spike_eof_weighted_residual_o2") ||
            throw(ArgumentError("--potassium needs the OCO-2 O₂-band SpikeEOF data"))
    end
    text = read(MISSION_POTASSIUM_POLICY,String)
    return TOML.parse(text), bytes2hex(sha256(text))
end

function write_mission_stage(work,l1b,met,solar,water,oxygen,options;effective_oxygen_path=false,potassium=false)
    potassium_policy, potassium_sha256 = potassium ? mission_potassium_policy(l1b,options) : (nothing,nothing)
    h5open(solar,"r") do h
        wavelength = read(h["wavelength_nm"])
        transmission = read(h["transmission"])
        length(wavelength)==length(transmission) || throw(DimensionMismatch("Toon wavelengths and transmission"))
        order = sortperm(wavelength)
        ordered_wavelength = wavelength[order]
        lo,hi = searchsortedfirst(ordered_wavelength,757.8), searchsortedlast(ordered_wavelength,770.8)
        λ = ordered_wavelength[lo:hi]
        length(λ)>1 && first(λ)<758.0 && last(λ)>770.6 || throw(ArgumentError("Toon table does not span both windows"))
        open(joinpath(work,"solar.tsv"),"w") do io
            for i in order[lo:hi]
                println(io,Float64(wavelength[i]),'\t',Float64(transmission[i]))
            end
        end
    end
    open(joinpath(work,"water.par"),"w") do dst
        columns = 0
        for line in eachline(water;keep=true)
            ncodeunits(line)>=15 && codeunit(line,1)==0x20 && codeunit(line,2)==0x31 || continue
            ν = tryparse(Float64,strip(SubString(line,4,15)))
            !isnothing(ν) && 13_100<=ν<=13_240 || continue
            write(dst,line)
            columns += 1
        end
        columns>0 || throw(ArgumentError("GGG2020 file has no H₂O lines in the staged O₂ A-band interval"))
    end
    science = TOML.parsefile(joinpath(@__DIR__,"..","recipe.toml"))
    if effective_oxygen_path
        pressure = science["states"]["pressure770"]
        pressure["kind"] = "effective_oxygen_path_pressure"
        pressure["maximum_pressure_factor"] = 1.3
        delete!(pressure,"upper")
    end
    science["solar"] = Dict("source"=>"tabulated","file"=>"solar.tsv")
    science["spectroscopy"] = Dict(
        "H2O"=>Dict("source"=>"hitran","file"=>"water.par","edition"=>"GGG2020"),
        "O2"=>Dict("source"=>"absco","file"=>oxygen))
    for window in values(science["windows"])
        window["instrument"] = "measured"
    end
    if potassium
        red = science["windows"]["w770"]
        calibrated = potassium_policy["windows"]["w770"]
        for key in ("potassium","spike_eof")
            red[key] = calibrated[key]
        end
        science["states"]["width770"] = potassium_policy["states"]["width770"]
        push!(red["states"],"width770")
    end
    detector_map = "mission_detector.toml"
    cp(joinpath(@__DIR__,detector_map),joinpath(work,detector_map))
    oco = Dict{String,Any}("l1b"=>l1b,"met"=>met,"grid_step_nm"=>0.001,
        "geometry"=>"oco_v42_4","atmosphere"=>"hydrostatic","detector_quality"=>"early_o2_spatial",
        "detector_pixel_map"=>detector_map,
        # O₂ band, footprint 1: the signal of pixel 46 depends on the brightness of footprint 2 (see modern_sif_run.toml).
        "excluded_detector_pixels"=>Dict("o2"=>Dict("1"=>[46])))
    haskey(options,"frames") && (oco["frames"] = options["frames"])
    haskey(options,"footprints") && (oco["footprints"] = options["footprints"])
    # Keep spectra and the prior trace for the grid-pair scorers and the L2H bridge.
    run = Dict{String,Any}("run_version"=>1,"recipe"=>"recipe.toml","output"=>"native.nc","oco"=>oco,
                           "product"=>Dict("spectra"=>"all","omit"=>String[]))
    haskey(options,"fire-sounding-ids") && (run["fire"] = Dict("sounding_ids"=>options["fire-sounding-ids"]))
    provenance = Dict(name=>Dict("path"=>path,"sha256"=>bytes2hex(open(sha256,path)))
        for (name,path) in (("toon_tabulation",solar),("ggg2020",water),("o2_absco",oxygen)))
    potassium && (provenance["potassium_policy"] = Dict("path"=>abspath(MISSION_POTASSIUM_POLICY),"sha256"=>potassium_sha256))
    for (name,data) in (("recipe.toml",science),("run.toml",run),("stage_inputs.toml",provenance))
        open(io -> TOML.print(io,data;sorted=true),joinpath(work,name),"w")
    end
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && stage_mission_l2h(ARGS)
