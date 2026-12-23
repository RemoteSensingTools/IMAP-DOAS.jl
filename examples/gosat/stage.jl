#!/usr/bin/env julia
import AtmosphericAbsorption as AA
import IMAPDOAS as IMAP
import InstrumentOperator as IO
using Dates, HDF5, SHA, SparseArrays, TOML

const PINS = (
    l1b="1345f663e665689d2d7790a5734d8b4c3407a792e83dda84103e86223d6f4793",
    met="294fc73f0d37cf02a974575f89df168b54b010bd6a1b712d0729e662de543335",
    static="25d9d68c51201aab2c3f392d5e4aba5f9c58444cedf137efc6381278425d6aa8",
)
const SOUNDING_IDS = [20100223034944, 20100411193547, 20100417193547, 20100831023103, 20100914193918]
const PIXELS = 557:627                         # ACOS one-based, increasing wavenumber
const WN_INTERVAL = (12981.0, 12995.0)
const ILS_HALF_WIDTH = 20.0                     # standard ACOS A-band config, cm⁻¹
const WN_STEP = 0.005                           # quadrature in cm⁻¹
const ABSCO_INTERVAL = (12955.0, 13025.0)
const TO_NM = 1e7
const SOLAR_DISTANCE = (0.98334, -1.82823e-5, 2.30179e-6, 6.62402e-9,
                        -1.33287e-10, 3.98445e-13, -3.54239e-16)
const RAD_UNIT = "W cm^{-2} sr^{-1} (cm^{-1})^{-1}"

file_hash(path) = bytes2hex(open(sha256,path))

function checked_data(input, name, units)
    dataset = input[name]
    only(read_attribute(dataset,"Units")) == units || throw(ArgumentError("unexpected units in $name"))
    return read(dataset)
end

# ACOS SolarDopplerShiftPolynomial, using the UTC instant in the sounding ID.
function solar_velocity(sounding_id, latitude, altitude, solar_zenith, solar_azimuth)
    time = DateTime(string(sounding_id),dateformat"yyyymmddHHMMSS")
    day = dayofyear(time) + (hour(time)*3600 + minute(time)*60 + second(time))/86400 + 0.5
    derivative = ntuple(i -> i*SOLAR_DISTANCE[i+1],length(SOLAR_DISTANCE)-1)
    orbital = evalpoly(day,derivative)*1.49597870691e11/86400
    earth_a, earth_b = 6378137.0, 6356752.314245
    flattening = (earth_a-earth_b)/earth_a
    equatorial_radius = earth_a/sqrt(1-(2flattening-flattening^2)*sind(latitude)^2)
    rotation = -(2π/86164.09054)*(equatorial_radius+altitude)*cosd(latitude)*sind(solar_zenith)*sind(solar_azimuth)
    return orbital + rotation
end

function atmospheric_layers(pressure_pa, temperature, specific_humidity, surface_pa, latitude, altitude)
    pressure = Float64.(pressure_pa)./100
    temperature = Float64.(temperature)
    humidity = Float64.(specific_humidity)
    all(>(0),diff(pressure)) && 0 < first(pressure) < last(pressure) < surface_pa/100 ||
        throw(ArgumentError("ECMWF full-level pressures lie outside the atmosphere"))
    all(x -> 100 < x < 400,temperature) && all(x -> 0 <= x < 1,humidity) ||
        throw(ArgumentError("invalid ECMWF temperature or specific humidity"))
    edges = vcat(0.0,(pressure[1:end-1] .+ pressure[2:end])./2,surface_pa/100)
    dry = IMAP.dry_molecular_column.(IMAP.hydrostatic_moist_masses(edges,temperature,humidity,latitude,altitude),humidity)
    water_dry = (0.0289647/0.01801528).*humidity./(1 .- humidity)
    return (;pressure,temperature,edges,dry,water_wet=water_dry./(1 .+ water_dry))
end

function calibrated_ils(static, centers)
    group = static["Instrument/ILS/ILS_1"]
    strip(only(read(group["function_type"]))) == "interpol" || throw(ArgumentError("expected interpolated A-band ILS"))
    nodes = read(group["wavenumber"])
    profiles = read(group["response"])
    deltas = read(group["delta_lambda"])
    all(isapprox.(deltas,deltas[:,1];atol=2e-12,rtol=0)) ||
        throw(ArgumentError("inconsistent ACOS ILS offset grids"))
    responses = map(centers) do center
        i = searchsortedlast(nodes,center)
        1 <= i < length(nodes) || throw(ArgumentError("no ILS calibration brackets for $center cm⁻¹"))
        fraction = (center-nodes[i])/(nodes[i+1]-nodes[i])
        return (1-fraction).*profiles[:,i] .+ fraction.*profiles[:,i+1]
    end
    fine = collect((floor(Int,(first(centers)-ILS_HALF_WIDTH)/WN_STEP)-1):
                   (ceil(Int,(last(centers)+ILS_HALF_WIDTH)/WN_STEP)+1)).*WN_STEP
    operator = IO.prepare_compact_ils(fine,centers,hcat(responses...),
        repeat(deltas[:,1];outer=(1,length(centers)));half_width=ILS_HALF_WIDTH)
    weights = IMAP.response_matrix(operator)[end:-1:1,end:-1:1]
    minimum(nonzeros(weights)) < 0 && maximum(abs.(vec(sum(weights;dims=2)) .- 1)) < 2e-13 ||
        throw(ArgumentError("signed ACOS ILS does not integrate a constant to one"))
    return (;fine,weights)
end

function paired_recipe(solar_path)
    recipe = TOML.parsefile(joinpath(@__DIR__,"recipe.toml"))
    window = only(values(recipe["windows"]))
    states = recipe["states"]
    recipe["windows"] = Dict("a_band_$p"=>merge(window, Dict("states"=>["oxygen_$p", "shift_$p"])) for p in ("p","s"))
    recipe["states"] = Dict("$(name)_$p"=>value for (name,value) in states for p in ("p","s"))
    recipe["solar"]["file"] = solar_path
    return recipe
end

function add_doppler!(window, spacecraft_velocity, solar_velocity, test_wavenumber)
    light_speed = 299792458.0
    window["telluric_doppler_factor"] = inv(1.0+spacecraft_velocity/light_speed)
    window["solar_doppler_factor"] = 1.0+solar_velocity/light_speed
    earth,observer_solar = IMAP.prepared_doppler_factors(window,1)
    # InstrumentDoppler first inverts the spacecraft-frame stretch. The
    # ACOS solar polynomial then maps the Earth coordinate into the Sun frame.
    expected_earth = test_wavenumber/(1.0+spacecraft_velocity/light_speed)
    expected_solar = expected_earth*(1.0+solar_velocity/light_speed)
    isapprox(test_wavenumber*only(earth),expected_earth;atol=4e-12,rtol=0) &&
        isapprox(test_wavenumber*only(observer_solar),expected_solar;atol=4e-12,rtol=0) ||
        throw(ArgumentError("IMAP and ACOS Doppler wavenumbers disagree"))
    attributes(window)["acos_spacecraft_relative_velocity_m_s"] = spacecraft_velocity
    attributes(window)["acos_solar_relative_velocity_m_s"] = solar_velocity
    return nothing
end

function stage_gosat(args)
    length(args) == 6 || throw(ArgumentError("usage: stage.jl WORK L1B.h5 ECM.h5 ACOS_STATIC.h5 O2_ABSCO.hdf TOON.gz"))
    work,l1_path,met_path,static_path,oxygen_path,solar_path = abspath.(args)
    paths = (;l1b=l1_path,met=met_path,static=static_path,oxygen=oxygen_path,solar=solar_path)
    for (name,pin) in pairs(PINS)
        file_hash(paths[name]) == pin || throw(ArgumentError("$name does not match the pinned ACOS five-sounding fixture"))
    end
    mkpath(work)
    any(file -> ispath(joinpath(work,file)), ("scene.h5","recipe.toml","run.toml","oxygen.jls","inputs.toml")) &&
        throw(ArgumentError("use a fresh GOSAT working directory"))
    AA.ToonLineList(solar_path)  # Validate that the source is a line list before staging.
    table = AA.read_absco(oxygen_path;wavenumber_range=ABSCO_INTERVAL,architecture=AA.CPU(),broadener_vmr=:all,
                          exact_wavenumbers=true)
    table.mol == AA.resolve_molecule(:O2) || throw(ArgumentError("expected O₂ ABSCO"))
    AA.save_absco_lut(joinpath(work,"oxygen.jls"),table)
    h5open(l1_path) do l1
        h5open(met_path) do met
            h5open(static_path) do static
                h5open(joinpath(work,"scene.h5"),"w") do scene
                    write_scenes(scene,l1,met,static)
                end
            end
        end
    end
    recipe = paired_recipe(solar_path)
    # compare.py checks the stored spectra.
    run = Dict("run_version"=>1,"recipe"=>"recipe.toml","scene"=>"scene.h5","output"=>"fit.nc",
               "product"=>Dict("spectra"=>"all"))
    provenance = Dict(String(name)=>Dict("path"=>path,"sha256"=>file_hash(path)) for (name,path) in pairs(paths))
    for (name,data) in (("recipe.toml",recipe),("run.toml",run),("inputs.toml",provenance))
        open(io -> TOML.print(io,data;sorted=true),joinpath(work,name),"w")
    end
    println(joinpath(work,"run.toml"))
end

function write_scenes(scene,l1,met,static)
    ids = read(l1["SoundingHeader/sounding_id"])
    ids == SOUNDING_IDS || throw(ArgumentError("ACOS L1B order disagrees with the fixture's upstream configuration"))
    attributes(scene)["l1b_build_id"] = only(read(l1["Metadata/BuildId"]))
    r = checked_data(l1,"SoundingSpectra/radiance_o2",RAD_UNIT)
    n = checked_data(l1,"SoundingSpectra/noise_o2_l1b","V (cm^{-1})^{-1}")
    coefficients = checked_data(l1,"SoundingHeader/wavenumber_coefficients","Wavenumbers")
    gain = read(l1["SoundingHeader/gain_swir"])
    coefficient_units = "W cm^{-2} sr^{-1} (cm^{-1})^{-1} cm^{-1} V^{-1}"
    high = checked_data(l1,"InstrumentHeader/cnv_coef_highgain_o2",coefficient_units)
    medium = checked_data(l1,"InstrumentHeader/cnv_coef_medgain_o2",coefficient_units)
    pressure = read(met["ecmwf/temperature_pressures"])
    read(met["ecmwf/specific_humidity_pressures"]) == pressure || throw(ArgumentError("ACOS Met grids differ"))
    temp = read(met["ecmwf/temperature"])
    humidity = read(met["ecmwf/specific_humidity"])
    surface = read(met["ecmwf/surface_pressure"])
    geometry = l1["FootprintGeometry"]
    zenith, sun_zenith, sun_azimuth, latitude = map(("footprint_zenith","footprint_solar_zenith",
                                                   "footprint_solar_azimuth","footprint_latitude")) do key
        checked_data(geometry,key,"Degrees")
    end
    altitude = checked_data(geometry,"footprint_altitude","Meters")
    velocity = checked_data(l1,"SpacecraftGeometry/relative_velocity","Meters Second^{-1}")
    vmr_o2 = Float64(only(read(static["Gas/O2/average_mole_fraction"])))
    centers = evalpoly.(PIXELS,Ref(coefficients[:,1,1,1]))
    ils = calibrated_ils(static,centers)
    wavelength = TO_NM./reverse(ils.fine)
    # Pad the rest-frame table for the bounded detector shift and L1B Doppler.
    absorption_wavelength = TO_NM./reverse(collect(range(first(ils.fine)-3,last(ils.fine)+3;step=WN_STEP)))
    for (i,id) in enumerate(ids)
        sounding = create_group(scene,"soundings/$id")
        attributes(sounding)["sounding_id"] = id
        attributes(sounding)["frame"] = i
        attributes(sounding)["footprint"] = 1
        for (p,polarization) in enumerate(("P","S"))
            number_detector = size(r,1)
            all_centers = evalpoly.(1:number_detector,Ref(coefficients[:,p,1,i]))
            findall(v -> WN_INTERVAL[1] <= v <= WN_INTERVAL[2],all_centers) == collect(PIXELS) &&
                all_centers[PIXELS] == centers || throw(ArgumentError("fixture's A-band channels changed for $id/$polarization"))
            source_pixels = collect(reverse(PIXELS))
            cnv = get(Dict("H"=>high,"M"=>medium),strip(gain[p,i]),nothing)
            isnothing(cnv) && throw(ArgumentError("unsupported ACOS gain for $id/$polarization"))
            radiance = Float64.(r[source_pixels,p,i])
            noise = Float64.(cnv[source_pixels,p,i]).*Float64(n[p,i])
            all(isfinite,radiance) && all(x -> isfinite(x) && x > 0,noise) ||
                throw(ArgumentError("invalid ACOS radiance or noise for $id/$polarization"))
            layers = atmospheric_layers(pressure[:,p,1,i],temp[:,p,1,i],humidity[:,p,1,i],surface[p,1,i],
                                        Float64(latitude[p,1,i]),Float64(altitude[p,1,i]))
            sol_zen, view_zen = Float64(sun_zenith[p,1,i]),Float64(zenith[p,1,i])
            solar_m_s = solar_velocity(id,Float64(latitude[p,1,i]),Float64(altitude[p,1,i]),
                                      sol_zen,Float64(sun_azimuth[p,1,i]))
            window = create_group(sounding,"windows/a_band_$(lowercase(polarization))")
            attributes(window)["polarization"] = polarization
            window["fixed_detector_pixels"] = 1
            window["detector_pixel"] = number_detector+1 .- source_pixels
            window["acos_detector_pixel"] = collect(source_pixels)
            window["detector_nm"] = TO_NM./reverse(centers)
            window["wavelength_nm"] = wavelength
            window["absorption_wavelength_nm"] = absorption_wavelength
            response = create_group(window,"response")
            response["colptr"] = ils.weights.colptr
            response["rowval"] = rowvals(ils.weights)
            response["nzval"] = nonzeros(ils.weights)
            window["radiance"] = radiance
            window["noise_sigma"] = noise
            attributes(window)["radiance_units"] = RAD_UNIT
            window["pressure_hpa"] = layers.pressure
            window["temperature_k"] = layers.temperature
            window["pressure_edges_hpa"] = layers.edges
            window["surface_pressure_hpa"] = last(layers.edges)
            window["dry_air_column"] = layers.dry
            create_group(window,"prior_vmr")["O2"] = fill(vmr_o2,length(layers.pressure))
            create_group(window,"broadener_vmr")["O2"] = layers.water_wet
            window["incident_airmass"] = IMAP.slant_air_mass(IMAP.ArchivedOCOAirMass(),sol_zen)
            window["viewing_airmass"] = IMAP.slant_air_mass(IMAP.ArchivedOCOAirMass(),view_zen)
            add_doppler!(window,velocity[i],solar_m_s,centers[div(length(centers),2)+1])
        end
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && stage_gosat(ARGS)
