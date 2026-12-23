import AtmosphericAbsorption as AA
import InstrumentOperator  # Activates the NetCDF reader for the ABSCO HDF file.
using TOML

"""Stage a native historical 771 nm run using local, already available inputs."""
function stage_771(l1b, met, absco, solar, destination; tabulated=false)
    all(isfile,(l1b,met,absco,solar)) || throw(ArgumentError("supply existing L1B, L2Met, ABSCO and solar files"))
    target = abspath(destination)
    ispath(target) && throw(ArgumentError("choose a new staging directory"))
    manifest = TOML.parsefile(joinpath(@__DIR__,"oco_v42_4.toml"))
    id = "fluorescence_771nm"
    archive = manifest["windows"][id]
    recipe = TOML.parsefile(joinpath(@__DIR__,"recipe_771.toml"))
    run = TOML.parsefile(joinpath(@__DIR__,"run_771.toml"))
    window, stretch = recipe["windows"][id], recipe["states"]["solar_stretch"]
    run["oco"]["detector_pixel_map"]["windows"][id]["pixels"] == archive["fit_pixels_one_based"] &&
        window["fit_space"] == archive["fit_domain"] &&
        window["continuum_degree"] == archive["continuum_degree"] &&
        stretch["mean"] == manifest["sif"]["solar_shift_prior_mean"] &&
        stretch["sigma"] == manifest["sif"]["solar_shift_prior_sigma"] ||
        error("771 nm detector or fit settings drifted from the archived configuration")
    run["oco"]["l1b"], run["oco"]["met"] = abspath(l1b), abspath(met)
    recipe["solar"] = Dict("source"=>(tabulated ? "tabulated" : "toon"), "file"=>abspath(solar))
    mkpath(dirname(target))
    mktempdir(dirname(target)) do staging
        # Include both the archived spectroscopy interval and the native ILS wings.
        lut = AA.read_absco(absco;wavenumber_range=(12885,13050),architecture=AA.CPU(),broadener_vmr=:all,
                            exact_wavenumbers=true)
        lut.mol == AA.resolve_molecule(:O2) || throw(ArgumentError("the 771 nm recipe requires an O₂ ABSCO file"))
        AA.save_absco_lut(joinpath(staging,"O2_771.jls"),lut)
        open(io -> TOML.print(io,recipe;sorted=true),joinpath(staging,"recipe_771.toml"),"w")
        open(io -> TOML.print(io,run;sorted=true),joinpath(staging,"run_771.toml"),"w")
        mv(staging,target)
    end
    return joinpath(target,"run_771.toml")
end

if abspath(PROGRAM_FILE) == @__FILE__
    tabulated = !isempty(ARGS) && first(ARGS) == "--tabulated"
    arguments = tabulated ? ARGS[2:end] : ARGS
    length(arguments) == 5 ||
        error("usage: stage_771.jl [--tabulated] L1B.h5 L2Met.nc4 o2_v52.hdf SOLAR_FILE NEW_DIRECTORY")
    println(stage_771(arguments...;tabulated))
end
