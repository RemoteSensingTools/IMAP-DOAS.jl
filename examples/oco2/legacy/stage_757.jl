import AtmosphericAbsorption as AA
import InstrumentOperator  # Loads the NCDatasets reader used by read_absco.
using TOML

# The interval includes the Voigt wings, ILS support and allowed wavelength shifts.
const OXYGEN_757_CM1 = (13100, 13265)

function stage_oxygen_757(directory, absco_path)
    if !isnothing(absco_path)
        filename = "O2_757.jls"
        lut = AA.read_absco(absco_path; wavenumber_range=OXYGEN_757_CM1,
                            architecture=AA.CPU(), broadener_vmr=:all, exact_wavenumbers=true)
        AA.save_absco_lut(joinpath(directory, filename), lut)
        return Dict("source"=>"absco", "file"=>filename)
    end
    filename = "O2_757.par"
    lower, upper = OXYGEN_757_CM1
    source = AA.fetch_hitran(:O2; numin=lower, numax=upper, edition="HITRAN2024")
    open(joinpath(directory, filename), "w") do out
        count = 0
        for line in eachline(source)
            lower <= parse(Float64,line[4:15]) <= upper || continue
            println(out,line)
            count += 1
        end
        count > 0 || error("no HITRAN O₂ lines in the requested interval")
    end
    return Dict("source"=>"hitran", "file"=>filename, "edition"=>"HITRAN2024")
end

"""Stage matching native orbit 58704a inputs and O₂ spectroscopy for the archived 757 nm window."""
function stage_757(l1b, met, destination, absco_path=nothing)
    all(isfile, (l1b, met)) || throw(ArgumentError("supply the matching OCO-2 L1B and L2Met files"))
    isnothing(absco_path) || isfile(absco_path) || throw(ArgumentError("missing O₂ ABSCO HDF file"))
    target = abspath(destination)
    ispath(target) && throw(ArgumentError("choose a new staging directory"))
    archived = TOML.parsefile(joinpath(@__DIR__, "oco_v42_4.toml"))["windows"]["fluorescence_757nm"]
    run = TOML.parsefile(joinpath(@__DIR__, "run_757.toml"))
    recipe = TOML.parsefile(joinpath(@__DIR__, "recipe_757.toml"))
    pixels = run["oco"]["detector_pixel_map"]["windows"]["fluorescence_757nm"]["pixels"]
    spec = recipe["windows"]["fluorescence_757nm"]
    pixels == archived["fit_pixels_one_based"] && spec["fit_space"] == archived["fit_domain"] &&
        spec["continuum_degree"] == archived["continuum_degree"] ||
        error("the 757 nm example has drifted from the archived detector, continuum or fit settings")
    run["oco"]["l1b"], run["oco"]["met"] = abspath(l1b), abspath(met)
    mkpath(dirname(target))
    mktempdir(dirname(target)) do staging
        recipe["spectroscopy"]["O2"] = stage_oxygen_757(staging, absco_path)
        open(io -> TOML.print(io, recipe; sorted=true), joinpath(staging, "recipe_757.toml"), "w")
        open(io -> TOML.print(io, run; sorted=true), joinpath(staging, "run_757.toml"), "w")
        cp(AA.fetch_toon_lines(), joinpath(staging, "solar_merged.108.gz"))
        mv(staging,target)
    end
    return joinpath(target,"run_757.toml")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (3, 4) || error("usage: stage_757.jl L1B.h5 L2Met.nc4 NEW_DIRECTORY [o2_v52.hdf]")
    println(stage_757(ARGS...))
end
