# Stage the two CO₂ band fits for three footprint-4 soundings from OCO-2 orbit 58704a.
import AtmosphericAbsorption as AA
import IMAPDOAS
import InstrumentOperator  # Loads the NCDatasets reader used by read_absco.
import TOML

# The ABSCO bounds include the native ILS wings, Doppler and ±20 pm shift.
const TRACE_BANDS = (
    (; id="weak", nm=[1597.94, 1605.92], pixels=[210, 454], cm1=(6221, 6264)),
    (; id="strong", nm=[2047.66, 2059.89], pixels=[100, 382], cm1=(4850, 4889)),
)

function stage_trace_band(directory, band, l1b, met, absco_dir, toon)
    dir = mkdir(joinpath(directory, band.id))
    spectroscopy = Dict{String,Any}()
    for gas in ("CO2", "H2O")
        source = joinpath(absco_dir, lowercase(gas) * "_v52.hdf")
        lut = AA.read_absco(source; wavenumber_range=band.cm1,
                            architecture=AA.CPU(), broadener_vmr=:all, exact_wavenumbers=true)
        filename = gas * ".jls"
        AA.save_absco_lut(joinpath(dir, filename), lut)
        spectroscopy[gas] = Dict("source"=>"absco", "file"=>filename)
    end

    window = Dict("range_nm"=>band.nm, "instrument"=>"measured", "continuum"=>"pre_ils",
                  "continuum_degree"=>2, "states"=>["co2_scale", "h2o_scale", "shift_pm"])
    states = Dict(
        "co2_scale"=>Dict("kind"=>"log_scale", "species"=>"CO2", "mean"=>0, "sigma"=>0.1),
        "h2o_scale"=>Dict("kind"=>"log_scale", "species"=>"H2O", "mean"=>0, "sigma"=>0.5),
        "shift_pm"=>Dict("kind"=>"shift", "mean"=>0, "sigma"=>5, "lower"=>-20, "upper"=>20),
    )
    recipe = Dict("recipe_version"=>1, "spectroscopy"=>spectroscopy,
                  "solar"=>Dict("source"=>"toon", "file"=>joinpath("..", toon), "disk_fraction"=>1),
                  "windows"=>Dict(band.id=>window), "states"=>states)
    # Uniform dry CO₂ prior from the archived frame 5305 CO₂ / dry-air column ratio.
    oco = Dict("l1b"=>l1b, "met"=>met, "frames"=>[2348, 4189, 5305], "footprints"=>[4],
               "grid_step_nm"=>0.002, "pixel_ranges"=>Dict(band.id=>band.pixels),
               "gas_vmr"=>Dict("CO2"=>379.01358e-6))
    run = Dict("run_version"=>1, "recipe"=>"native_recipe.toml", "oco"=>oco,
               "output"=>"native_result.nc")
    for (name, table) in (("native_recipe.toml", recipe), ("native_run.toml", run))
        open(io -> TOML.print(io, table; sorted=true), joinpath(dir, name), "w")
    end
    IMAPDOAS.read_run(joinpath(dir, "native_run.toml"))
    return nothing
end

function stage_trace_gas(l1b, met, absco_dir, toon_file, destination)
    target = abspath(destination)
    ispath(target) && throw(ArgumentError("choose a new output directory: $target"))
    for path in (l1b, met, toon_file, joinpath(absco_dir, "co2_v52.hdf"),
                 joinpath(absco_dir, "h2o_v52.hdf"))
        isfile(path) || throw(ArgumentError("missing input file: $path"))
    end
    toon = endswith(lowercase(toon_file), ".gz") ? "solar_merged.108.gz" : "solar_merged.108"
    mkpath(dirname(target))
    mktempdir(dirname(target)) do staging
        cp(toon_file, joinpath(staging, toon))
        for band in TRACE_BANDS
            stage_trace_band(staging, band, abspath(l1b), abspath(met), absco_dir, toon)
        end
        mv(staging, target)
    end
    return [joinpath(target, band.id, "native_run.toml") for band in TRACE_BANDS]
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 5 || error("usage: stage.jl L1B MET ABSCO_DIR TOON_FILE NEW_DIRECTORY")
    foreach(println, stage_trace_gas(ARGS...))
end
