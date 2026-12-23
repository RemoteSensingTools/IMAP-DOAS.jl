import AtmosphericAbsorption as AA
import InstrumentOperator  # Enables the NCDatasets ABSCO reader.
using SHA: sha256
using TOML
include("toon_resolution.jl")

# The two disjoint slices per gas leave room for measured ILS wings and
# spacecraft Doppler and residual wavelength calibration.
const FOUR_WINDOW_ABSCO = (
    O2=((12885, 13050), (13100, 13265)),
    CO2=((4850, 4889), (6221, 6264)),
    H2O=((4850, 4889), (6221, 6264)),
)
const ARCHIVED_CO2_PROFILE = "static_input/profiles/usstandar_co2_new.dat"
const FOUR_WINDOW_SOLAR_BANDS = ((4850,4889),(6221,6264),(12885,13265))

function toon_table_provenance(line_hash,step)
    generator_hash = digest(pkgdir(AA,"src","solar.jl"))
    return "line_list_sha256=$line_hash generator_sha256=$generator_hash disk_fraction=1 step_cm1=$step AtmosphericAbsorption=$(pkgversion(AA))"
end

function stage_toon_table(directory, path)
    line_hash = digest(path)
    lines = AA.ToonLineList(path)
    digest(path) == line_hash || error("solar line list changed while staging")
    provenance = toon_table_provenance(line_hash,0.0025)
    files = map(FOUR_WINDOW_SOLAR_BANDS) do (lo,hi)
        grid = range(lo,hi;step=0.0025)
        name = "toon_$(lo)_$(hi).tsv"
        stage_table(directory,name,grid,AA.solar_transmittance(lines,grid;disk_fraction=1);provenance)
        name
    end
    return Dict("source"=>"tabulated","files"=>collect(files))
end

function four_window_absco(path, gas, bands; FT=Float32)
    tables = map(bands) do band
        AA.read_absco(path; wavenumber_range=band, architecture=AA.CPU(), broadener_vmr=:all, FT,
                      exact_wavenumbers=true)
    end
    lower, upper = tables
    lower.mol == upper.mol == AA.resolve_molecule(gas) && lower.iso == upper.iso ||
        throw(ArgumentError("unexpected absorber in $path"))
    lower.p == upper.p && lower.T == upper.T && lower.vmr == upper.vmr ||
        throw(ArgumentError("incompatible ABSCO atmospheric axes in $path"))
    last(lower.ν) < first(upper.ν) || throw(ArgumentError("overlapping ABSCO slices in $path"))
    # AA looks up each requested wavenumber on the actual nodes. Both native
    # windows for this gas lie wholly within their corresponding slice.
    return AA.AbscoLUT(lower.mol, lower.iso, vcat(lower.ν, upper.ν), lower.p, lower.T,
                       lower.vmr, cat(lower.σ, upper.σ; dims=1); architecture=AA.CPU())
end

function write_four_window_toml(dir, name, table)
    open(io -> TOML.print(io, table; sorted=true), joinpath(dir, name), "w")
end

function archived_solar(root, manifest)
    isnothing(root) && throw(ArgumentError("--archive-solar needs --archive-root pointing to the v42_4 checkout"))
    paths = sort!(unique([w["solar"] for w in values(manifest["windows"])]))
    return map(paths) do path
        file = abspath(root,path)
        bytes2hex(open(sha256,file)) == manifest["archive"]["sha256"][path] ||
            throw(ArgumentError("archived solar spectrum SHA-256 mismatch for $path"))
        file
    end
end

"""Stage the four independent native OCO-2 fits with locally available ABSCO 5.2 and Toon data."""
function stage_four_window(l1b, met, absco_dir, toon, destination; archive_pixels=false, archive_root=nothing, archive_solar=false, tabulate_toon=false)
    archive_solar && tabulate_toon && throw(ArgumentError("select one solar source: --archive-solar or --tabulate-toon"))
    gas_files = Dict(gas => joinpath(absco_dir, lowercase(string(gas))*"_v52.hdf")
                     for gas in keys(FOUR_WINDOW_ABSCO))
    for path in (l1b, met, values(gas_files)..., (archive_solar ? () : (toon,))...)
        isfile(path) || throw(ArgumentError("missing input file $path"))
    end
    target = abspath(destination)
    ispath(target) && throw(ArgumentError("choose a new staging directory $target"))
    recipe = TOML.parsefile(joinpath(@__DIR__, "four_window_recipe.toml"))
    run = TOML.parsefile(joinpath(@__DIR__, "four_window_run.toml"))
    run["oco"]["l1b"], run["oco"]["met"] = abspath(l1b), abspath(met)
    manifest = TOML.parsefile(joinpath(@__DIR__, "oco_v42_4.toml"))
    if archive_pixels
        windows = run["oco"]["detector_pixel_map"]["windows"]
        for (id, archived) in manifest["windows"]
            windows[id]["pixels"] = archived["fit_pixels_one_based"]
        end
    end
    recipe["solar"] = archive_solar ?
        Dict("source"=>"tabulated", "files"=>archived_solar(archive_root,manifest)) :
        merge(recipe["solar"],Dict("file"=>abspath(toon)))
    profile_path = isnothing(archive_root) ? nothing : joinpath(abspath(archive_root),ARCHIVED_CO2_PROFILE)
    digest = manifest["archive"]["sha256"][ARCHIVED_CO2_PROFILE]
    if !isnothing(profile_path)
        isfile(profile_path) || throw(ArgumentError("missing archived CO₂ pressure profile $profile_path"))
        run["oco"]["gas_vmr"]["CO2"] = Dict(
            "source"=>"physical_estimate", "provider"=>"pressure_table_vmr", "file"=>basename(profile_path),
            "pressure_unit"=>"hPa", "vmr_unit"=>"ppm", "pressure_column"=>3, "vmr_column"=>5, "sha256"=>digest)
    end
    mkpath(dirname(target))
    mktempdir(dirname(target)) do staging
        tabulate_toon && (recipe["solar"] = stage_toon_table(staging,toon))
        if !isnothing(profile_path)
            profile_bytes = read(profile_path)
            bytes2hex(sha256(profile_bytes)) == digest || throw(ArgumentError("archived CO₂ pressure profile SHA-256 mismatch"))
            write(joinpath(staging,basename(profile_path)),profile_bytes)
        end
        for (gas, bands) in pairs(FOUR_WINDOW_ABSCO)
            recipe["spectroscopy"][string(gas)]["wavenumber_ranges_cm1"] = collect.(collect(bands))
            lut = four_window_absco(gas_files[gas], gas, bands)
            AA.save_absco_lut(joinpath(staging, recipe["spectroscopy"][string(gas)]["file"]), lut)
        end
        write_four_window_toml(staging, "four_window_recipe.toml", recipe)
        write_four_window_toml(staging, "four_window_run.toml", run)
        mv(staging, target)
    end
    return joinpath(target, "four_window_run.toml")
end

function stage_four_window_cli(args)
    arguments = copy(args)
    archive_pixels = false
    archive_solar = false
    tabulate_toon = false
    archive_root = nothing
    while !isempty(arguments) && startswith(first(arguments),"--")
        option = popfirst!(arguments)
        if option == "--archive-pixels"
            archive_pixels = true
        elseif option == "--archive-solar"
            archive_solar = true
        elseif option == "--tabulate-toon"
            tabulate_toon = true
        elseif option == "--archive-root" && !isempty(arguments)
            archive_root = popfirst!(arguments)
        else
            error("unknown or incomplete option $option")
        end
    end
    length(arguments) == 5 || error(
        "usage: four_window_stage.jl [--archive-root IMAP_DOAS_TRUNK] [--archive-pixels] [--archive-solar | --tabulate-toon] L1B MET ABSCO_5_2_DIR TOON_FILE NEW_DIRECTORY")
    return stage_four_window(arguments...; archive_pixels,archive_root,archive_solar,tabulate_toon)
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(stage_four_window_cli(ARGS))
end
