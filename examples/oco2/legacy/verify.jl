using SHA: sha256
using TOML: parsefile

const MANIFEST = joinpath(@__DIR__, "oco_v42_4.toml")
const WINDOWS = ["fluorescence_757nm", "fluorescence_771nm", "strong_co2_band", "weak_co2_band"]

function portable_path(path)
    parts = split(path, '/')
    return !any(part -> part in ("", ".", ".."), parts) &&
           !occursin(r"[:\\]", path) && !startswith(path, "\$")
end

function check_manifest(manifest)
    manifest["schema_version"] == 1 || error("Unsupported schema version")
    archive = manifest["archive"]
    hashes = archive["sha256"]
    for (path, hash) in hashes
        portable_path(path) || error("Nonportable archive path $path")
        occursin(r"^[0-9a-f]{64}$", hash) || error("Invalid SHA-256 for $path")
    end
    for key in ("entry_point", "build_file", "candidate_executable")
        haskey(hashes, archive[key]) || error("Missing SHA-256 for $key")
    end
    haskey(hashes, manifest["candidate_simulator"]["output"]) || error("Missing simulator SHA-256")
    all(entry -> portable_path(entry["path"]), values(manifest["absco"])) ||
        error("Nonportable ABSCO path")

    windows = manifest["windows"]
    sort!(collect(keys(windows))) == WINDOWS || error("Unexpected set of windows")
    for (name, window) in windows
        parameter_file = archive["parameter_directory"] * "/" * window["parameter_file"]
        for path in (parameter_file, window["solar"], window["reference_spectrum"], window["profiles"]...)
            haskey(hashes, path) || error("$name has no SHA-256 entry for $path")
        end
        length(window["absco"]) == length(window["profiles"]) ||
            error("$name has inconsistent ABSCO and profile lists")
        for key in window["absco"]
            haskey(manifest["absco"], key) || error("$name references unknown ABSCO entry $key")
        end
        first_pixel, last_pixel = window["parameter_pixel_bounds"]
        window["fit_pixels_one_based"] == [first_pixel, last_pixel + 2] ||
            error("$name has inconsistent one-based detector bounds")
        middle = first_pixel + (last_pixel - first_pixel + 3) ÷ 2
        window["continuum_pixel_one_based"] == middle || error("$name has an inconsistent continuum index")
        gas_count = window["gas_state_count"]
        all(key -> length(window[key]) == gas_count,
            ("gas_prior_scale", "gas_prior_sigma_scale", "gas_pressure_fraction_bounds")) ||
            error("$name has inconsistent gas-state arrays")
        non_polynomial = gas_count + 3 * window["fit_dispersion"] +
                         window["fit_solar_shift"] + window["fit_intensity_offset"]
        window["state_count"] == non_polynomial + window["continuum_degree"] + 1 ||
            error("$name has an inconsistent state count")
        if window["fit_intensity_offset"]
            window["relative_offset_state_index_one_based"] == non_polynomial ||
                error("$name has an inconsistent intensity-offset index")
        end
    end
    return nothing
end

function data_rows(path)
    return [split(line) for line in eachline(path) if !isempty(strip(line)) && !startswith(strip(line), '#')]
end

function check_window(root, manifest, name, window)
    archive = manifest["archive"]
    path = joinpath(root, archive["parameter_directory"], window["parameter_file"])
    config = Dict(key => value for (_, key, value) in data_rows(path))
    imap = "\$(IMAP_DIR)/"
    absco = "\$(ABSCO_IMAP_DIR)/"
    expected = (
        config["groupName"],
        parse(Int, config["channel"]),
        parse.(Int, [config["vXSecLow"], config["vXSecHigh"]]),
        parse.(Float64, [config["dFitLow"], config["dFitHigh"]]),
        parse(Int, config["stride"]),
        parse(Int, config["PolyDegree"]),
        parse(Int, config["maxIterations"]),
        parse(Float64, config["iterBreak"]),
        get(config, "linearFit", "0") == "1" ? "radiance" : "log_radiance",
        config["useShift"] == "1", config["useSunShift"] == "1",
        get(config, "useIntensOffset", "0") in ("1", "1.00"),
        config["writeSpectra"] == "1", config["writeJacobian"] == "1",
        imap * window["solar"], imap * window["reference_spectrum"],
    )
    actual = (
        name, window["channel"], window["parameter_pixel_bounds"], window["spectroscopy_bounds_nm"],
        window["stride"], window["continuum_degree"], window["max_iterations"], window["parameter_iter_break"],
        window["fit_domain"], window["fit_dispersion"], window["fit_solar_shift"], window["fit_intensity_offset"],
        window["write_spectra"], window["write_jacobian"], config["IoSpectra"], config["referenceFile"],
    )
    actual == expected || error("Manifest settings differ from $path")
    if window["fit_intensity_offset"]
        parse(Float64, config["Sa_fluo"]) == manifest["sif"]["relative_offset_prior_sigma"] ||
            error("Manifest relative offset prior differs from $path")
    end

    rows = data_rows(joinpath(root, window["reference_spectrum"]))
    files = filter(row -> row[1] == "File", rows)
    gases = filter(row -> row[1] != "File", rows)
    [row[2] for row in files] == [absco * manifest["absco"][key]["path"] for key in window["absco"]] ||
        error("$name references different ABSCO files")
    [row[5] for row in files] == [imap * path for path in window["profiles"]] ||
        error("$name references different profiles")
    [parse.(Float64, row[2:3]) for row in gases] == window["gas_pressure_fraction_bounds"] ||
        error("$name has different gas pressure bounds")
    [parse(Float64, row[4]) for row in gases] == window["gas_prior_scale"] ||
        error("$name has different gas prior scales")
    [parse(Float64, row[5]) for row in gases] == window["gas_prior_sigma_scale"] ||
        error("$name has different gas prior standard deviations")
    return nothing
end

function check_archive(root, manifest)
    hashes = manifest["archive"]["sha256"]
    failures = String[]
    for path in sort!(collect(keys(hashes)))
        file = joinpath(root, path)
        if !isfile(file)
            push!(failures, "Missing $path")
        elseif bytes2hex(open(sha256, file)) != hashes[path]
            push!(failures, "SHA-256 mismatch for $path")
        end
    end
    isempty(failures) || error(join(failures, '\n'))
    for (name, window) in manifest["windows"]
        check_window(root, manifest, name, window)
    end
    println("Verified ", length(hashes), " archive SHA-256 hashes and four parameter/reference lists.")
    return nothing
end

function main(args)
    length(args) <= 1 || error("Usage: julia verify.jl [archive-root]")
    manifest = parsefile(MANIFEST)
    check_manifest(manifest)
    isempty(args) ? println("Verified four-window manifest structure.") : check_archive(only(args), manifest)
    println("Replay input status: ", manifest["status"])
    return nothing
end

main(ARGS)
