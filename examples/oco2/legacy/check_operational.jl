# julia --project=. examples/oco2/legacy/check_operational.jl FULL.h5 REDUCED.nc4
using HDF5: h5open, attributes, read_attribute
using SHA: sha256
using TOML: parsefile

"""Verify the paired 58704a operational products and list their retrieval datasets."""
function check_operational(full_path, subset_path)
    ref = parsefile(joinpath(@__DIR__, "operational_58704a.toml"))
    for (path, key) in ((full_path, "full_sha256"), (subset_path, "subset_sha256"))
        bytes2hex(open(sha256, path)) == ref[key] || error("File differs from reference $key")
    end
    h5open(full_path) do full
        h5open(subset_path) do subset
            only(read(full["Metadata/BuildId"])) == ref["build"] || error("Build mismatch")
            only(read(full["Metadata/CollectionLabel"])) == ref["collection"] || error("Collection mismatch")
            id = read(full["SoundingGeometry/sounding_id"])
            size(id) == (ref["footprints"], ref["frames"]) && allunique(id) || error("Invalid sounding grid")
            # This subset stores YYMMDDhh and mmssTf as two integers (T = tenth, f = footprint).
            date = read(subset["SoundingGeometry_sounding_id_Date"])
            time = read(subset["SoundingGeometry_sounding_id_Time"])
            (id .÷ 10^6) .% 10^8 == date && id .% 10^6 == time || error("Sounding identity mismatch")

            println("field\tin_reduced_product\tunits_as_archived")
            for group in ("DOASCO2", "DOASCloudScreen", "DOASFluorescence"), name in keys(full[group])
                field, flat = "$group/$name", "$(group)_$name"
                data = full[field]
                retained = haskey(subset, flat)
                if retained
                    isequal(read(data), read(subset[flat])) || error("Different values for $field")
                end
                units = haskey(attributes(data), "Units") ? read_attribute(data, "Units") : "unspecified"
                println(field, '\t', retained, '\t', units isa AbstractArray ? only(units) : units)
            end
            weak = read(full["DOASCO2/co2_column_weak_band_idp"])
            strong = read(full["DOASCO2/co2_column_strong_band_idp"])
            ratio = read(full["DOASCloudScreen/co2_ratio_idp"])
            usable = @. isfinite(weak) && isfinite(strong) && isfinite(ratio) && min(weak, strong, ratio) > 0
            count(usable) == ref["positive_co2_pairs"] || error("Different positive CO₂ sample")
            largest = maximum(abs.(Float64.(weak[usable]) ./ strong[usable] .- ratio[usable]))
            largest <= ref["co2_ratio_atol"] || error("Archived weak/strong CO₂ ratio disagrees")
            @info "Verified operational reference" soundings=length(id) positive_pairs=count(usable) max_ratio_difference=largest
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("Expected the full 58704a L2IDP and its reduced NetCDF product")
    check_operational(ARGS...)
end
