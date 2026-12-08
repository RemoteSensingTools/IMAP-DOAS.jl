# Stage matched Float64 public, fine, and fine-on-public-grid ABSCO tables for the four-window replay.
# julia --project=examples/oco2/native examples/oco2/legacy/fine_absco_stage.jl PUBLIC_RAW_DIR FINE_RAW_DIR OUTPUT_DIR [CO2 H2O O2]
using Statistics: median
include("four_window_stage.jl")
using .InstrumentOperator: NCDataset

const FINE_SOURCE_URL = "https://drive.google.com/drive/folders/1MN2CCe7FccfZFHRvqGIMdMwsZEAE4k8H"
const PRESSURE_REGIMES_HPA = ((0., 10.), (10., 100.), (100., 300.), (300., 700.), (700., Inf))

function atomic_write(write_file, path)
    mktemp(dirname(path)) do temporary_path, io
        close(io)
        write_file(temporary_path)
        mv(temporary_path, path; force=true)
    end
end

function gas_metadata(path)
    NCDataset(path) do ds
        name = only(filter(key -> occursin(r"^Gas_\d+_Absorption$", key), collect(keys(ds))))
        wavenumbers, pressures, temperatures, broadeners =
            map(key -> Array(ds[key]), ("Wavenumber", "Pressure", "Temperature", "Broadener_01_VMR"))
        steps = diff(wavenumbers)
        gap_indices = findall(>(2minimum(steps)), steps)
        ranges = zip(vcat(1, gap_indices .+ 1), vcat(gap_indices, length(wavenumbers)))
        bands = [Dict("first_cm1"=>wavenumbers[lo], "last_cm1"=>wavenumbers[hi], "nodes"=>hi-lo+1,
                      "step_cm1"=>round(median(@view steps[lo:hi-1]); digits=10)) for (lo,hi) in ranges]
        units = Dict(key=>get(ds[key].attrib, "units", "") for key in ("Wavenumber", "Pressure", "Temperature", name))
        meta = Dict("path"=>path, "size_bytes"=>filesize(path), "attributes"=>Dict(ds.attrib),
                    "units"=>units, "cube"=>name, "julia_cube_shape"=>collect(size(ds[name])),
                    "bands"=>bands, "pressure_hpa"=>Float64.(pressures) ./ 100,
                    "temperature_range_K"=>collect(extrema(temperatures)),
                    "broadener_nodes_vmr"=>round.(Float64.(broadeners); digits=8))
        return (; wavenumbers, pressures, temperatures, broadeners, meta)
    end
end

function comparison(fine, coarse, pressure)
    square_public = zeros(Float64, length(PRESSURE_REGIMES_HPA))
    square_delta = zeros(Float64, length(square_public))
    differences = zeros(Int, length(square_public))
    entries = zeros(Int, length(square_public))
    max_abs_diff = zeros(Float64, length(square_public))
    for (ip, p) in pairs(pressure)
        k = findfirst(bounds -> bounds[1] <= p < bounds[2], PRESSURE_REGIMES_HPA)
        fine_layer = @view fine[:, :, :, ip]
        coarse_layer = @view coarse[:, :, :, ip]
        for i in eachindex(fine_layer, coarse_layer)
            old = Float64(coarse_layer[i])
            new = Float64(fine_layer[i])
            isfinite(old) && isfinite(new) || error("non-finite absorption coefficient")
            entries[k] += 1
            differences[k] += old != new
            difference = new - old
            square_public[k] += old^2
            square_delta[k] += difference^2
            max_abs_diff[k] = max(max_abs_diff[k], abs(difference))
        end
    end
    rows = [Dict("pressure_hpa"=>[lo,hi], "entries"=>entries[k], "unequal_entries"=>differences[k],
                 "relative_l2_difference"=>sqrt(square_delta[k] / square_public[k]),
                 "max_abs_difference_cm2_molecule"=>max_abs_diff[k])
            for (k,(lo,hi)) in pairs(PRESSURE_REGIMES_HPA) if entries[k] > 0]
    return Dict("entries"=>sum(entries), "unequal_entries"=>sum(differences),
                "relative_l2_difference"=>sqrt(sum(square_delta) / sum(square_public)),
                "max_abs_difference_cm2_molecule"=>maximum(max_abs_diff), "by_pressure"=>rows)
end

file_sha256(path) = bytes2hex(open(io -> sha256(io, 1024^2), path))

function stage_fine_absco_gas(gas, public_root, fine_root, output_root)
    fine_lut_dir = mkpath(joinpath(output_root, "four-window-luts"))
    public_lut_dir = mkpath(joinpath(output_root, "four-window-public-f64-luts"))
    control_lut_dir = mkpath(joinpath(output_root, "four-window-fine-on-public-grid-luts"))
    bands = getproperty(FOUR_WINDOW_ABSCO, gas)
    fine_source = joinpath(fine_root, lowercase(string(gas)) * "_v52_fine.hdf")
    public_source = joinpath(public_root, lowercase(string(gas)) * "_v52.hdf")
    fine_data = gas_metadata(fine_source)
    public_data = gas_metadata(public_source)
    fine_data.meta["units"] == public_data.meta["units"] || error("physical units differ")
    isequal(fine_data.pressures, public_data.pressures) || error("pressure axes differ")
    isequal(fine_data.temperatures, public_data.temperatures) || error("temperature axes differ")
    isequal(fine_data.broadeners, public_data.broadeners) || error("broadener axes differ")
    fine_lut = four_window_absco(fine_source, gas, bands; FT=Float64)
    public_lut = four_window_absco(public_source, gas, bands; FT=Float64)
    all(>(0), diff(fine_lut.ν)) || error("fine wavenumbers are nonmonotone")
    fine_nodes = vcat([filter(ν -> lo <= ν <= hi, fine_data.wavenumbers) for (lo,hi) in bands]...)
    public_nodes = vcat([filter(ν -> lo <= ν <= hi, public_data.wavenumbers) for (lo,hi) in bands]...)
    fine_nodes == fine_lut.ν && public_nodes == public_lut.ν ||
        error("native source wavenumbers do not match saved LUT axes")
    indices = searchsortedfirst.(Ref(fine_nodes), public_nodes)
    all(<=(length(fine_nodes)), indices) && fine_nodes[indices] == public_nodes ||
        error("Fine ABSCO does not contain the exact public wavenumber nodes in the requested slices")
    coincident_values = fine_lut.σ[indices, :, :, :]
    control_lut = AA.AbscoLUT(fine_lut.mol, fine_lut.iso, public_lut.ν, fine_lut.p,
                             fine_lut.T, fine_lut.vmr, coincident_values; architecture=AA.CPU())

    stats = map(bands) do (lo,hi)
        pi = searchsortedfirst(public_nodes, lo):searchsortedlast(public_nodes, hi)
        fi = searchsortedfirst(fine_nodes, lo):searchsortedlast(fine_nodes, hi)
        stats = comparison(@view(control_lut.σ[pi,:,:,:]), @view(public_lut.σ[pi,:,:,:]), public_lut.p)
        merge!(stats, Dict("configured_bounds_cm1"=>[lo,hi], "public_nodes"=>length(pi), "fine_nodes"=>length(fi),
                           "public_actual_bounds_cm1"=>[public_nodes[first(pi)],public_nodes[last(pi)]],
                           "fine_actual_bounds_cm1"=>[fine_nodes[first(fi)],fine_nodes[last(fi)]]))
    end
    fine_data.meta["sha256"] = file_sha256(fine_source)
    public_data.meta["sha256"] = file_sha256(public_source)
    fine_lut_file = joinpath(fine_lut_dir, string(gas) * ".jls")
    public_lut_file = joinpath(public_lut_dir, string(gas) * ".jls")
    control_file = joinpath(control_lut_dir, string(gas) * ".jls")
    for (path, lut) in ((fine_lut_file, fine_lut), (public_lut_file, public_lut), (control_file, control_lut))
        atomic_write(file -> AA.save_absco_lut(file, lut), path)
        println("LUT ready ", path)
    end
    provenance = Dict("absorber"=>string(gas), "source_url"=>FINE_SOURCE_URL, "staged_precision"=>"Float64",
                      "pressure_temperature_broadener_axes_identical"=>true,
                      "max_coincident_wavenumber_difference_cm1"=>0.0,
                      "fine"=>fine_data.meta, "public"=>public_data.meta, "comparisons"=>collect(stats),
                      "public_lut"=>Dict("path"=>public_lut_file, "sha256"=>file_sha256(public_lut_file)),
                      "fine_lut"=>Dict("path"=>fine_lut_file, "sha256"=>file_sha256(fine_lut_file)),
                      "fine_on_public_grid_lut"=>Dict("path"=>control_file, "sha256"=>file_sha256(control_file)))
    metadata_file = joinpath(fine_lut_dir, "$(gas)_metadata.toml")
    atomic_write(metadata_file) do file
        open(io -> TOML.print(io, provenance; sorted=true), file, "w")
    end
    println("Metadata ready ", metadata_file)
end

function stage_fine_absco(args)
    3 <= length(args) <= 6 ||
        error("usage: fine_absco_stage.jl PUBLIC_RAW_DIR FINE_RAW_DIR OUTPUT_DIR [CO2 H2O O2]")
    public_root, fine_root, output_root = abspath.(args[1:3])
    gases = length(args) == 3 ? keys(FOUR_WINDOW_ABSCO) : Tuple(Symbol.(uppercase.(args[4:end])))
    all(in(keys(FOUR_WINDOW_ABSCO)), gases) && allunique(gases) ||
        throw(ArgumentError("Choose distinct gases from CO2, H2O, and O2"))
    for gas in gases
        stage_fine_absco_gas(gas, public_root, fine_root, output_root)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    stage_fine_absco(ARGS)
end
