# Stage the downloaded JPL Toon 2024 full-disk spectrum and matched Julia
# spectra for a detector retrieval comparison.
# julia --project=. examples/oco2/legacy/toon_resolution.jl JPL_DIR OUTPUT_DIR
import AtmosphericAbsorption as AA
using Printf: @printf
using SHA: sha256
using TOML: print as write_toml

const JPL_DIR_URL = "https://mark4sun.jpl.nasa.gov/toon/solar/"
const JPL_DISK_FILE = "solar_merged_20240731_600_33300_100.out.gz"
const JPL_DISK_SHA = "3e0689e9ae3fcf713fc4cb978de3022f6c189f8e3a48794ae0b0073a8daa756d"
const LINE_FILE = "solar_merged.108.gz"
const LINE_SHA = "4713d3c20b86b6d74f0ebf017067a953584ea56ee9456cd74c56197ffc1a1e5c"
const PADDED_WAVENUMBER = (12900, 13260)
const WINDOWS = (("757 nm", 756.3, 760.2), ("771 nm", 768.0, 771.5))

digest(path) = bytes2hex(open(sha256, path))

function verified(directory, filename, expected)
    path = abspath(directory, filename)
    digest(path) == expected || error("unexpected SHA-256 for $path")
    return path
end

function jpl_slice(path, bounds)
    wavenumber = Float64[]
    transmission = Float64[]
    open(`gzip -dc -- $path`) do io
        header, columns = parse.(Int, split(readline(io)))
        columns == 2 || error("expected two columns in the JPL spectrum")
        for _ in 2:header
            readline(io)
        end
        after = false
        for line in eachline(io)
            # Drain the gzip stream while only parsing the requested interval.
            after && continue
            fields = split(line)
            ν = parse(Float64, fields[1])
            ν < first(bounds) && continue
            if ν > last(bounds)
                after = true
                continue
            end
            push!(wavenumber, ν)
            push!(transmission, parse(Float64, fields[2]))
        end
    end
    extrema(wavenumber) == bounds || error("JPL grid does not span the requested interval")
    steps = diff(wavenumber)
    nominal_step = round((last(wavenumber)-first(wavenumber)) / length(steps); digits=8)
    all(Δ -> isapprox(Δ, nominal_step; atol=3e-12, rtol=0), steps) ||
        error("JPL grid is not uniformly spaced across the staged interval")
    return wavenumber, transmission, nominal_step, extrema(steps)
end

function stage_table(directory, name, grid, transmission; provenance=nothing)
    path = joinpath(directory, name)
    mktemp(directory) do temporary, io
        println(io, "# Vacuum wavelength in nm, dimensionless disk-integrated transmission")
        isnothing(provenance) || println(io,"# ",provenance)
        for i in reverse(eachindex(grid))
            @printf(io, "%.17g %.17g\n", 1e7 / grid[i], transmission[i])
        end
        close(io)
        mv(temporary, path; force=true)
    end
    return digest(path)
end

# Interpolate in vacuum wavelength, as the recipe's tabulated solar model does.
# Values and query coordinates use increasing wavelength here.
function interpolate_wavelength(grid, transmission, query)
    x = 1e7 ./ reverse(grid)
    y = reverse(transmission)
    map(query) do λ
        i = min(searchsortedlast(x, λ), length(x)-1)
        fraction = (λ - x[i]) / (x[i+1] - x[i])
        return muladd(fraction, y[i+1]-y[i], y[i])
    end
end

function metrics(label, wavelength, actual, reference)
    for (name, lo, hi) in WINDOWS
        selected = findall(λ -> lo <= λ <= hi, wavelength)
        delta = actual[selected] .- reference[selected]
        rms = sqrt(sum(abs2, delta) / length(delta))
        peak = argmax(abs.(delta))
        @printf("%-35s %s  n=%6d  rms=%.8g  max=%.8g at %.7f nm\n",
                label, name, length(delta), rms, abs(delta[peak]), wavelength[selected[peak]])
    end
end

function run_staging(jpl_directory, output_directory)
    source = verified(jpl_directory, JPL_DISK_FILE, JPL_DISK_SHA)
    line_path = verified(jpl_directory, LINE_FILE, LINE_SHA)
    grid, posted, step, measured_steps = jpl_slice(source, PADDED_WAVENUMBER)
    @printf("JPL grid step %.8g cm⁻¹ (measured range %.15g–%.15g)\n", step, measured_steps...)
    step == 0.01 || error("expected a 0.01 cm⁻¹ native grid for the refinement comparison")
    lines = AA.ToonLineList(line_path)
    generated = AA.solar_transmittance(lines, grid; disk_fraction=1)
    grid_quarter = range(first(grid), last(grid); step=step/4)
    grid_eighth = range(first(grid), last(grid); step=step/8)
    grid == grid_quarter[1:4:end] && grid_quarter == grid_eighth[1:2:end] ||
        error("the refined grids must share the JPL nodes exactly")
    quarter = AA.solar_transmittance(lines, grid_quarter; disk_fraction=1)
    eighth = AA.solar_transmittance(lines, grid_eighth; disk_fraction=1)
    mkpath(output_directory)
    tables = Dict(
        "jpl-di-nm.dat" => stage_table(output_directory, "jpl-di-nm.dat", grid, posted),
        "julia-jpl-grid-nm.dat" => stage_table(output_directory, "julia-jpl-grid-nm.dat", grid, generated),
        "julia-0.0025cm1-nm.dat" => stage_table(output_directory, "julia-0.0025cm1-nm.dat", grid_quarter, quarter),
        "julia-0.00125cm1-nm.dat" => stage_table(output_directory, "julia-0.00125cm1-nm.dat", grid_eighth, eighth),
    )
    # The JPL product used the full atlas range. Verify that the staged
    # all-line synthesis reproduces the slice of the full-domain 90 cm⁻¹ setup.
    atlas_grid = 600.00:step:33300.00
    atlas = AA.solar_transmittance(lines, atlas_grid; disk_fraction=1, line_margin=90)
    atlas_rows = searchsortedfirst(atlas_grid, first(grid)):searchsortedlast(atlas_grid, last(grid))
    @printf("Local all-line vs full-atlas slice max %.8g\n", maximum(abs, generated .- view(atlas, atlas_rows)))

    metrics("Julia vs JPL at identical nodes", 1e7 ./ grid, generated, posted)
    metrics("Julia 0.0025 vs 0.00125 at nodes", 1e7 ./ grid_quarter, quarter, eighth[1:2:end])
    fine_wavelength = 1e7 ./ reverse(grid_eighth)
    metrics("Julia 0.01 interpolated vs 0.00125", fine_wavelength,
            interpolate_wavelength(grid, generated, fine_wavelength), reverse(eighth))
    metrics("Julia 0.0025 interpolated vs 0.00125", fine_wavelength,
            interpolate_wavelength(grid_quarter, quarter, fine_wavelength), reverse(eighth))

    provenance = Dict(
        "jpl_spectrum_url" => JPL_DIR_URL * JPL_DISK_FILE, "jpl_spectrum_sha256" => JPL_DISK_SHA,
        "line_list_url" => JPL_DIR_URL * LINE_FILE, "line_list_sha256" => LINE_SHA,
        "jpl_step_cm1" => step, "wavenumber_bounds_cm1" => collect(PADDED_WAVENUMBER),
        "atmospheric_absorption_version" => string(pkgversion(AA)),
        "atmospheric_absorption_solar_jl_sha256" => digest(joinpath(dirname(pathof(AA)), "solar.jl")),
        "disk_fraction" => 1, "julia_line_selection" => "all lines",
        "staged_sha256" => tables,
    )
    open(joinpath(output_directory, "provenance.toml"), "w") do io
        write_toml(io, provenance; sorted=true)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("expected JPL_DIR and OUTPUT_DIR")
    run_staging(ARGS...)
end
