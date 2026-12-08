# julia --project=. examples/oco2/check_red_oxygen.jl OCO2_L1B OCO3_L1B
import AtmosphericAbsorption as AA
include("screen_red_windows.jl")

"Disk-integrated Toon sunlight and HITRAN2024 O₂ cross sections (cm²/molecule, 600 hPa, 270 K)."
function red_spectroscopy(λ)
    ν = reverse(1e7 ./ λ)                  # cm⁻¹ in increasing order
    lines = AA.load_lines(AA.HitranPort(; edition="HITRAN2024"); mol=:O2, iso=-1,
                          ν_min=first(ν)-45, ν_max=last(ν)+45)
    model = AA.LineByLineModel(lines; profile=AA.Voigt(), wing_cutoff=40.0, vmr=0.2095)
    σ = reverse(AA.compute_cross_section(model, ν, 600.0, 270.0; vmr=0.2095))
    solar = reverse(AA.solar_transmittance(AA.ToonLineList(AA.fetch_toon_lines()), ν))
    return (; solar, σ, centers=sort(1e7 ./ lines.ν0))
end

function check_red_oxygen(files)
    isempty(files) && error("supply native OCO L1B files with band-1 instrument headers")
    λ = 770.4:0.0005:773.25                # vacuum nm, including ILS wings
    solar, σ, centers = red_spectroscopy(λ)
    spectra = hcat(solar, solar .* exp.(-1e25 .* σ))
    for path in files
        h5open(path) do h
            header = h["InstrumentHeader"]
            fps = axes(header["bad_sample_list"], 2)
            native = [oxygen_channels(header, fp) for fp in fps]
            println(basename(path))
            for (label, grids) in (("native", [w for (w, _) in native]),
                                   ("flag zero", [w[m .== 0] for (w, m) in native]))
                @printf("  %s, endpoints across footprints: %.4f–%.4f / %.4f–%.4f nm\n",
                        label, extrema(minimum.(grids))..., extrema(maximum.(grids))...)
            end
            # Include spatially flagged samples only in their own diagnostic column.
            projected = [convolved_channels(h, fp, λ, spectra; mask_values=(0, 2)) for fp in fps]
            for center in centers, flag in (0, 2)
                772 < center <= maximum(maximum(w) for (w, _) in native) || continue
                depths = Float64[]
                for d in projected
                    # Peak line depth among good channels within ±0.02 nm of the catalog center.
                    near = findall(i -> d.flags[i] == flag && abs(d.wave[i] - center) <= 0.02, eachindex(d.wave))
                    isempty(near) && continue
                    push!(depths, maximum(1 .- d.values[near, 2] ./ d.values[near, 1]))
                end
                @printf("  %.5f nm, flag %d: %d/%d footprints", center, flag, length(depths), length(fps))
                if !isempty(depths)
                    @printf(", %.3f–%.3f%% modeled O₂ depression", (100 .* extrema(depths))...)
                end
                println()
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_red_oxygen(ARGS)
end
