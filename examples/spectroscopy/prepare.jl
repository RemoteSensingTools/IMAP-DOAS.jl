# Rebuild the illustrative detector measurement from the two synthetic line records.
import AtmosphericAbsorption as AA
using HDF5: h5open

function make_scene(destination)
    # ν is in cm⁻¹; wavelengths and the detector response are specified in nm.
    ν = collect(6198.0:0.025:6202.0)
    λ = reverse(1e7 ./ ν)
    p, T = [300., 800.], [230., 280.]
    dry_column = [3e24, 6e24]                  # molecules cm⁻²
    prior_vmr = [410e-6, 432e-6]               # dry-air mole fractions
    lines = AA.load_lines(AA.HitranPort(joinpath(@__DIR__, "co2_example.par")); mol=:CO2)
    model = AA.LineByLineModel(lines; architecture=AA.CPU())
    # Independent layer queries supply the synthetic observation at a known profile scale.
    τ = sum(reverse(AA.compute_cross_section(model,ν,p[i],T[i])) .* dry_column[i] .* prior_vmr[i]
            for i in eachindex(p))
    centers = 5:3:length(λ)-4
    detector = λ[centers]
    response = zeros(length(detector),length(λ))
    for (row,k) in enumerate(centers)
        response[row,k-1:k+1] .= (0.25,0.5,0.25)
    end
    incident, viewing = 1.25, 1.05
    scale = 1.04
    continuum = @. 0.35 + 0.03 * (λ-1613.0)
    radiance = response * (continuum .* exp.(-(incident+viewing) .* scale .* τ))
    h5open(destination,"w") do file
        w = "windows/co2/"
        for (name,values) in (
                "wavelength_nm"=>λ, "detector_nm"=>detector, "solar"=>ones(length(λ)),
                "pressure_hpa"=>p, "temperature_k"=>T, "dry_air_column"=>dry_column,
                "prior_vmr/CO2"=>prior_vmr, "response"=>response, "radiance"=>radiance,
                "noise_sigma"=>fill(1e-4,length(detector)),
                "incident_airmass"=>incident, "viewing_airmass"=>viewing)
            file[w*name] = values
        end
        file["truth/scale"] = scale
    end
end

make_scene(joinpath(@__DIR__,"two_layers.h5"))
