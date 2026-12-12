# Offline OCO L1B, Met and recipe files shared by the native ingestion tests.
using HDF5: h5open
using Printf: @sprintf
import TOML

# A recipe-controlled solar feature and terrestrial line keep the ingestion test
# offline. The real-file mode tests L1B/Met and ILS parity, not an operational SIF product.
function recipe_files(dir)
    write(joinpath(dir,"solar.108"), @sprintf("%3d%13.6f%9.5f%9.5f%9.5f%9.5f%9.5f%9.5f",
          26, 1e7/769.90, 0.42, 0.37, 0.10, 0.12, 0.20, 0.22) * "\n")
    write(joinpath(dir,"oxygen.par"), rpad(@sprintf("%2d1%12.6f%10.3e%10.3e%5.3f%5.3f%10.3f%4.2f%8.5f",
          7, 1e7/770.10, 1e-26, 1.0, 0.06, 0.09, 100., 0.7, 0.0),160) * "\n")
    write(joinpath(dir,"science.toml"), """
        recipe_version = 1
        [solar]
        source = "toon"
        file = "solar.108"
        [spectroscopy.O2]
        source = "hitran"
        file = "oxygen.par"
        edition = "HITRAN2024"
        [windows.a]
        range_nm = [769.0, 771.0]
        reference_nm = 771.0
        continuum_degree = 1
        instrument = "measured"
        emission = "apparent"
        fixed_gases = ["O2"]
        """)
end

# Rewrite the recipe of `recipe_files` in `dir`: a walking (previous-accepted)
# shift and an H₂O log scale with an offline water line list.
function walking_water_recipe!(dir)
    file = joinpath(dir,"science.toml")
    recipe = TOML.parsefile(file)
    recipe["windows"]["a"]["states"] = ["shift","water"]
    recipe["spectroscopy"]["H2O"] = Dict("source"=>"hitran","file"=>"water.par","edition"=>"HITRAN2024")
    recipe["states"] = Dict(
        "shift"=>Dict("kind"=>"shift","lower"=>-5.0,"upper"=>5.0,"mean"=>0.0,"sigma"=>1.0,
                      "sequence"=>Dict("kind"=>"previous_accepted","process_sigma"=>0.25,"accept_chi2"=>2.0)),
        "water"=>Dict("kind"=>"log_scale","species"=>"H2O","mean"=>0.0,"sigma"=>1.0,"lower"=>-3.0,"upper"=>3.0))
    open(io -> TOML.print(io,recipe;sorted=true),file,"w")
    write(joinpath(dir,"water.par"), rpad(@sprintf("%2d1%12.6f%10.3e%10.3e%5.3f%5.3f%10.3e%4.2f%8.5f",
        1,1e7/770.22,1.0e-22,1.0,0.06,0.09,100.,0.7,0.0),160) * "\n")
    return file
end

# Rewrite the recipe of `recipe_files` in `dir` to fit a wavelength shift and an
# O₂ column scale, so the batched nonlinear solver and its line search run.
# `spectroscopy` replaces entries of the recipe's spectroscopy table.
function shift_oxygen_recipe!(dir; spectroscopy=Dict{String,Any}())
    file = joinpath(dir,"science.toml")
    recipe = TOML.parsefile(file)
    merge!(recipe["spectroscopy"],spectroscopy)
    delete!(recipe["windows"]["a"],"fixed_gases")
    recipe["windows"]["a"]["states"] = ["shift","oxygen"]
    recipe["states"] = Dict(
        "shift"=>Dict("kind"=>"shift","lower"=>-5.0,"upper"=>5.0,"mean"=>0.0,"sigma"=>1.0),
        "oxygen"=>Dict("kind"=>"scale","species"=>"O2","mean"=>1.0,"sigma"=>1.0,"lower"=>0.1,"upper"=>3.0))
    open(io -> TOML.print(io,recipe;sorted=true),file,"w")
    return file
end

function offline_l1(path; frames=2)
    nf, np, pixels = 8, frames, 1016
    ids = [2025071511271900 + 10*t + fp for fp in 1:nf,t in 1:np]
    h5open(path,"w") do h
        h["SoundingGeometry/sounding_id"] = ids
        quality = zeros(UInt64,nf,np)
        quality[8,2] = 1
        h["SoundingGeometry/sounding_qual_flag"] = quality
        h["FootprintGeometry/footprint_o2_qual_flag"] = zeros(Int32,nf,np)
        h["SoundingGeometry/sounding_zenith"] = [13.0 + fp/4 + t for fp in 1:nf, t in 1:np]
        h["SoundingGeometry/sounding_solar_zenith"] = [49.0 - fp/3 - t for fp in 1:nf, t in 1:np]
        h["SoundingGeometry/sounding_relative_velocity"] = [230.0 - 56fp + t for fp in 1:nf,t in 1:np]
        h["SoundingGeometry/sounding_solar_relative_velocity"] = [-130.0 - 8fp - t for fp in 1:nf,t in 1:np]
        h["SoundingGeometry/sounding_latitude"] = [-40.0 + 10fp + t for fp in 1:nf,t in 1:np]
        h["SoundingGeometry/sounding_altitude"] = [-100.0 + 400fp + 30t for fp in 1:nf,t in 1:np]
        h["Metadata/MaxMS"] = [7.0e20]
        h["InstrumentHeader/measureable_signal_max_observed"] = [8.8e20]
        coef = zeros(3,nf,1)
        for fp in 1:nf
            coef[:,fp,1] = [0.7600 + fp*1e-7, 1.24e-5, -1e-11]
        end
        h["InstrumentHeader/dispersion_coef_samp"] = coef
        flags = zeros(Int16,pixels,nf,1)
        flags[800,:,:] .= 2
        h["InstrumentHeader/bad_sample_list"] = flags
        knots = [-0.070,-0.038,-0.012,0.008,0.031,0.066]
        h["InstrumentHeader/ils_delta_lambda"] = repeat(knots ./ 1000, 1, pixels,nf,1)
        h["InstrumentHeader/ils_relative_response"] = repeat([0.,0.15,0.7,1.,0.33,0.],1,pixels,nf,1)
        h["InstrumentHeader/snr_coef"] = [k==1 ? 0.052+fp/3000 : 0.12+p/1e5
                                           for k in 1:2,p in 1:pixels,fp in 1:nf,b in 1:1]
        scale = [3e19 + fp*1e18 + t*4e17 for fp in 1:nf,t in 1:np]
        radiance = [scale[fp,t] * (0.82 - 0.09*exp(-((p-800)/3.2)^2) + p*1e-5)
                    for p in 1:pixels,fp in 1:nf,t in 1:np]
        radiance[808,1,2] = NaN
        radiance[812,2,1] = 9e20
        radiance[813,2,1] = 7.5e20  # exceeds noise normalization but falls below saturation
        h["SoundingMeasurements/radiance_o2"] = radiance
        h["SoundingMeasurements/rad_continuum_o2"] = scale
    end
    return ids
end

function offline_met(path, ids; reduced, invalid=:none, surface_bands=1)
    # Deliberately reverse frame order, so index-by-index matching gives the wrong profile.
    metids = reverse(ids;dims=2)
    invalid == :duplicate && (metids[1,1] = metids[1,2])
    invalid == :absent && (metids[1,1] += 500)
    nf, nt = size(ids)
    pressure = [p + 35fp + 400*(nt+1-j) for p in (1800.,31000.,80200.), fp in 1:nf, j in 1:nt]
    h5open(path,"w") do h
        key(p) = reduced ? replace(p,'/'=>'_') : p
        if reduced
            h["SoundingGeometry_sounding_id_Date"] = Int32.(div.(metids .- 2_000_000_000_000_000,1_000_000))
            h["SoundingGeometry_sounding_id_Time"] = Int32.(mod.(metids,1_000_000))
        else
            h["SoundingGeometry/sounding_id"] = metids
        end
        h[key("Meteorology/vector_pressure_levels_met")] = pressure
        h[key("Meteorology/temperature_profile_met")] = [204+14k+fp+t for k in 1:3,fp in 1:nf,t in 1:nt]
        h[key("Meteorology/specific_humidity_profile_met")] = [1e-4*k*(fp+t) for k in 1:3,fp in 1:nf,t in 1:nt]
        h[key("FootprintMeteorology/footprint_surface_pressure_met")] =
            [98400.0+20fp+300j+40(b-1) for b in 1:surface_bands,fp in 1:nf,j in 1:nt]
    end
end

