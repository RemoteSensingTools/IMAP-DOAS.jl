# The shipped three-window OCO-2 SIF recipe with the detector selection of its run
# (examples/oco2/native/modern_sif_*.toml), from L1B and Met files to fitted states on the CPU.
# The radiances come from the forward model below, which shares no code with IMAPDOAS: Gaussian
# lines, layers integrated in thin slices under local gravity, and the measured line shape
# integrated on a grid of its own. The recipe must accept every sounding and return its truth.
using Test, IMAPDOAS, HDF5, TOML
import AtmosphericAbsorption as AA
import InstrumentOperator
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

const SIF_EXAMPLE = joinpath(@__DIR__, "..", "examples", "oco2", "native")
const FOOTPRINT, FRAMES = 3, 1:2

"""
Injected states of a frame in the recipe's units (shifts in pm, SIF relative to the continuum,
pressure in hPa). Light is reflected above the Met surface in frame 1 and below it in frame 2.
"""
truth(frame) = Dict("shift_757"=>2.1-frame, "sif_757"=>0.010+0.004frame, "h2o_757"=>1.3-0.2frame, "solar_velocity_757"=>0.0,
                    "shift_771"=>frame-1.5, "sif_771"=>0.016-0.003frame, "reflector_pressure_771"=>(930.0,830.0)[frame],
                    "solar_velocity_771"=>0.0, "capped_oxygen"=>0.91+0.06frame, "capped_shift"=>1.2frame-2, "capped.sif"=>0.012+0.002frame)
"""Surface pressure (hPa) of band 1 per frame: the lowest Met level, near 807 hPa, is below ground in frame 2."""
const SURFACE_HPA = (985.0,780.0)
"""Specific humidity of the lowest Met level, high enough for the foreign broadening by water vapour to matter."""
const SURFACE_HUMIDITY = 0.018

"""
Largest error of a fitted state in its posterior σ (radiance noise near 0.2 %). The solver stops within 0.02 σ of the
optimum (2√(tolerance · states)) and the oxygen and water priors pull by up to 0.016 σ. Standard instead of local
gravity, 0.3 to 0.5 % of the air mass, gives 0.3 σ.
"""
const TRUTH_TOLERANCE_SIGMA = 0.05
"""Largest reduced χ² of these noise-free spectra: both forward models agree within 1 % of the noise."""
const MODEL_AGREEMENT_CHI2 = 1e-4

line(λ,center,width) = exp(-((λ-center)/width)^2)
solar(λ) = 1 - 0.40line(λ,758.35,0.020) - 0.50line(λ,758.95,0.025) - 0.45line(λ,769.72,0.020) - 0.50line(λ,770.12,0.025) -
           0.45line(λ,771.35,0.025) - 0.35line(λ,772.05,0.020)
# Cross sections (cm²) at vacuum wavelength λ (nm). Their common factor is linear in pressure (hPa),
# temperature (K) and wet water mole fraction, as the ABSCO tables interpolate it.
oxygen(λ) = 1e-29 + 6e-28line(λ,758.80,0.006) + 6e-26*(line(λ,769.85,0.006) + 0.7line(λ,770.02,0.005) + 0.9line(λ,770.25,0.006) +
            0.5line(λ,771.40,0.007) + 0.8line(λ,771.95,0.006))
water(λ) = 1e-28 + 1e-24*(line(λ,758.55,0.007) + 0.1line(λ,770.17,0.008) + 0.1line(λ,771.60,0.008))
broadening(p,t,wet) = (0.6+p/2500)*(0.5+t/500)*(1+10wet)

"""The recipe's ABSCO tables and solar bands, sampled from the functions above."""
function write_spectra(dir, recipe)
    pressure, temperature, wet = [0.5,500.,1000.,1500.], [180.,260.,340.], [0.0,0.06]
    for (gas,section) in (("O2",oxygen),("H2O",water))
        (;file,wavenumber_ranges_cm1) = NamedTuple(Symbol(k)=>v for (k,v) in recipe["spectroscopy"][gas])
        ν = reduce(vcat,[collect(lo:0.01:hi) for (lo,hi) in wavenumber_ranges_cm1])
        cube = [section(1e7/x)*broadening(p,t,w) for x in ν, w in wet, t in temperature, p in pressure]
        table = AA.AbscoLUT(AA.resolve_molecule(gas),-1,ν,pressure,repeat(temperature,1,length(pressure)),wet,cube;architecture=AA.CPU())
        AA.save_absco_lut(joinpath(dir,file),table)
    end
    for (file,(lo,hi)) in zip(recipe["solar"]["files"],((757.5,760.),(769.,773.)))
        λ = collect(range(lo,hi;step=0.0005))
        source = (;version="test",source_sha256="0"^64,source_hash_kind="file_bytes",disk_fraction=0.35,spacing=0.0005,
                  line_margin=90.0,interpolation=AA.SOLAR_INTERPOLATION)
        AA.save_solar_transmission(joinpath(dir,file),AA.solar_interpolant(:wavelength_nm,λ,solar.(λ),source))
    end
end

"""
Slant optical depth per unit cross section of O₂ and water in one Met column, over the whole column
and above the reflecting pressure `reflector` (Pa). Below the surface the lowest layer goes on, dry.
"""
function slant_columns(p,t,q,surface,reflector,airmass,latitude,altitude)
    edges = [max(0,1.5p[1]-p[2]/2); (p[1:2] .+ p[2:3])./2; surface]
    # The lowest level can lie below the surface; its layer then acts at its mid pressure.
    centre = [p[1:2]; p[3] > surface ? (edges[3]+surface)/2 : p[3]]
    dry = independent_dry_columns(edges,t,q,latitude,altitude)
    moist = (0.0289647/0.01801528) .* q ./ (1 .- q)              # mole H₂O per mole dry air
    factor = airmass .* broadening.(centre./100,t,moist./(1 .+ moist))
    o2, h2o = 0.2095 .* dry .* factor, moist .* dry .* factor
    kept = clamp.((reflector .- edges[1:3])./diff(edges),0,1)
    below = airmass*0.2095*dry[3]*max(reflector-surface,0)/(surface-edges[3])*broadening(surface/100,t[3],0)
    return (;o2=sum(o2),h2o=sum(h2o),reflected_o2=sum(kept.*o2)+below,reflected_h2o=sum(kept.*h2o))
end

"""
Give footprint `FOOTPRINT` of the offline L1B `l1` the dispersion, line shape and noise of an O₂
A-band spectrum, and the radiances of `truth` in the atmosphere of `met` at the detector `pixels`.
"""
function write_radiances(l1, met, pixels)
    c, fp = 299792458.0, FOOTPRINT
    dispersion_nm = (757.553,0.01566,-2.5e-7)
    # The table ends at the same distance on both sides, as in the OCO files: the operator extrapolates a shorter side.
    offsets_nm, shape = [-0.070,-0.038,-0.012,0.008,0.031,0.070], [0.,0.15,0.7,1.,0.33,0.]
    δ = collect(-0.070:0.0001:0.070)
    weight = map(δ) do x
        k = clamp(searchsortedlast(offsets_nm,x),1,length(offsets_nm)-1)
        shape[k] + (shape[k+1]-shape[k])*(x-offsets_nm[k])/(offsets_nm[k+1]-offsets_nm[k])
    end
    weight ./= sum(weight)
    h5open(l1,"r+") do h
        h["InstrumentHeader/dispersion_coef_samp"][:,fp,1] = collect(dispersion_nm)./1000
        h["InstrumentHeader/ils_delta_lambda"][:,:,fp,1] = repeat(offsets_nm./1000,1,1016)
        h["InstrumentHeader/ils_relative_response"][:,:,fp,1] = repeat(shape,1,1016)
        # Noise of 0.2 % instead of the 4.5 % of the offline L1B.
        h["InstrumentHeader/snr_coef"][:,:,fp,1] = h["InstrumentHeader/snr_coef"][:,:,fp,1]./25
        for t in FRAMES
            geometry(name) = h["SoundingGeometry/sounding_$name"][fp,t]
            x = truth(t)
            airmass = sum(1/(cosd(z)+0.50572*(96.07995-z)^(-1.6364)) for z in (geometry("solar_zenith"),geometry("zenith")))
            column = h5open(met) do m
                field(name) = m[name][:,fp,end+1-t]        # the offline Met holds the frames in reverse
                slant_columns(field("Meteorology_vector_pressure_levels_met"),field("Meteorology_temperature_profile_met"),
                              field("Meteorology_specific_humidity_profile_met"),100SURFACE_HPA[t],100x["reflector_pressure_771"],
                              airmass,geometry("latitude"),geometry("altitude"))
            end
            earth = 1 - geometry("relative_velocity")/c
            sun = earth*(1 + geometry("solar_relative_velocity")/c)
            beam(λ,o2,h2o) = solar(λ/sun)*exp(-oxygen(λ/earth)*o2 - water(λ/earth)*h2o)
            detected(f,λ,shift_pm) = [sum(weight[i]*f(d+shift_pm/1000+δ[i]) for i in eachindex(δ)) for d in λ]
            function write_window(spectrum,pixels)
                h["SoundingMeasurements/radiance_o2"][pixels,fp,t] =
                    h["SoundingMeasurements/rad_continuum_o2"][fp,t] .* spectrum(evalpoly.(pixels,Ref(dispersion_nm)))
            end
            write_window(pixels["fluorescence_757nm"][0]) do λ
                reflected = detected(λ -> beam(λ,column.o2,x["h2o_757"]*column.h2o),λ,x["shift_757"])
                exp.(-0.2 .+ 0.02(λ.-758.7) .- 0.03(λ.-758.7).^2) .* (reflected .+ x["sif_757"])
            end
            write_window(pixels["fluorescence_771nm"][0]) do λ
                reflected = detected(λ -> beam(λ,column.reflected_o2,column.reflected_h2o),λ,x["shift_771"])
                exp.(-0.25 .+ 0.03(λ.-770)) .* (reflected .+ x["sif_771"])
            end
            write_window(pixels["capped"][fp]) do λ
                detected(λ -> (0.8+0.01(λ-771.7))*beam(λ,x["capped_oxygen"]*column.o2,column.h2o),λ,x["capped_shift"]) .+ x["capped.sif"]
            end
        end
    end
end

@testset "The shipped OCO-2 SIF recipe returns the truth of native soundings" begin
    mktempdir() do dir
        recipe_file = cp(joinpath(SIF_EXAMPLE,"modern_sif_recipe.toml"),joinpath(dir,"modern_sif_recipe.toml"))
        write_spectra(dir,TOML.parsefile(recipe_file))
        table = TOML.parsefile(joinpath(SIF_EXAMPLE,"modern_sif_run.toml"))
        l1, met = joinpath.(dir,(table["oco"]["l1b"],table["oco"]["met"]))
        offline_met(met,offline_l1(l1);reduced=true,surface_bands=3)
        # Bands 2 and 3 keep other surface pressures, which these band-1 windows must not read.
        h5open(met,"r+") do m
            m["FootprintMeteorology_footprint_surface_pressure_met"][1,FOOTPRINT,:] = 100 .* reverse(collect(SURFACE_HPA))
            m["Meteorology_specific_humidity_profile_met"][3,FOOTPRINT,:] = fill(SURFACE_HUMIDITY,length(FRAMES))
        end
        # The run's detector selection, grid, geometry, atmosphere and precision, on the CPU's own backend and layer optics.
        merge!(table,Dict("backend"=>"cpu","layer_optics"=>"full_layers"))
        merge!(table["oco"],Dict("frames"=>collect(FRAMES),"footprints"=>[FOOTPRINT]))
        run_file = joinpath(dir,"run.toml")
        open(io -> TOML.print(io,table),run_file,"w")
        run = read_run(run_file)
        write_radiances(l1,met,run.scene.detector_pixels)
        scenes = prepare(run)
        @test [s.status for s in scenes] == fill(:ready,length(FRAMES))
        for (scene,groups) in zip(scenes,retrieve_batch(run.recipe,scenes))
            @test sort([only(g.windows) for g in groups]) == ["capped","fluorescence_757nm","fluorescence_771nm"]
            fits = [only(g.fits) for g in groups]
            @test all(f -> f.accepted && f.chi2 < MODEL_AGREEMENT_CHI2,fits)
            deviation = Dict(name=>(x-truth(scene.frame)[name])/σ for f in fits for (name,x,σ) in zip(f.names,f.state,f.posterior_sigma)
                             if haskey(truth(scene.frame),name))
            @test keys(deviation) == keys(truth(scene.frame))
            @test maximum(abs,values(deviation)) < TRUTH_TOLERANCE_SIGMA
        end
    end
end
