# Build the example in a new directory with native mission files supplied by the user.
import AtmosphericAbsorption as AA
using TOML: parsefile
import TOML

function stage_native(l1b, met, destination)
    all(isfile,(l1b,met)) || throw(ArgumentError("supply existing L1B and Met files"))
    ispath(destination) && throw(ArgumentError("choose a new example directory"))
    target = abspath(destination)
    mkpath(dirname(target))
    mktempdir(dirname(target)) do dir
        cp(joinpath(@__DIR__,"recipe.toml"),joinpath(dir,"recipe.toml"))
        run = parsefile(joinpath(@__DIR__,"run.toml"))
        run["oco"]["l1b"],run["oco"]["met"] = abspath(l1b),abspath(met)
        open(io -> TOML.print(io,run;sorted=true),joinpath(dir,"run.toml"),"w")
        cp(AA.fetch_toon_lines(), joinpath(dir,"solar_merged.108.gz"))
        # Windows in cm⁻¹ include ILS, Doppler and the 40 cm⁻¹ Voigt wing cutoff.
        oxygen = (12885,13030)
        swir = ((4790,4925),(6150,6285))
        for (gas,bands) in ((:O2,(oxygen,)),(:CO2,swir),(:H2O,(swir...,oxygen)))
            open(joinpath(dir,"$gas.par"),"w") do out
                for (lo,hi) in bands
                    path = AA.fetch_hitran(gas;numin=lo,numax=hi,edition="HITRAN2024")
                    # The shared AA cache may contain a wider interval than requested.
                    count = 0
                    for line in eachline(path)
                        parse(Int,line[1:2]) == AA.resolve_molecule(gas) || continue
                        lo <= parse(Float64,line[4:15]) <= hi || continue
                        println(out,line)
                        count += 1
                    end
                    count > 0 || error("no $gas lines in requested range $(lo)–$(hi) cm⁻¹")
                end
            end
        end
        mv(dir,target)
    end
    return joinpath(target,"run.toml")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("usage: stage.jl L1B MET NEW_DIRECTORY")
    println(stage_native(ARGS...))
end
