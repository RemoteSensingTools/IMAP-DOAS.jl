# End to end: a native OCO run TOML with `layer_optics = "batched_layer_sums"`
# on CUDA, against the same run with host layer optics. The ABSCO table keeps
# Float64 node wavenumbers and Float32 values, so both runs bracket exactly.
using HDF5, TOML, Test
import IMAPDOAS as IRun
import InstrumentOperator
include("offline_oco.jl")

"""Largest state difference, in posterior σ, between batched device and host layer optics."""
const BATCHED_RUN_STATE_TOLERANCE = 0.05

function synthetic_oxygen_absco(path)
    AA = IRun.AA
    ν = collect(12950.0:0.01:13020.0)
    pressure = [10.,200.,500.,800.,1100.]
    temperature = [t + 0.03p for t in (180.,230.,280.,330.), p in pressure]
    line = 1e7/770.10
    cube = Float32[2e-25*(0.05+p/2e4)^2/((x-line)^2+(0.05+p/2e4)^2)*(0.8+t/1000) + 1e-28
                   for x in ν, _ in 1:1, t in axes(temperature,1), p in pressure]
    lut = AA.AbscoLUT(AA.resolve_molecule("O2"),-1,ν,Float32.(pressure),Float32.(temperature),Float32[0],
                      cube;architecture=AA.CPU())
    AA.save_absco_lut(path,lut)
end

function product_fits(path)
    fits = Dict{String,Any}()
    h5open(path) do f
        for i in keys(f["soundings"]), g in keys(f["soundings/$i"])
            node = f["soundings/$i/$g"]
            node isa HDF5.Group || continue
            for j in keys(node)
                fit = node[j]
                fit isa HDF5.Group && haskey(fit,"state") || continue
                fits["$i/$g/$j"] = (; status=read(HDF5.attributes(fit)["status"]), state=read(fit["state"]),
                                     sd=sqrt.(max.(0,[read(fit["covariance"])[k,k] for k in axes(read(fit["covariance"]),1)])))
            end
        end
    end
    return fits
end

@testset "Native run with batched device layer sums" begin
    mktempdir() do dir
        l1, met = joinpath(dir,"l1b.h5"), joinpath(dir,"met.h5")
        ids = offline_l1(l1;frames=2)
        offline_met(met,ids;reduced=true)
        recipe_files(dir)
        synthetic_oxygen_absco(joinpath(dir,"oxygen.absco"))
        file = joinpath(dir,"science.toml")
        recipe = TOML.parsefile(file)
        recipe["spectroscopy"]["O2"] = Dict("source"=>"absco","file"=>"oxygen.absco")
        delete!(recipe["windows"]["a"],"fixed_gases")
        recipe["windows"]["a"]["states"] = ["shift","oxygen"]
        recipe["states"] = Dict(
            "shift"=>Dict("kind"=>"shift","lower"=>-5.0,"upper"=>5.0,"mean"=>0.0,"sigma"=>1.0),
            "oxygen"=>Dict("kind"=>"scale","species"=>"O2","mean"=>1.0,"sigma"=>1.0,"lower"=>0.1,"upper"=>3.0))
        open(io -> TOML.print(io,recipe;sorted=true),file,"w")
        function job(name,optics)
            config = Dict("run_version"=>1,"recipe"=>"science.toml","output"=>name*".h5","backend"=>"cuda",
                          "precision"=>"Float32","layer_optics"=>optics,"sounding_batch_size"=>8,
                          "float32_table_nodes"=>"error",
                          "oco"=>Dict("l1b"=>l1,"met"=>met,"frames"=>[1,2],"footprints"=>collect(1:8),
                                      "grid_step_nm"=>0.002,"pixel_ranges"=>Dict("a"=>[780,833])))
            path = joinpath(dir,name*".toml")
            open(io -> TOML.print(io,config;sorted=true),path,"w")
            return IRun.read_run(path)
        end
        batched = job("batched","batched_layer_sums")
        @test batched.layer_optics isa BatchedLayerOptics && batched.float32_table_nodes === ErrorTableNodes()
        host = job("host","full_layers")
        candidate, reference = product_fits(IRun.run_retrieval(batched)), product_fits(IRun.run_retrieval(host))
        h5open(batched.output) do f
            @test read(HDF5.attributes(f)["layer_optics_requested"]) == "batched_layer_sums"
        end
        @test !isempty(reference) && keys(candidate) == keys(reference)
        @test count(fit -> fit.status == "converged",values(reference)) > 0
        for (key,fit) in reference
            @test candidate[key].status == fit.status
            fit.status == "converged" || continue
            @test maximum(abs.(candidate[key].state .- fit.state) ./ fit.sd) <= BATCHED_RUN_STATE_TOLERANCE
        end
    end
end
