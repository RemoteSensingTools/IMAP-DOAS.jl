# End to end: a native OCO run TOML with `layer_optics = "batched_layer_sums"`
# on CUDA, against the same run with host layer optics. The ABSCO table keeps
# Float64 node wavenumbers and Float32 values, so both runs bracket exactly.
using TOML, Test
import IMAPDOAS as IRun
import InstrumentOperator
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

"""Largest state difference, in posterior σ, between batched device and host layer optics."""
const BATCHED_RUN_STATE_TOLERANCE = 0.05
"""
Largest state difference, in posterior σ, between the footprint kernel and the
cuSPARSE product. Both integrate the same Float32 weights in a different order
(docs/src/performance.md), a radiance difference near 1e-7 relative. The bound
is set by where the Float32 solver stops: its cost resolves to about
sqrt(2 eps χ²), a few 1e-3 σ for this window of about fifty pixels.
"""
const FOOTPRINT_RUN_STATE_TOLERANCE = 0.01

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

"""Status, state and posterior σ of every fit of a product, by row and fit group."""
function product_fits(path)
    format = IRun.RetrievalIO.CDF5()
    rows = collect(eachindex(IRun.RetrievalIO.read_variable(format,path,"sounding_id")))
    fits = Dict{String,Any}()
    for g in IRun.text_list(product_attributes(path)["fit_groups"]), (row,fit) in zip(rows,IRun.read_fit(format,path,rows,g))
        isnothing(fit) && continue
        fits["$row/$g"] = (; fit.status, fit.state, sd=Float64.(fit.posterior_sigma))
    end
    return fits
end
product_attributes(path) = IRun.RetrievalIO.read_attributes(IRun.RetrievalIO.CDF5(),path)

@testset "Native run with batched device layer sums" begin
    mktempdir() do dir
        l1, met = joinpath(dir,"l1b.h5"), joinpath(dir,"met.h5")
        ids = offline_l1(l1;frames=2)
        offline_met(met,ids;reduced=true)
        recipe_files(dir)
        synthetic_oxygen_absco(joinpath(dir,"oxygen.absco"))
        shift_oxygen_recipe!(dir; spectroscopy=Dict("O2"=>Dict("source"=>"absco","file"=>"oxygen.absco")))
        function job(name,optics)
            config = Dict("run_version"=>1,"recipe"=>"science.toml","output"=>name*".nc","backend"=>"cuda",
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
        @test product_attributes(batched.output)["layer_optics_requested"] == "batched_layer_sums"
        @test !isempty(reference) && keys(candidate) == keys(reference)
        @test count(fit -> fit.status == "converged",values(reference)) > 0
        for (key,fit) in reference
            @test candidate[key].status == fit.status
            fit.status == "converged" || continue
            @test maximum(abs.(candidate[key].state .- fit.state) ./ fit.sd) <= BATCHED_RUN_STATE_TOLERANCE
        end
    end
end

"""Run-level product attributes that say which detector convolution was requested and which ran."""
function convolution_attributes(path)
    a = product_attributes(path)
    return (; requested=a["detector_convolution_requested"], footprint_kernel=a["detector_convolution_footprint_kernel_responses"],
            cusparse=a["detector_convolution_cusparse_responses"])
end

function check_same_fits(candidate,reference,tolerance)
    @test !isempty(reference) && keys(candidate) == keys(reference)
    @test count(fit -> fit.status == "converged",values(reference)) > 0
    for (key,fit) in reference
        @test candidate[key].status == fit.status
        fit.status == "converged" || continue
        @test maximum(abs.(candidate[key].state .- fit.state) ./ fit.sd) <= tolerance
    end
end

# End to end: the same native run with `backend = "cuda"` (cuSPARSE product)
# and `backend = "cuda_footprint"` (footprint kernel). The Float32 run must use
# the kernel for every cached response and agree with cuSPARSE; the Float64 run
# cannot use the Float32 kernel and must report that cuSPARSE ran instead.
@testset "Native run with the footprint convolution kernel" begin
    mktempdir() do dir
        l1, met = joinpath(dir,"l1b.h5"), joinpath(dir,"met.h5")
        ids = offline_l1(l1;frames=2)
        offline_met(met,ids;reduced=true)
        recipe_files(dir)
        shift_oxygen_recipe!(dir)
        footprints = collect(1:8)
        function job(name,backend,precision;batch=8)
            config = Dict("run_version"=>1,"recipe"=>"science.toml","output"=>name*".nc","backend"=>backend,
                          "precision"=>precision,"sounding_batch_size"=>batch,
                          "oco"=>Dict("l1b"=>l1,"met"=>met,"frames"=>[1,2],"footprints"=>footprints,
                                      "grid_step_nm"=>0.002,"pixel_ranges"=>Dict("a"=>[780,833])))
            path = joinpath(dir,name*".toml")
            open(io -> TOML.print(io,config;sorted=true),path,"w")
            return IRun.read_run(path)
        end
        kernel, sparse = job("kernel","cuda_footprint","Float32"), job("sparse","cuda","Float32")
        @test kernel.backend === NVIDIA(FootprintConvolution()) && sparse.backend === NVIDIA(SparseConvolution())
        candidate, reference = product_fits(IRun.run_retrieval(kernel)), product_fits(IRun.run_retrieval(sparse))
        check_same_fits(candidate,reference,FOOTPRINT_RUN_STATE_TOLERANCE)
        reference_fits32 = reference
        # One cached response per footprint of the single window; all of them ran in the kernel.
        @test convolution_attributes(kernel.output) == (; requested="footprint_kernel",footprint_kernel=length(footprints),cusparse=0)
        @test convolution_attributes(sparse.output) == (; requested="cusparse",footprint_kernel=0,cusparse=length(footprints))

        # Float64 responses select cuSPARSE by dispatch; the product says so.
        fallback, double = job("fallback","cuda_footprint","Float64"), job("double","cuda","Float64")
        candidate, reference = product_fits(IRun.run_retrieval(fallback)), product_fits(IRun.run_retrieval(double))
        check_same_fits(candidate,reference,FOOTPRINT_RUN_STATE_TOLERANCE)
        @test convolution_attributes(fallback.output) == (; requested="footprint_kernel",footprint_kernel=0,cusparse=length(footprints))

        # Fitted one at a time, each sounding uploads its own editable response,
        # which the kernel does not take: one cuSPARSE operator per fit is counted.
        single = job("single","cuda_footprint","Float32";batch=1)
        fits = product_fits(IRun.run_retrieval(single))
        @test !isempty(fits) && keys(fits) == keys(reference_fits32)
        @test convolution_attributes(single.output) == (; requested="footprint_kernel",footprint_kernel=0,cusparse=length(fits))
    end
end
