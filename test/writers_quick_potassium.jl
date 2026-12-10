using Test, IMAPDOAS, InstrumentOperator, HDF5, TOML
const I = IMAPDOAS
const RetrievalIO = I.RetrievalIO
include("offline_oco.jl")

@testset "Quick K I screen in native sounding products" begin
    mktempdir() do dir
        l1, met = joinpath.(dir, ("l1b.h5", "met.h5"))
        ids = offline_l1(l1; frames=2)
        offline_met(met, ids; reduced=true)
        recipe_files(dir)
        function job(name, screen, format)
            config = Dict("run_version" => 1, "recipe" => "science.toml", "output" => name,
                          "detect_potassium_emission" => screen,
                          "sounding_batch_size" => 2,
                          "product" => Dict("format" => format),
                          "oco" => Dict("l1b" => l1, "met" => met, "footprints" => [1,8],
                                        "frames" => [1,2], "grid_step_nm" => 0.003,
                                        "pixel_ranges" => Dict("a" => [780,833])))
            path = joinpath(dir, name*".toml")
            open(io -> TOML.print(io,config),path,"w")
            return read_run(path)
        end
        @test_throws "must be a boolean" job("bad.nc",1,"netcdf")
        enabled = job("screen.nc",true,"netcdf")
        @test enabled.detect_potassium_emission
        @test I.rebuilt(enabled,(;output="rebuild.nc")).detect_potassium_emission

        off = run_retrieval(job("control.nc",false,"netcdf"))
        on = run_retrieval(enabled)
        h5 = run_retrieval(job("screen.h5",true,"hdf5_soundings"))
        read_col(path,name) = RetrievalIO.read_variable(RetrievalIO.CDF5(),path,name)
        header = RetrievalIO.read_classic_header(on)
        @test header.attributes["schema_violation_count"] == 0
        @test header.attributes["potassium_quick_center_nm"] == I.QUICK_POTASSIUM_CENTER_NM
        @test read_col(on,"row_written") == ones(UInt8,4)
        @test read_col(on,"sounding_id") == vec(ids[[1,8],:])
        @test I.quick_potassium_flag(I.quick_potassium_insufficient()) === nothing
        for key in ("sounding_id","status","is_fire","a__state","a__covariance","a__sif_amplitude")
            @test isequal(read_col(on,key),read_col(off,key))
        end
        outcomes = read_col(on,"potassium_quick_status")
        flags = read_col(on,"detect_potassium_emission")
        @test outcomes[end] == 0 && flags[end] == typemax(UInt8)
        @test all(i -> outcomes[i] == 0 ? flags[i] == typemax(UInt8) : flags[i] == UInt8(outcomes[i]>=2), eachindex(flags))
        h5open(h5,"r") do f
            @test read(f["soundings/4/potassium_quick/status"]) == "insufficient_data"
            @test !haskey(f,"soundings/4/potassium_quick/detected")
            @test length(keys(f["soundings"])) == length(outcomes)
        end
    end
end
