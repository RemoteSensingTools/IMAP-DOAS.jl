using Test, IMAPDOAS, InstrumentOperator, HDF5, TOML
const I = IMAPDOAS
const RetrievalIO = I.RetrievalIO
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

@testset "Quick K I screen in native sounding products" begin
    mktempdir() do dir
        l1, met = joinpath.(dir, ("l1b.h5", "met.h5"))
        ids = offline_l1(l1; frames=2)
        offline_met(met, ids; reduced=true)
        recipe_files(dir)
        function job(name, screen, format; overrides=nothing)
            config = Dict{String,Any}("run_version" => 1, "recipe" => "science.toml", "output" => name,
                          "detect_potassium_emission" => screen,
                          "sounding_batch_size" => 2,
                          "product" => Dict("format" => format),
                          "oco" => Dict("l1b" => l1, "met" => met, "footprints" => [1,8],
                                        "frames" => [1,2], "grid_step_nm" => 0.003,
                                        "pixel_ranges" => Dict("a" => [780,833])))
            isnothing(overrides) || (config["potassium_quick"] = overrides)
            path = joinpath(dir, name*".toml")
            open(io -> TOML.print(io,config),path,"w")
            return read_run(path)
        end
        @test_throws "must be a boolean" job("bad.nc",1,"netcdf")
        enabled = job("screen.nc",true,"netcdf")
        @test enabled.emission_screen === PotassiumResidualScreen()
        @test job("control-type.nc",false,"netcdf").emission_screen === NoEmissionScreen()
        # A rebuilt run keeps its screen and every other field, and checks and
        # normalizes like the keyword constructor: a relative output becomes absolute.
        rebuilt = I.with_fields(enabled;output="rebuild.nc")
        @test rebuilt.emission_screen === enabled.emission_screen && rebuilt.output == abspath("rebuild.nc")
        @test isabspath(rebuilt.output)
        @test all(k -> k === :output || getfield(rebuilt,k) === getfield(enabled,k),fieldnames(typeof(enabled)))
        @test_throws ArgumentError I.with_fields(enabled;colour="red")
        @test_throws ArgumentError I.with_fields(enabled;sounding_batch_size=0)
        @test_throws "precision must be" I.with_fields(enabled;precision=Float16)
        @test_throws "fire.sounding_ids" I.with_fields(enabled;fire_sounding_ids=[0])
        @test I.with_fields(enabled;fire_sounding_ids=[7,3]).fire_sounding_ids == Set{Int64}([3,7])
        # Any collection of integers is converted; a single value, a duplicate or a Bool is not accepted.
        for ids in (Set{Int32}([7,3]),(7,3),Int16[3,7],3:4:7)
            @test I.with_fields(enabled;fire_sounding_ids=ids).fire_sounding_ids == Set{Int64}([3,7])
        end
        for bad in (7,"7",[3,3],[true],[3.0])
            @test_throws "fire.sounding_ids" I.with_fields(enabled;fire_sounding_ids=bad)
        end
        # The input's pixel_ranges name window "a"; a recipe without it is rejected.
        renamed = I.with_fields(enabled.recipe;windows=map(w -> I.with_fields(w;id="renamed"),enabled.recipe.windows))
        @test_throws "names a window outside this model" I.with_fields(enabled;recipe=renamed)
        # Run parameters override single defaults, and are validated when the run is read.
        tuned = job("tuned.nc",true,"netcdf";overrides=Dict("min_snr"=>6.5,"weak_min_snr"=>3.0))
        @test tuned.emission_screen.parameters.min_snr == 6.5 && tuned.emission_screen.parameters.weak_min_snr == 3.0
        @test tuned.emission_screen.parameters.half_window_nm == I.DEFAULT_POTASSIUM_SCREEN_PARAMETERS.half_window_nm
        @test_throws "run.potassium_quick" job("bad-key.nc",true,"netcdf";overrides=Dict("snr"=>6.5))
        @test_throws "run.potassium_quick.min_snr" job("bad-value.nc",true,"netcdf";overrides=Dict("min_snr"=>-1))
        @test_throws "requires detect_potassium_emission" job("orphan.nc",false,"netcdf";overrides=Dict("min_snr"=>6.5))

        off = run_retrieval(job("control.nc",false,"netcdf"))
        on = run_retrieval(enabled)
        h5 = run_retrieval(job("screen.h5",true,"hdf5_soundings"))
        read_col(path,name) = RetrievalIO.read_variable(RetrievalIO.CDF5(),path,name)
        header = RetrievalIO.read_classic_header(on)
        @test header.attributes["schema_violation_count"] == 0
        @test header.attributes["potassium_quick_center_nm"] == 770.108
        @test header.attributes["potassium_quick_min_snr"] == 5.0
        @test header.attributes["potassium_quick_core_sensitivity_fraction"] == 0.25
        @test !haskey(RetrievalIO.read_classic_header(off).attributes,"potassium_quick_min_snr")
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
        # The selected template width is in pm, a value of the bank in the run attribute.
        width_name = "potassium_quick_lorentz_hwhm_pm"
        widths = read_col(on,width_name)
        @test RetrievalIO.classic_variable(header,width_name).attributes["units"] == "pm"
        @test all(i -> outcomes[i] == 0 ? isnan(widths[i]) : widths[i] in Float32.(header.attributes[width_name]),
                  eachindex(widths))
        h5open(h5,"r") do f
            @test all(k -> isequal(Float32(read(f["soundings/$k/potassium_quick/lorentz_hwhm_pm"])),widths[k]),
                      eachindex(widths))
            @test read(f["soundings/4/potassium_quick/status"]) == "insufficient_data"
            @test !haskey(f,"soundings/4/potassium_quick/detected")
            @test length(keys(f["soundings"])) == length(outcomes)
        end
    end
end
