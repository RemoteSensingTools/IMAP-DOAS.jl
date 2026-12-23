using Test
using IMAPDOAS
using TOML
using IMAPDOAS: h5open, attributes
using SHA: sha256

struct FixedNativeGasTestProvider{R}
    result::R
end

IMAPDOAS.estimate(source::PhysicalEstimate{<:FixedNativeGasTestProvider}, ::GasVMR,
                  ::IMAPDOAS.GasProfileContext) = source.provider.result

struct TestNativeVMRFile
    path::String
    digest::String
    value::Float64
end

function IMAPDOAS.parse_provider(::Val{:test_vmr_file}, table, directory::AbstractString)
    path = normpath(joinpath(directory,table["file"]))
    bytes = read(path)
    digest = bytes2hex(sha256(bytes))
    return TestNativeVMRFile(path,digest,parse(Float64,strip(String(bytes))))
end

IMAPDOAS.provider_provenance(provider::TestNativeVMRFile) =
    Dict("path"=>provider.path,"sha256"=>provider.digest)

function IMAPDOAS.estimate(source::PhysicalEstimate{TestNativeVMRFile}, ::GasVMR,
                          context::GasProfileContext)
    p = source.provider
    return (; value=fill(p.value,length(context.specific_humidity)),units="1",
        origin=(; source=:calibration,field=basename(p.path),transformation="uniform dry VMR"))
end

@testset "Fixed physical inputs" begin
    context = IMAPDOAS.OCOGeometryContext(6123., 9100.)
    source = IMAPDOAS.NATIVE_GEOMETRY_INPUT
    earth = SpacecraftLOSVelocity()
    solar = SolarRelativeVelocity()
    spacecraft = estimate(source,earth,context)
    sun = estimate(source,solar,context)
    @test (spacecraft.value,sun.value) == (6123.0,9100.0)
    @test spacecraft.units == sun.units == "m/s"
    @test isnothing(spacecraft.uncertainty) && isnothing(sun.uncertainty)
    @test endswith(spacecraft.origin,"sounding_relative_velocity")
    @test endswith(sun.origin,"sounding_solar_relative_velocity")
    earth_factor = 1 - 6123/299792458
    solar_factor = 1 + 9100/299792458
    @test IMAPDOAS.doppler_factor(earth,spacecraft.value) == earth_factor
    @test IMAPDOAS.doppler_factor(solar,sun.value) == solar_factor

    prepared = Dict("spacecraft_los_velocity_m_s"=>[6123.,-500.], "solar_relative_velocity_m_s"=>9100.0)
    tel, total = IMAPDOAS.prepared_doppler_factors(prepared,2)
    @test tel == [earth_factor,1+500/299792458]
    @test total == tel .* solar_factor
    legacy = Dict("telluric_doppler_factor"=>tel, "solar_doppler_factor"=>solar_factor)
    @test IMAPDOAS.prepared_doppler_factors(legacy,2) == (tel,total)
    @test IMAPDOAS.prepared_doppler_factors(Dict(),2) == (ones(2),ones(2))
    @test_throws ArgumentError IMAPDOAS.prepared_doppler_factors(merge(prepared,legacy),2)

    humidity = [0.,0.01,0.025]
    gas_context = IMAPDOAS.GasProfileContext(humidity)
    h2o = GasVMR("H2O")
    water = estimate(FixedInput(PhysicalEstimate(OCOMeteorology())),h2o,gas_context)
    @test water.value ≈ (humidity ./ 0.01801528) ./ ((1 .- humidity) ./ 0.0289647)
    @test water.units == "1" && isnothing(water.uncertainty)
    @test startswith(water.origin,"oco_met:")
    layer_window = IMAPDOAS.PreparedPhysicalContext(Dict("prior_vmr/H2O"=>water.value))
    @test estimate(FixedInput(SceneField("prior_vmr/H2O")),h2o,layer_window).value == water.value
    @test_throws ArgumentError estimate(SceneField("missing"),h2o,layer_window)
    @test_throws ArgumentError estimate(SceneField("prior_vmr/H2O";unit="m/s"),h2o,layer_window)
    @test_throws ArgumentError estimate(Specified(0.2095;unit="ppm"),GasVMR("O2"),gas_context)
    mktempdir() do dir
        h5open(joinpath(dir,"window.h5"),"w") do file
            file["prior_vmr/H2O"] = water.value
            attrs = attributes(file["prior_vmr/H2O"])
            attrs["units"] = "ppm"
            @test_throws ArgumentError IMAPDOAS.prepared_vmr(file,"H2O")
        end
    end

    parse_input(gas,entry) = IMAPDOAS.parse_native_gas_input(gas,entry)
    co2 = GasVMR("CO2")
    scalar = parse_input("CO2",0.000420)
    explicit = parse_input("CO2",Dict("source"=>"constant","value"=>0.000420,"unit"=>"1"))
    met = parse_input("H2O",Dict("source"=>"physical_estimate"))
    @test scalar == 0.000420
    @test met.source isa PhysicalEstimate{OCOMeteorology}
    @test estimate(explicit,co2,gas_context).value == fill(scalar,3)
    @test_throws ArgumentError parse_input("H2O",0.01)
    @test_throws ArgumentError parse_input("CO2",Dict("source"=>"physical_estimate"))
    @test_throws ArgumentError parse_input("CO2",Dict("source"=>"specified","value"=>-0.1))
    @test_throws ArgumentError parse_input("CO2",Dict("source"=>"specified","value"=>0.1,"unit"=>"ppm"))
    @test_throws ArgumentError parse_input("CO2",true)
    @test_throws ArgumentError IMAPDOAS.native_gas_input(Dict(),co2)
    oxygen = GasVMR("O2")
    default_oxygen = IMAPDOAS.native_gas_input(Dict(),oxygen)
    @test estimate(default_oxygen,oxygen,gas_context).value == fill(0.2095,3)
    @test IMAPDOAS.native_gas_setting(default_oxygen) == 0.2095

    # An existing Dict{String,Float64} remains valid in the programmatic constructor.
    input = IMAPDOAS.OCOInput("a","b",nothing,nothing,0.001,Dict{String,UnitRange{Int}}(),Dict("CO2"=>scalar))
    @test input.gas_vmr["CO2"] == scalar
    input32 = IMAPDOAS.OCOInput("a","b",nothing,nothing,0.001,Dict{String,UnitRange{Int}}(),Dict("CO2"=>Float32(scalar)))
    @test input32.gas_vmr["CO2"] === Float64(Float32(scalar))
    sources = IMAPDOAS.native_fixed_inputs(input.gas_vmr)
    serialized = TOML.parse(sprint(io -> TOML.print(io,sources)))
    @test serialized["gas_vmr"]["CO2"]["origin"] == "specified"
    @test startswith(serialized["gas_vmr"]["O2"]["origin"],"native_default:")
    @test startswith(serialized["gas_vmr"]["H2O"]["origin"],"oco_met:")
    @test serialized["velocities"]["solar_relative_velocity"]["doppler_factor"] == "1 + v/c"
end

@testset "Native gas provider output validation" begin
    context = IMAPDOAS.GasProfileContext([0.0,0.01,0.025])
    co2 = GasVMR("CO2")
    function evaluate(values; units="1", origin="fixture:CO2")
        input = FixedInput(PhysicalEstimate(FixedNativeGasTestProvider((;value=values,units,origin))))
        binding = IMAPDOAS.native_gas_input(Dict("CO2"=>input),co2)
        return IMAPDOAS.native_gas_estimate(binding,co2,context)
    end
    profile = [0.0,0.00039,0.00042]
    @test evaluate(profile).value == profile
    @test_throws "must return units 1" evaluate(profile; units="ppm")
    @test_throws DimensionMismatch evaluate(profile[1:2])
    @test_throws DimensionMismatch evaluate(reshape(profile,:,1))
    @test_throws ArgumentError evaluate([0.0,0.00039,NaN])
    @test_throws ArgumentError evaluate([0.0,0.00039,Inf])
    @test_throws ArgumentError evaluate([0.0,0.00039,-0.0001])
    @test_throws ArgumentError evaluate([0.0,0.00039,1.0001])
    @test_throws ArgumentError evaluate([false,true,false])
    @test_throws "nonempty origin" evaluate(profile; origin=" ")
    @test_throws "origin record with a source" evaluate(profile; origin=(;field="CO2"))
    @test evaluate(profile;origin=(;source=:fixture,field="CO2")).origin.source === :fixture

    wet = IMAPDOAS.GasProfileContext([0.9])
    water = IMAPDOAS.native_gas_estimate(IMAPDOAS.NATIVE_WATER_INPUT,GasVMR("H2O"),wet)
    @test isfinite(only(water.value)) && only(water.value) > 1
    reduced = GasProfileContext([0.01],"Meteorology_specific_humidity_profile_met")
    @test occursin("oco_met:Meteorology_specific_humidity_profile_met",estimate(IMAPDOAS.NATIVE_WATER_INPUT,GasVMR("H2O"),reduced).origin)

    mktempdir() do directory
        science = joinpath(mkdir(joinpath(directory,"science")),"recipe.toml")
        write(science,"""
        recipe_version = 1
        [windows.band]
        range_nm = [758.0, 759.0]
        fixed_gases = ["CO2"]
        """)
        file = joinpath(mkdir(joinpath(directory,"cal")),"co2.txt")
        data = "0.000419\n"
        write(file,data)
        run = joinpath(directory,"run.toml")
        write(run,"""
        run_version = 1
        recipe = "science/recipe.toml"
        output = "fit.nc"
        [oco]
        l1b = "l1b.h5"
        met = "met.nc4"
        [oco.gas_vmr.CO2]
        source = "physical_estimate"
        provider = "test_vmr_file"
        file = "cal/co2.txt"
        """)
        input = read_run(run).scene.gas_vmr["CO2"]
        result = IMAPDOAS.native_gas_estimate(input,co2,context)
        @test result.value == fill(0.000419,3)
        @test IMAPDOAS.prior_origin(result.origin) == "calibration:co2.txt (uniform dry VMR)"
        setting = IMAPDOAS.native_gas_setting(input)
        @test setting["provenance"] == Dict("path"=>file,"sha256"=>bytes2hex(sha256(data)))
    end
end

@testset "Pressure table gas profile" begin
    mktempdir() do dir
        filename = "profile.dat"
        file = joinpath(dir,filename)
        data = "; descending Pa and dry ppm\n1 80000 420\n\n2 20000 410 # node\n3 10000 390\n"
        write(file,data)
        digest = bytes2hex(sha256(data))
        table = Dict("source"=>"physical_estimate","provider"=>"pressure_table_vmr","file"=>filename,
                     "pressure_unit"=>"Pa","vmr_unit"=>"ppm","pressure_column"=>2,"vmr_column"=>3,"sha256"=>digest)
        input = IMAPDOAS.parse_native_gas_input("CO2",table,dir)
        @test input.source isa PhysicalEstimate{PressureTableVMR}
        pressure = [1.,100.,prevfloat(200.),200.,400.,800.,900.]
        context = GasProfileContext(zeros(length(pressure));pressure_hpa=pressure)
        result = IMAPDOAS.native_gas_estimate(input,GasVMR("CO2"),context)
        @test result.value == 1e-6 .* [390,390,390,410,410,420,420]
        @test result.units == "1" && isnothing(result.uncertainty)
        @test estimate(input,GasVMR("N2O"),context).value == result.value
        @test_throws ArgumentError estimate(input,GasVMR("CO2"),GasProfileContext(zeros(length(pressure))))
        setting = IMAPDOAS.native_gas_setting(input)
        @test setting["provider"] == "pressure_table_vmr"
        @test setting["provenance"]["path"] == file
        @test setting["provenance"]["sha256"] == digest
        @test setting["provenance"]["pressure_sampling"] == "lower_node_with_endpoint_hold"
        @test_throws "SHA-256 mismatch" IMAPDOAS.parse_native_gas_input("CO2",merge(table,Dict("sha256"=>"different")),dir)
        @test_throws ArgumentError IMAPDOAS.parse_native_gas_input("H2O",table,dir)
        write(file,"100 0.1\n100 0.2\n")
        @test_throws "strictly monotone" PressureTableVMR(file;pressure_unit="hPa",vmr_unit="1")
    end
end
