using IMAPDOAS
using HDF5: attributes, create_group, h5open
using LinearAlgebra: I
using SHA: sha256
using Test
using TOML

struct TestCalibrationPrior
    offset_pm::Float64
end

IMAPDOAS.parse_provider(::Val{:test_calibration}, table) = TestCalibrationPrior(table["offset_pm"])
function IMAPDOAS.estimate(source::PhysicalEstimate{TestCalibrationPrior}, state::State, context::PreparedPriorContext)
    @assert state.kind isa Shift
    return (; value=source.provider.offset_pm + context.footprint, units="pm", uncertainty=0.4,
        origin=(; source="calibration",field="offset_pm"))
end

struct TestFileCalibrationPrior
    file::String
    digest::String
    offset_pm::Float64
end

struct TestPriorResult{R}
    result::R
end
IMAPDOAS.estimate(source::PhysicalEstimate{<:TestPriorResult}, ::State, ::Nothing) = source.provider.result

function IMAPDOAS.parse_provider(::Val{:test_file_calibration}, table, directory)
    path = normpath(joinpath(directory,table["file"]))
    bytes = read(path)
    digest = bytes2hex(sha256(bytes))
    return TestFileCalibrationPrior(path,digest,parse(Float64,strip(String(bytes))))
end
IMAPDOAS.provider_provenance(provider::TestFileCalibrationPrior) =
    Dict("file"=>provider.file,"sha256"=>provider.digest,"offset_pm"=>provider.offset_pm)

function IMAPDOAS.estimate(source::PhysicalEstimate{TestFileCalibrationPrior}, state::State,
                          context::PreparedPriorContext)
    p = source.provider
    return (; value=p.offset_pm,units="pm",uncertainty=0.2,
        origin=(; source="calibration_file",field=basename(p.file)))
end

@testset "Typed retrieval-state sources and prior laws" begin
    specified(value) = Dict("source"=>"specified","value"=>value)
    stored(path; unit="pm") = Dict("source"=>"scene_field","path"=>path,"unit"=>unit)
    physical(provider) = Dict("source"=>"physical_estimate","provider"=>provider)
    function recipe_for(state; spectroscopy=Dict())
        Recipe(Dict("recipe_version"=>1, "spectroscopy"=>spectroscopy,
                    "windows"=>Dict("band"=>Dict("range_nm"=>[758.,759.],"states"=>["target"])),
                    "states"=>Dict("target"=>state)))
    end
    function scene_prior(recipe, scene; footprint=2)
        state = only(only(prepare(recipe,Dict("band"=>scene);footprint).groups))
        return state.priors["target"]
    end
    λ = collect(range(758,759;length=15))
    n = length(λ)
    samples = Dict{String,Any}("wavelength_nm"=>λ,"detector_nm"=>λ,"solar"=>ones(n),
        "response"=>Matrix(1.0I,n,n),"radiance"=>ones(n),"noise_sigma"=>fill(0.01,n),"incident_airmass"=>1.0,"viewing_airmass"=>1.0,
        "prior_mean/target"=>-2.0,"prior_sigma/target"=>3.0,"prior_upper/target"=>8.0)
    # Datasets of their own names, read by the recipe whose prior names them.
    calibrated = merge(samples,Dict("calibrated_shift"=>2.0,"calibration_error"=>0.5))
    shift = Dict{String,Any}("kind"=>"shift","lower"=>-10.0,"upper"=>10.0)

    legacy = recipe_for(merge(shift,Dict("mean"=>1.0,"sigma"=>Inf,"walk_sigma"=>0.2,"accept_chi2"=>5.0)))
    s = only(legacy.states)
    @test s.legacy_prior && s.mean == 1.0 && s.sigma == Inf
    @test s.prior isa Uninformative && s.sequence isa PreviousAccepted
    @test s.walk_sigma == 0.2 && s.accept_chi2 == 5.0
    # Without a walk nothing would read `accept_chi2`.
    @test_throws "states.target.accept_chi2 decides which fits a walking prior" recipe_for(merge(shift,Dict("mean"=>1.0,"sigma"=>1.0,"accept_chi2"=>5.0)))
    old = State{Shift}("target",Shift(),"","pm",(0.0,Inf),1.0,Inf,-10.0,10.0,0.05,0.2,5.0)
    @test old.mean == s.mean && old.sigma == s.sigma && old.walk_sigma == s.walk_sigma
    p = scene_prior(legacy,samples)
    @test (p.mean,p.sigma,p.upper) == (-2.0,3.0,8.0)
    @test (p.mean_source,p.sigma_source) == ("scene_field:prior_mean/target","scene_field:prior_sigma/target")

    flat = recipe_for(merge(shift,Dict("prior"=>Dict("kind"=>"uninformative","initial"=>2.5,"reason"=>"calibrated start"))))
    @test only(flat.states).prior.reason == "calibrated start"
    p = scene_prior(flat,samples)
    @test (p.mean,p.sigma,p.upper,p.mean_source,p.sigma_source) == (2.5,Inf,8.0,"specified","no_penalty")
    @test scene_prior(recipe_for(merge(shift,Dict("lower"=>1.0,"prior"=>Dict("kind"=>"uninformative")))),samples).mean == 1.0

    gaussian = Dict("kind"=>"gaussian","center"=>stored("calibrated_shift"),
                    "uncertainty"=>stored("calibration_error"))
    gaussian_recipe = recipe_for(merge(shift,Dict("prior"=>gaussian)))
    p = scene_prior(gaussian_recipe,calibrated)
    @test (p.mean,p.sigma) == (2.0,0.5)
    @test (p.mean_source,p.sigma_source) == ("scene_field:calibrated_shift","scene_field:calibration_error")
    mktempdir() do directory
        path = joinpath(directory,"scene.h5")
        h5open(path,"w") do file
            window = create_group(file,"windows/band")
            for (name,value) in calibrated
                if !occursin('/',name)
                    window[name] = value
                end
            end
            attributes(window["calibrated_shift"])["units"] = "nm"
        end
        @test_throws "scene field calibrated_shift has units" prepare(gaussian_recipe,path)
    end
    @test_throws "state target prior center: missing scene field wrong" scene_prior(
        recipe_for(merge(shift,Dict("prior"=>merge(gaussian,Dict("center"=>stored("wrong")))))),samples)
    @test_throws "expected units pm" recipe_for(merge(shift,Dict("prior"=>merge(gaussian,Dict("center"=>stored("wrong";unit="nm"))))))
    @test_throws "requires an uncertainty source" recipe_for(merge(shift,Dict("prior"=>Dict("kind"=>"gaussian","center"=>specified(1.0)))))
    @test_throws "cannot combine prior" recipe_for(merge(shift,Dict("prior"=>gaussian,"mean"=>0.0)))
    @test_throws "cannot combine sequence" recipe_for(merge(shift,Dict("prior"=>gaussian,"walk_sigma"=>0.2,"sequence"=>Dict("kind"=>"independent"))))

    custom = merge(physical("test_calibration"),Dict("offset_pm"=>-1.0))
    custom_recipe = recipe_for(merge(shift,Dict("prior"=>Dict("kind"=>"gaussian","center"=>custom))))
    p = scene_prior(custom_recipe,samples;footprint=4)
    @test (p.mean,p.sigma,p.mean_source,p.sigma_source) == (3.0,0.4,"calibration:offset_pm","calibration:offset_pm")
    @test only(custom_recipe.states).prior.center isa PhysicalEstimate{TestCalibrationPrior}
    function resolve_fixture(result)
        source = PhysicalEstimate(TestPriorResult(result))
        IMAPDOAS.state_estimate(source,only(custom_recipe.states),nothing,"center")
    end
    @test_throws "state target prior center: provider must return value, units and origin" resolve_fixture((;value=1.))
    @test_throws "state target prior center: provider must return a nonempty origin" resolve_fixture((;value=1.,units="pm",origin=" "))
    @test_throws "state target prior center: provider must return a nonempty origin" resolve_fixture((;value=1.,units="pm",origin=(;field="fixture")))
    law = GaussianPrior(PhysicalEstimate(TestCalibrationPrior(-1.0)))
    @test State("target",Shift(),"","pm",(0.0,Inf),law,Independent(),-10.0,10.0,0.05).prior === law

    mktempdir() do directory
        calibration = joinpath(mkdir(joinpath(directory,"cal")),"offset.txt")
        input = "1.25\n"
        write(calibration,input)
        center = merge(physical("test_file_calibration"),Dict("file"=>"cal/offset.txt"))
        state = merge(shift,Dict("prior"=>Dict("kind"=>"gaussian","center"=>center)))
        table = Dict("recipe_version"=>1,"states"=>Dict("target"=>state),
                     "windows"=>Dict("band"=>Dict("range_nm"=>[758.,759.],"states"=>["target"])))
        recipe_file = joinpath(directory,"science.toml")
        open(io -> TOML.print(io,table),recipe_file,"w")
        r = read_recipe(recipe_file)
        provider = only(r.states).prior.center.provider
        evidence = provider_provenance(provider)
        @test TOML.parse(sprint(io -> TOML.print(io,evidence))) ==
              Dict("file"=>calibration,"sha256"=>bytes2hex(sha256(input)),"offset_pm"=>1.25)
        @test isempty(provider_provenance(TestCalibrationPrior(1.0)))
        write(calibration,"3.5\n")
        p = scene_prior(r,samples)
        @test (p.mean,p.sigma,p.mean_source) == (1.25,0.2,"calibration_file:offset.txt")
    end

    gas = Dict("kind"=>"log_scale","species"=>"H2O","pressure_hpa"=>[600.,1000.],
               "prior"=>Dict("kind"=>"gaussian","center"=>physical("gas_reference"),"uncertainty"=>specified(0.83255)))
    gas_data = merge(samples,Dict("pressure_hpa"=>[800.0,400.0],"optical_depth/H2O"=>fill(0.2,n,2)))
    p = scene_prior(recipe_for(gas),gas_data)
    @test (p.mean,p.sigma,p.mean_source) == (0.0,0.83255,"gas_reference:optical_depth/H2O")
    anchored = merge(gas_data,Dict("h2o_anchor_kg_m2"=>6.0))
    @test scene_prior(recipe_for(gas),anchored).mean_source == "gas_reference:optical_depth/H2O"
    full_gas = merge(gas,Dict("pressure_hpa"=>[0.,1000.]))
    @test scene_prior(recipe_for(full_gas),anchored).mean_source == "gas_reference:h2o_anchor_kg_m2"
    @test_throws "selected pressure group" scene_prior(recipe_for(gas),
        merge(gas_data,Dict("optical_depth/H2O"=>hcat(zeros(n),ones(n)))))
    vmr = merge(gas_data,Dict("dry_air_column"=>[1e24,2e24],"prior_vmr/H2O"=>[0.02,0.01],
                             "cross_section_cm2/H2O"=>fill(1e-25,n,2)))
    gas_recipe = recipe_for(merge(gas,Dict("kind"=>"scale"));
                            spectroscopy=Dict("H2O"=>Dict("source"=>"cross_section")))
    @test scene_prior(gas_recipe,vmr).mean == 1.0
    @test scene_prior(gas_recipe,vmr).mean_source == "gas_reference:prior_vmr/H2O"
    no_width = merge(gas,Dict("prior"=>Dict("kind"=>"gaussian","center"=>physical("gas_reference"))))
    @test_throws "requires an uncertainty in 1" scene_prior(recipe_for(no_width),gas_data)
    @test_throws "gas_reference requires a scale or log_scale state" scene_prior(
        recipe_for(merge(shift,Dict("prior"=>gas["prior"]))),samples)
end
