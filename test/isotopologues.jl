using Test, IMAPDOAS, HDF5, LinearAlgebra
using Printf: @sprintf
import AtmosphericAbsorption as AA

@testset "Gas and HITRAN isotopologue selection" begin
    co2, main, minor = Gas(:CO2), Isotopologue(:CO2,:main), Isotopologue("CO2",2)
    gas_basis = gas_id(co2)
    iso_ids = gas_id.((main,minor))
    abundances = [AA.LineLists.abundance(2,i) for i in 1:2]
    @test gas_basis == "CO2"
    @test iso_ids == ("CO2:1","CO2:2")
    @test_throws ArgumentError Gas(:ALL)
    @test_throws ArgumentError Isotopologue(:CO2,99)
    @test_throws ArgumentError Window(:co2;range_nm=(1600,1620),fixed_gases=(minor,"CO2:02"))

    mktempdir() do dir
        path = joinpath(dir,"two_isotopes.par")
        # Only the terrestrial HITRAN intensities appear in the .par file.
        line(iso, ν, intensity) = rpad(@sprintf("%2d%1d%12.6f%10.3e%10.3e%5.3f%5.3f%10.3f%4.2f%8.5f",
            2,iso,ν,intensity,1.0,0.07,0.12,100.0,0.7,0.0),160)
        write(path,join([line(1,6199.30,2.0e-22),line(2,6200.60,5.0e-23)],"\n")*"\n")
        lines = HitranLines(path;edition="synthetic")

        λ = reverse(1e7 ./ collect(6198.4:0.015:6201.5))
        p, t = [450.0,820.0], [255.0,280.0]
        dry, vmr = [4e24,8e24], [400e-6,430e-6]
        bulk = Window(:co2;range_nm=extrema(λ),fixed_gases=(co2,),path=DirectSun())
        split = Window(:co2;range_nm=extrema(λ),fixed_gases=(main,minor),path=DirectSun())
        fixed = RetrievalModel((bulk,);spectroscopy=Dict(co2=>lines))
        separate = RetrievalModel((split,);spectroscopy=Dict(main=>lines,minor=>lines))
        data = Dict{String,Any}("wavelength_nm"=>λ,"detector_nm"=>λ,
            "response"=>Matrix{Float64}(LinearAlgebra.I,length(λ),length(λ)),
            "solar"=>ones(length(λ)),"radiance"=>ones(length(λ)),
            "noise_sigma"=>fill(0.001,length(λ)),
            "pressure_hpa"=>p,"temperature_k"=>t,"incident_airmass"=>1.2,"viewing_airmass"=>0.0,
            "dry_air_column"=>dry,"prior_vmr/CO2"=>vmr,
            "prior_vmr/CO2:1"=>abundances[1].*vmr,"prior_vmr/CO2:2"=>abundances[2].*vmr)

        simulate_at_nominal(model) = simulate(prepare(model,Dict("co2"=>data)),[1.0],Float64[])
        @test simulate_at_nominal(separate) ≈ simulate_at_nominal(fixed) rtol=5e-13

        # Generate an enriched minor isotope's true spectrum from raw HITRAN
        # intensities. Retrieve its actual column alongside the unchanged major isotope.
        port = AA.HitranPort(path;edition="synthetic")
        raw_models = [AA.LineByLineModel(AA.load_lines(port;mol=:CO2,iso=i);architecture=AA.CPU()) for i in 1:2]
        enrichment = 1.8
        # Line-by-line models: no ABSCO lookup applies.
        reference_depth = optical_depth(raw_models[1],λ,p,t,dry.*vmr;absco_interpolation=nothing) +
                          optical_depth(raw_models[2],λ,p,t,enrichment.*dry.*vmr;absco_interpolation=nothing)
        data["radiance"] = vec(exp.(-1.2 .* sum(reference_depth;dims=2)))
        state = State(:minor,GasScale();species=minor,lower=0.1,upper=3.0)
        w = Window(:co2;range_nm=extrema(λ),fixed_gases=(main,),states=(:minor,),path=DirectSun())
        model = RetrievalModel((w,state);spectroscopy=Dict(main=>lines,minor=>lines))
        result = only(only(retrieve(model,prepare(model,Dict("co2"=>data)))).fits)
        @test result.status == :converged
        @test result.state ≈ [1.0,enrichment] atol=1e-8
        expected_minor_column = enrichment * abundances[2] * dot(dry,vmr)
        @test result.columns["co2.CO2:2"].vertical_column ≈ expected_minor_column rtol=1e-8

        wrong = Window(:co2;range_nm=extrema(λ),fixed_gases=(co2,),states=(:minor,),path=DirectSun())
        @test_throws "whole-molecule" RetrievalModel((wrong,state))
        @test_throws "isotopologue-specific" RetrievalModel((w,state);spectroscopy=Dict(minor=>AbscoTable(path)))
        @test_throws "isotopologue-specific" prepare(model,Dict("co2"=>data);spectroscopy=Dict(minor=>raw_models[2]))

        science = joinpath(dir,"isotope.toml")
        write(science,"""
        recipe_version = 1
        [windows.co2]
        range_nm = [$(first(λ)), $(last(λ))]
        path = "direct_sun"
        fixed_gases = [{molecule="CO2", isotope="main"}, "CO2:2"]
        [spectroscopy."CO2:1"]
        source = "hitran"
        edition = "synthetic"
        file = "two_isotopes.par"
        [spectroscopy."CO2:02"]
        source = "hitran"
        edition = "synthetic"
        file = "two_isotopes.par"
        """)
        toml_model = read_recipe(science)
        @test only(toml_model.windows).fixed_gases == collect(iso_ids)
        @test simulate_at_nominal(toml_model) ≈ simulate_at_nominal(separate) rtol=5e-13

        observations = joinpath(dir,"measurements.h5")
        h5open(observations,"w") do file
            for (name,value) in data
                file["windows/co2/$name"] = value
            end
        end
        output = run_retrieval(Run(model;scene=observations,output=joinpath(dir,"result.h5")))
        h5open(output,"r") do file
            @test read(attributes(file)["spectroscopy_CO2:2_hitran_molecule"]) == 2
            @test read(attributes(file)["spectroscopy_CO2:2_local_isotope"]) == 2
            @test read(attributes(file)["spectroscopy_CO2:2_hitran_reference_abundance"]) == abundances[2]
        end
    end
end
