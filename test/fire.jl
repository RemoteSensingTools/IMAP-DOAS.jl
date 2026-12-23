using Test, IMAPDOAS, HDF5, LinearAlgebra

@testset "Fire classification changes the fitted state and published SIF" begin
    mktempdir() do dir
        science = joinpath(dir,"science.toml")
        runfile = joinpath(dir,"run.toml")
        scene = joinpath(dir,"observations.h5")
        write(science,"""
            recipe_version=1
            [windows.red]
            range_nm=[769.96,770.26]
            emission="apparent"
            [windows.red.potassium]
            center_nm=770.11
            gaussian_hwhm_nm=0.01
            lorentz_hwhm_nm=0.0
            fire_only=true
            """)
        config = """
            run_version=1
            recipe="science.toml"
            output="product.nc"
            scene="observations.h5"
            [fire]
            sounding_ids=[301]
            """
        write(runfile,config)
        run = read_run(runfile)
        inspection = sprint(inspect,run.recipe)
        @test occursin("Linear: red.P0, red.sif\n",inspection)
        @test occursin("Confirmed fire linear: red.P0, red.potassium_area\n",inspection)
        λ = collect(769.96:0.002:770.26)
        solar = @. 1 - 0.4 * exp(-((λ-770.05)/0.02)^2)
        profile = @. sqrt(log(2)/π)/0.01 * exp(-log(2)*((λ-770.11)/0.01)^2)
        h5open(scene,"w") do f
            for (i,id) in enumerate((101,201,301,401))
                node = create_group(f,"soundings/$i")
                attributes(node)["sounding_id"] = id
                attributes(node)["is_fire"] = UInt8(i==2)
                obs = create_group(node,"windows/red")
                obs["wavelength_nm"] = λ
                obs["detector_nm"] = λ
                obs["response"] = Matrix{Float64}(I,length(λ),length(λ))
                obs["solar"] = solar
                obs["radiance"] = 0.8 .* solar .+ (i in (2,3) ? 1e-3 .* profile : 0.015)
                obs["noise_sigma"] = fill(0.001,length(λ))
            end
        end
        @test [s.is_fire for s in prepare(run)] == [false,true,true,false]
        format = IMAPDOAS.RetrievalIO.CDF5()
        product = run_retrieval(run)
        column(name) = IMAPDOAS.RetrievalIO.read_variable(format,product,name)
        @test only(IMAPDOAS.RetrievalIO.read_attributes(format,product)["fire_sounding_ids"]) == 301
        # One list can serve many orbits: the product counts its soundings here, and none at all is a warning.
        @test IMAPDOAS.RetrievalIO.read_attributes(format,product)["fire_sounding_ids_matched"] == 1
        @test_logs (:warn,r"none of the 1 fire.sounding_ids") IMAPDOAS.matched_fires(Set([999]),[101,201])
        reasons = IMAPDOAS.sif_reason_enumeration().meanings
        for (i,id) in enumerate((101,201,301,401))
            fire = i in (2,3)
            g = read_fit(format,product,i,"red")
            @test column("sounding_id")[i] == id
            @test column("is_fire")[i] == fire
            @test g.names == ["red.P0",fire ? "red.potassium_area" : "red.sif"]
            @test g.state ≈ [0.8,fire ? 1e-3 : 0.015] atol=1e-10
            @test isposdef(Symmetric(g.covariance))
            sif(key) = only(column("red__sif_"*key)[:,i])
            @test sif("requested") == 1 && sif("usable") == !fire
            @test reasons[sif("reason")+1] == (fire ? "fire" : "usable")
            @test fire ? isnan(sif("amplitude")) : sif("amplitude") ≈ 0.015
            @test fire ? isnan(sif("sigma")) : sif("sigma")^2 ≈ g.covariance[2,2]
        end
        for malformed in ("[301,301]","[true]","[-1]","[301.0]")
            write(runfile,replace(config,"[301]"=>malformed))
            @test_throws ArgumentError read_run(runfile)
        end
        h5open(scene,"r+") do f
            f["soundings/1/is_fire"] = 2
        end
        @test_throws "observations.h5, sounding 1: sounding is_fire must be 0 or 1" prepare(run)
    end
end
