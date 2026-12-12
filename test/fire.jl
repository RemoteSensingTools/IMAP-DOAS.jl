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
            output="product.h5"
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
        h5open(run_retrieval(run)) do f
            @test read(attributes(f)["fire_sounding_ids"]) == [301]
            for (i,id) in enumerate((101,201,301,401))
                fire = i in (2,3)
                node = f["soundings/$i"]
                g = node["red/1"]
                @test read(attributes(node)["sounding_id"]) == id
                @test read(attributes(node)["is_fire"]) == read(attributes(g)["is_fire"]) == fire
                @test read(g["names"]) == ["red.P0",fire ? "red.potassium_area" : "red.sif"]
                @test read(g["state"]) ≈ [0.8,fire ? 1e-3 : 0.015] atol=1e-10
                @test isposdef(Symmetric(read(g["covariance"])))
                p = g["sif_products/red"]
                @test read(p["requested"]) == 1 && read(p["usable"]) == !fire
                @test read(p["reason"]) == (fire ? "fire" : "usable")
                @test fire ? isnan(read(p["amplitude"])) : read(p["amplitude"]) ≈ 0.015
                @test fire ? isnan(read(p["sigma"])) : read(p["sigma"])^2 ≈ read(g["covariance"])[2,2]
            end
        end
        for malformed in ("[301,301]","[true]","[-1]","[301.0]")
            write(runfile,replace(config,"[301]"=>malformed))
            @test_throws ArgumentError read_run(runfile)
        end
        h5open(scene,"r+") do f
            f["soundings/1/is_fire"] = 2
        end
        @test_throws "is_fire must be 0 or 1" prepare(run)
    end
end

@testset "Adjacent shift priors reset on a fire transition" begin
    base = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    frames = prepare(base.recipe,base.scene;fire_sounding_ids=Set([2025071511271974]))
    results = retrieve_batch(base.recipe,frames[1:4])
    @test [s.is_fire for s in frames[1:4]] == [false,true,false,false]
    for (i,grouped) in enumerate(results), group in grouped
        fit = only(group.fits)
        @test fit.used_previous == (i==4)
        @test only(fit.sif_products).requested
        @test only(fit.sif_products).usable == (i!=2)
    end
end
