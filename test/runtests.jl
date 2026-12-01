using Test
using IMAPDOAS
using HDF5
using LinearAlgebra
using JET

include("quality.jl")
include("absorption.jl")

@testset "Scientific recipes, shared states and the public run path" begin
    mktempdir() do dir
        recipe = joinpath(dir,"science.toml")
        scene = joinpath(dir,"observations.h5")
        base = """
        recipe_version = 1
        [states.water]
        kind = "scale"
        species = "H2O"
        mean = 1.0
        sigma = 2.0
        [windows.a]
        range_nm = [760,761]
        continuum_degree = 1
        emission = "apparent"
        states = ["water"]
        """
        write(recipe,base)
        g = collect(range(760,761,length=97))
        ids = 1:4:97
        tau = @. 1.6*exp(-((g-760.49)/0.017)^2)+0.25*exp(-((g-760.7)/0.041)^2)
        sol = @. 0.9-0.33*exp(-((g-760.22)/0.02)^2)
        R = zeros(length(ids),length(g))
        for (i,k) in pairs(ids)
            ix = max(1,k-2):min(length(g),k+2)
            R[i,ix] .= 1/length(ix)
        end
        expected = R*(sol.*exp.(-2*1.16*tau).*(0.78 .+ 0.03.*(2 .* (g.-760.5)))) .+ 0.016
        h5open(scene,"w") do f
            for w in ("a","b")
                node=create_group(f,"windows/$w")
                node["wavelength_nm"]=g
                node["detector_nm"]=g[ids]
                node["response"]=R
                node["solar"]=sol
                node["pressure_hpa"]=[800.]
                node["optical_depth/H2O"]=reshape(tau,:,1)
                node["radiance"]=expected
                node["noise_sigma"]=fill(1e-4,length(expected))
            end
        end
        r=read_recipe(recipe)
        obs=only(prepare(r,scene))
        @test simulate(obs,[0.78,0.03,0.016],[1.16]) ≈ expected atol=1e-12
        @test !(R*exp.(-2*1.16*tau) ≈ exp.(-2*1.16*(R*tau)))
        fit=only(only(retrieve(r,obs)).fits)
        @test fit.status==:converged
        @test fit.state ≈ [0.78,0.03,0.016,1.16] atol=2e-5
        @test fit.residual ≈ expected-fit.modeled
        @test issymmetric(fit.covariance)
        @test abs(fit.covariance[1,3])>0
        jac = hcat(R*(sol.*exp.(-2*1.16*tau)),R*(sol.*exp.(-2*1.16*tau).*2 .* (g.-760.5)),ones(length(ids)),
                   R*((-2*tau).*sol.*exp.(-2*1.16*tau).*(0.78 .+ 0.03.*(2 .* (g.-760.5)))))
        precision = Diagonal([0.,0,0,1/4])
        cov = inv(jac'*jac/1e-8 + precision)
        @test fit.covariance ≈ cov rtol=5e-5
        extra = """
        [windows.b]
        range_nm=[760,761]
        continuum_degree=1
        emission="apparent"
        states=["water"]
        """
        write(recipe,base*extra)
        joint=read_recipe(recipe)
        joined=only(only(retrieve(joint,only(prepare(joint,scene)))).fits)
        @test size(joined.covariance)==(7,7)
        stacked = [jac[:,1:3] zeros(length(ids),3) jac[:,4]; zeros(length(ids),3) jac]
        @test joined.covariance ≈ inv(stacked'*stacked/1e-8+Diagonal([zeros(6);0.25])) rtol=5e-5
        write(recipe,base*replace(extra,"water"=>"water_b")*"""
        [states.water_b]
        kind="scale"
        species="H2O"
        mean=1
        sigma=2
        """)
        independent=read_recipe(recipe)
        @test length(retrieve(independent,only(prepare(independent,scene))))==2
        run=joinpath(dir,"run.toml")
        write(run,"run_version=1\nrecipe=\"science.toml\"\nscene=\"observations.h5\"\noutput=\"fit.h5\"\n")
        config=read_run(run)
        @test validate(config)===config
        main(["inspect",run])
        main(["run",run])
        h5open(config.output) do f
            @test read(f["soundings/1/a/1/state"])≈fit.state
        end
        @test_throws ArgumentError run_retrieval(config)
        write(recipe,base*"tyop=1\n")
        @test_throws "windows.a.tyop" read_recipe(recipe)
    end
end

@testset "Sensor and surface emission" begin
    mktempdir() do dir
        path = joinpath(dir,"water.toml")
        λ = collect(range(760,761,length=34))
        τ = @. 0.2+0.1*sin(8*(λ-760))
        tab = Dict("wavelength_nm"=>λ,"detector_nm"=>λ,"response"=>Matrix(1.0I,34,34),
                   "radiance"=>ones(34),"noise_sigma"=>ones(34),"solar"=>ones(34),
                   "pressure_hpa"=>[700.],"optical_depth/H2O"=>reshape(τ,:,1),
                   "incident_airmass"=>1.7,"viewing_airmass"=>1.3)
        for (plane,transmission) in (("surface",exp.(-1.3τ)),("apparent",ones(34)))
            write(path,"""
            recipe_version=1
            [windows.red]
            range_nm=[760,761]
            emission="$plane"
            fixed_gases=["H2O"]
            """)
            r=read_recipe(path)
            obs=prepare(r,Dict("red"=>tab))
            @test simulate(obs,[1.,0.08],Float64[]) ≈ exp.(-3τ).+0.08.*transmission
            bad=copy(tab)
            bad["radiance"]=reshape(ones(34),1,:)
            @test_throws DimensionMismatch prepare(r,Dict("red"=>bad))
        end
    end
end

const methanesat_example = joinpath(@__DIR__, "..", "examples", "methanesat")
include(joinpath(methanesat_example, "verify.jl"))
@testset "Independent MethaneSAT retrieval: $file" for file in ("run.toml", "run_aod025.toml")
    verify(read_run(joinpath(methanesat_example, file)))
end
include(joinpath(@__DIR__,"..","examples","oco2","compare_golden.jl"))
@testset "OCO-2 raw golden spectra and retrievals" begin
    ref = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    mktempdir() do dir
        run = Run(ref.recipe,ref.recipe_path,ref.scene,joinpath(dir,"sif.h5"),CPU(),Float64)
        @test OCO2GoldenCheck.compare_golden(ref.scene,run_retrieval(run)) === nothing
    end
end
