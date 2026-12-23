using IMAPDOAS, HDF5, LinearAlgebra, Test
using IMAPDOAS.RetrievalIO: CDF5, read_attributes
import OptimalEstimationRetrievals as OE
import AtmosphericAbsorption as AA

@testset "A composed model drives the same retrieval as TOML" begin
    dir = joinpath(pkgdir(IMAPDOAS),"examples","spectroscopy")
    job = read_run(joinpath(dir,"run.toml"))
    prior = GaussianPrior(PhysicalEstimate(GasReference()),0.4)
    gas = State(:co2_scale, GasScale(); species="CO2", prior)
    band = Window(:co2; range_nm=(1612.,1614.), continuum_degree=1, states=(:co2_scale,))
    lines = HitranLines(joinpath(dir,"co2_example.par"); edition="synthetic example")
    model = RetrievalModel((gas,band); spectroscopy=(CO2=lines,))
    @test model isa typeof(job.recipe)
    @test model.algorithm === job.recipe.algorithm
    @test model.windows[1].id == "co2" && only(model.states) === gas
    @test only(RetrievalModel([band,gas]).states) === gas
    reference = only(only(retrieve(job.recipe,only(prepare(job)))).fits)
    aa = AA.LineByLineModel(AA.load_lines(AA.HitranPort(lines.path;edition=lines.edition);mol=:CO2))
    in_memory = RetrievalModel((band,gas); spectroscopy=(CO2=aa,))
    with_aa = only(only(retrieve(in_memory,only(prepare(in_memory,job.scene)))).fits)
    @test with_aa.state == reference.state
    oxygen = Window(:a;range_nm=(758.,759.),fixed_gases=(:O2,))
    @test only(RetrievalModel((oxygen,)).windows).fixed_gases == ["O2"]
    mktempdir() do out
        # Spectra and the prior trace are optional product content.
        product = ColumnarOutput(CDF5(), AllSpectra(); omit=())
        run = Run(model; scene=job.scene,output=joinpath(out,"typed.nc"),product)
        @test isnothing(run.recipe_path)
        path = run_retrieval(run)
        # The product stores the state in Float64, spectra and covariance in Float32.
        fit = read_fit(CDF5(),path,1,"co2")
        @test fit.state == reference.state
        @test fit.spectra.modeled == Float32.(reference.modeled)
        @test fit.covariance == Float32.(reference.covariance)
        @test read_attributes(CDF5(),path)["recipe_source"] == "programmatic"
        trace = explain_prior(CDF5(),path,"co2_scale")
        @test trace.fitted ≈ 1.04 atol=1e-6
        @test (trace.center,trace.sigma) == (1.,0.4)
    end
    another = Window(:second;range_nm=band.range_nm,states=(:co2_scale,))
    joint = RetrievalModel((another,gas,band))
    @test map(w -> w.id,joint.windows) == ("second","co2")
    @test only(joint.states) === gas
    @test_throws "duplicate state" RetrievalModel((band,gas,gas))
    collision = Window(Symbol("second+co2"); range_nm=band.range_nm)
    @test_throws "joint window names collide" RetrievalModel((another,band,gas,collision))
    @test_throws "duplicate window" RetrievalModel((band,band,gas))
    @test_throws "declared states differ" RetrievalModel((band,))
    @test_throws "unused species" RetrievalModel((gas,band);spectroscopy=(H2O=lines,))
    @test_throws "unsupported retrieval algorithm" RetrievalModel((gas,band);algorithm=OE.LevenbergMarquardt())
    @test_throws ArgumentError RetrievalModel((gas,band,DirectSun()))
    @test_throws ArgumentError Run(model;scene=job.scene,output="x",precision=Float16)
end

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
                node["incident_airmass"], node["viewing_airmass"] = 1., 1.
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
        write(recipe,base*replace(extra,"water"=>"a.P0")*"""
        [states."a.P0"]
        kind="scale"
        species="H2O"
        mean=1
        sigma=2
        """)
        independent=read_recipe(recipe)
        @test length(retrieve(independent,only(prepare(independent,scene))))==2
        run=joinpath(dir,"run.toml")
        write(run,"run_version=1\nrecipe=\"science.toml\"\nscene=\"observations.h5\"\noutput=\"fit.nc\"\n[product]\nomit=[]\n")
        config=read_run(run)
        @test validate(config)===config
        main(["inspect",run])
        main(["run",run])
        @test read_fit(CDF5(),config.output,1,"a").state≈fit.state
        # `validate` refuses what a run would: here a second product of the same name.
        @test_throws "output already exists" validate(config)
        # An error names the file it is in, the key and the value.
        @test_throws "missing input files of the run: scene = $(joinpath(dir,"none.h5"))" validate(
            IMAPDOAS.with_fields(config;scene=joinpath(dir,"none.h5"),output=joinpath(dir,"new.nc")))
        write(run,"run_version=1\nrecipe=\"science.toml\"\nscene=\"observations.h5\"\noutput=\"fit.nc\"\nbackned=\"cpu\"\n")
        @test_throws "$run: unknown field run.backned; the closest valid names are backend" read_run(run)
        write(recipe,replace(base*extra,"[states.water]"=>"[states.water]\nlower=\"0.5\""))
        @test_throws "$recipe: states.water.lower must be a real number, got \"0.5\"" read_recipe(recipe)
        @test explain_prior(CDF5(),config.output,"a.P0").window == "b"
        @test_throws ArgumentError run_retrieval(config)
        write(recipe,base*"tyop=1\n")
        @test_throws "windows.a.tyop" read_recipe(recipe)
    end
end

# The radiance model has the window and state types of the joint recipe
# above, so it reuses that compiled retrieval.
@testset "Intercompare the same physical samples in different window and fit coordinates" begin
    λ = collect(range(759,760; length=21))
    τ = @. 0.15exp(-((λ-759.58)/0.08)^2)
    gas = ColumnScale(:o2,:O2;prior=GaussianPrior(1.,0.3))
    w(id;kw...) = Window(id;range_nm=extrema(λ),states=(gas,),kw...)
    a,b = w(:a;emission=ApparentSIF()),w(:b;emission=ApparentSIF())
    radiance = RetrievalModel((a,b,gas))
    mixed = RetrievalModel((b,w(:a;fit_space=LogRadianceSpace()),gas))
    data = Dict("wavelength_nm"=>λ,"detector_nm"=>λ,"solar"=>ones(21),
        "response"=>Matrix{Float64}(I,21,21),"radiance"=>1.2 .* exp.(-2τ),
        "noise_sigma"=>fill(0.002,21),"pressure_hpa"=>[500.],"optical_depth/O2"=>reshape(τ,:,1),
        "incident_airmass"=>[1.],"viewing_airmass"=>[1.])
    noisy = deepcopy(data)
    noisy["radiance"][3] = -0.1   # finite in radiance space, excluded from log space
    noisy["noise_sigma"][3] = 10
    observations = Dict("a"=>noisy,"b"=>data)
    compare = compare_models((radiance=radiance,mixed=mixed),observations)
    @test isconcretetype(eltype(compare.summary))
    @test [r.channels for r in compare.summary] == [42,41]
    @test all(r -> r.common_channels==41 && r.status==:converged,compare.summary)
    @test occursin("common RMS/σ",sprint(show,MIME"text/plain"(),compare))
    @test only(compare.fits.mixed).windows == ["b","a"]
    for (variant,excluded) in ((:radiance,3),(:mixed,24))
        residual = only(only(compare.fits[variant]).fits).residual
        expected = sqrt(sum(abs2,residual[setdiff(1:42,(excluded,))] ./ 0.002)/41)
        row = only(filter(r -> r.model==variant,compare.summary))
        @test row.common_rms_sigma ≈ expected
    end
    narrower = Window(:a;range_nm=(759.2,760),states=(gas,),emission=ApparentSIF())
    @test_throws "unmatched detector samples" compare_models((full=radiance,narrow=RetrievalModel((narrower,b,gas))),observations)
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
