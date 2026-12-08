using IMAPDOAS, HDF5, Test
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
        run = Run(model; scene=job.scene,output=joinpath(out,"typed.h5"))
        @test isnothing(run.recipe_path)
        path = run_retrieval(run)
        h5open(path) do h
            fit = h["soundings/1/co2/1"]
            @test read(fit["state"]) == reference.state
            @test read(fit["modeled"]) == reference.modeled
            @test read(fit["covariance"]) == reference.covariance
            @test read(attributes(h)["recipe_source"]) == "programmatic"
        end
        trace = explain_prior(path,"co2_scale")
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
