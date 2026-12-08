import JET
using Test, LinearAlgebra, IMAPDOAS, HDF5

@testset "Gas-column ratios and OCO cloud decisions" begin
    C = [1.0 0.75; 0.75 1.0]
    function product(column,reference,gradient)
        (;vertical_column=column,reference_vertical_column=reference,
          vertical_column_gradient=gradient,vertical_column_sigma=sqrt(dot(gradient,C,gradient)))
    end
    a,b = product(6.,5.,[1.,0.]),product(3.,3.,[0.,1.])
    fit(columns;status=:converged) = (;columns,covariance=C,status)
    group(w,f) = (;windows=w,fits=[f])
    joint = (group(["w","s"],fit(Dict("w.CO2"=>a,"s.CO2"=>b))),)
    independent = (group(["w"],fit(Dict("w.CO2"=>a))),group(["s"],fit(Dict("s.CO2"=>b))))
    r = ColumnRatio(:co2,:CO2,:w,:s)
    ratio = column_ratio(r,joint)
    @test ratio.value == 2
    @test ratio.sigma ≈ sqrt(2)/3
    @test ratio.status === :ok
    @test column_ratio(r,independent).sigma ≈ sqrt(5)/3
    @test IMAPDOAS.idp_cloud(merge(ratio,(;status=:fit_unavailable,numerator_status=:missing_column)),ratio,ratio).category == -127
    reference = column_ratio(ColumnRatio(:ref,:CO2,:w),joint)
    @test reference.value == 6/5
    @test reference.sigma == 1/5
    @test column_ratio(r,()).status === :fit_unavailable
    zero = (independent[1],group(["s"],fit(Dict("s.CO2"=>product(0.,3.,[0.,1.])))))
    @test column_ratio(r,zero).status === :invalid_column
    decision(o,c,h) = IMAPDOAS.idp_cloud((merge(ratio,(;value=v)) for v in (o,c,h))...).category
    @test decision(0.89,1.5,1.5)==0
    @test decision(0.9,1.021,1.0)==1
    @test decision(1.0,1.011,1.0)==2
    @test decision(1.0,1.,1.)==3
    @test decision(1.0,1.01,1.) == -2
    @test decision(1.0,1.02,1.) == 2
    @test decision(1.0,1.0,0.8) == -2
    bounded = (group(["w"],fit(Dict("w.CO2"=>product(0.,5.,[1.,0.])))),independent[2])
    @test column_ratio(r,bounded).value == 0.0
    @test IMAPDOAS.idp_cloud(merge(ratio,(;value=0.89)),column_ratio(r,zero),ratio).category == 0
    missing = column_ratio(r,())
    @test IMAPDOAS.idp_cloud(missing,missing,missing; scene_status=:solar_zenith_limit).category == -2
    @test IMAPDOAS.idp_cloud(missing,missing,missing; scene_status=:invalid_meteorology).category == -127
    @test IMAPDOAS.idp_cloud(ratio,merge(missing,(;denominator_status=:max_iterations)),missing).category == -1
    @test IMAPDOAS.idp_cloud(ratio,column_ratio(r,zero),ratio).category == -127

    run = read_run(joinpath(@__DIR__,"..","examples","spectroscopy","run.toml"))
    model = run.recipe
    config = IMAPDOAS.TOML.parse(model.snapshot.text)
    config["column_ratios"] = Dict("reference"=>Dict("species"=>"CO2","numerator"=>"co2","reference"=>true))
    model = Recipe(config;directory=dirname(run.recipe_path))
    typed = RetrievalModel((model.windows...,model.states...,ColumnRatio(:reference,Gas(:CO2),:co2));
                           spectroscopy=model.spectroscopy)
    @test sprint(inspect,typed) == sprint(inspect,model)
    mktempdir() do dir
        outfile = run_retrieval(Run(model;scene=run.scene,output=joinpath(dir,"out.h5")))
        h5open(outfile) do h
            r = "soundings/1/column_ratios/reference/"
            @test only(read(h[r*"value"])) ≈ 1.04 atol=0.01
            @test only(read(h[r*"status"])) == "ok"
            @test only(read(h[r*"sigma"])) > 0
        end
    end
    config["column_ratios"]["reference"]["species"] = "H2O"
    @test_throws ArgumentError Recipe(config;directory=dirname(run.recipe_path))
end


@testset "Column ratio diagnostics keep one host precision" begin
    ratio = ColumnRatio(:oxygen,:O2,:a)
    for T in (Float32,Float64)
        p = (;vertical_column=T(1.1),reference_vertical_column=one(T),vertical_column_sigma=T(0.03),
             vertical_column_gradient=T[1])
        fit = (;columns=Dict("a.O2"=>p),covariance=ones(T,1,1),status=:converged)
        groups = ((;windows=["a"],fits=[fit]),)
        JET.@test_opt target_modules=(IMAPDOAS,) skip_noncompileable_calls=false column_ratio(ratio,groups)
        result = @inferred column_ratio(ratio,groups)
        @test result.value === Float64(p.vertical_column)
        @test result.sigma === Float64(p.vertical_column_sigma)
        @test typeof(result) === typeof(column_ratio(ratio,()))
    end
end
