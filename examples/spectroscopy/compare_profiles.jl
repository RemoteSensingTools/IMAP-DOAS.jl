# julia --project=. examples/spectroscopy/compare_profiles.jl
using IMAPDOAS, Printf

function compare_profiles()
    gas = Gas(:CO2)
    levels = PressureLayers([0.,500.,1100.])
    S = [0.16 0.10; 0.10 0.16]   # covariance of fractional VMR perturbations
    layer = GasProfile(:co2,gas,levels;prior=ProfilePrior(ones(2),S))
    mode = eigenprofile(:co2,gas,levels,S;nmodes=1)
    column = ColumnScale(:co2,gas;prior=GaussianPrior(1.,sqrt(0.13)))
    spectroscopy = Dict(gas=>HitranLines(joinpath(@__DIR__,"co2_example.par");edition="synthetic example"))
    function model(profile)
        window = Window(:co2;range_nm=(1612.,1614.),states=(profile,),polynomial=Polynomial(Legendre(),1))
        RetrievalModel((window,profile);spectroscopy)
    end
    models = (column=model(column),layers=model(layer),eof=model(mode))
    comparison = only(compare_models(models,joinpath(@__DIR__,"two_layers.h5")))
    println("model     channels   total DOFS   RMS/noise    XCO₂ (ppm)    σ (ppm)")
    for row in comparison.summary
        result = only(only(comparison.fits[row.model]).fits)
        co2 = result.columns["co2.CO2"]
        @printf("%-8s  %6d    %8.3f   %9.5f    %10.4f    %7.4f\n",
            row.model,row.common_channels,row.dof,row.common_rms_sigma,1e6co2.dry_mole_fraction,1e6co2.sigma)
    end
    return comparison
end
if abspath(PROGRAM_FILE) == @__FILE__
    compare_profiles()
end
