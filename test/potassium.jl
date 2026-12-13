using Test, IMAPDOAS, LinearAlgebra
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

@testset "Terrestrial K I emission and reflected sunlight" begin
    λ = collect(769.94:0.001:770.27)
    ids = 5:4:length(λ)-4
    R = zeros(length(ids),length(λ))
    for (i,j) in enumerate(ids)
        R[i,j-2:j+2] .= [1,2,3,2,1] ./ 9
    end
    factor = 1.000015
    center, width = 770.108, 0.009
    # Independently normalized Gaussian (zero Lorentz width), attenuated on the upward leg.
    profile = @. sqrt(log(2)/π)/width * exp(-log(2)*((λ/factor-center)/width)^2)
    tau = 0.22
    sun, view = 2.0, 1.2
    # Photon radiance per fit radiance unit, and h, c (SI, exact) for the energy product.
    scale, h, c = 1e19, 6.62607015e-34, 299792458.0
    sunny = @. 1 - 0.4*exp(-((λ-770.03)/0.02)^2)
    # The continuum after the ILS with surface K emission; the width and screen
    # fits check a line before the ILS on the apparent plane. The extended
    # group runs the other three combinations.
    cases = [("post_ils","surface")]
    extended_tests(() -> append!(cases,[("pre_ils","apparent"),("pre_ils","surface"),("post_ils","apparent")]))
    for (placement,plane) in cases
        data = Dict{String,Any}("range_nm"=>[769.94,770.27], "continuum"=>placement,
            "emission"=>"apparent", "fixed_gases"=>["O2"], "potassium"=>Dict(
            "center_nm"=>center,"gaussian_hwhm_nm"=>width,"lorentz_hwhm_nm"=>0,"plane"=>plane))
        recipe = Recipe(Dict("recipe_version"=>1,"windows"=>Dict("red"=>data)))
        measured = R*(0.82*exp(-(sun+view)*tau).*sunny .+ 0.012 .+ 0.0008 .* profile .* (plane=="surface" ? exp(-view*tau) : 1))
        # Cancel the spacecraft factor only for the solar spectrum; K is terrestrial.
        inputs = Dict("red"=>Dict("wavelength_nm"=>λ,"detector_nm"=>λ[ids],"response"=>R,
            "solar"=>sunny,"radiance"=>measured,"noise_sigma"=>fill(1e-4,length(ids)),
            "telluric_doppler_factor"=>factor,"solar_doppler_factor"=>1/factor,
            "pressure_hpa"=>[800.0],"optical_depth/O2"=>fill(tau,length(λ),1),
            "incident_airmass"=>sun,"viewing_airmass"=>view,"radiance_scale_photons"=>scale))
        scene=prepare(recipe,inputs)
        @test simulate(scene,[0.82,0.012,0.0008],Float64[]) ≈ measured atol=3e-10
        fit=only(only(retrieve(recipe,scene)).fits)
        @test fit.names == ["red.P0","red.sif","red.potassium_area"]
        @test fit.units[end]=="radiance_nm" && fit.status==:converged
        @test fit.state ≈ [0.82,0.012,0.0008] atol=1e-9
        @test isposdef(Symmetric(fit.covariance))
        k = fit.potassium_products["red"]
        @test k.area ≈ 0.0008 atol=1e-9
        @test k.sigma == sqrt(fit.covariance[3,3])
        # Photon line area times the photon energy h c / λ at the line center.
        @test k.area_mw_m2_sr ≈ k.area*scale*h*c/(center*1e-9)
        @test k.sigma_mw_m2_sr ≈ k.sigma*scale*h*c/(center*1e-9)
    end
end

@testset "Potassium Voigt profile in inverse nanometers" begin
    k = IMAPDOAS.PotassiumLine(0.0,0.002,0.015,ApparentSIF())
    # Independent convolution of area-normalized Gaussian and Cauchy densities
    # (SciPy voigt_profile with σ = 0.002 / sqrt(2log(2)) and γ = 0.015).
    offsets = [0.0,0.003,0.015,0.04,0.09]
    expected = [20.95837859,20.19670010,10.67701408,2.62666967,0.57410711]
    @test [IMAPDOAS.potassium_basis(k,x,0.,1.) for x in offsets] ≈ expected rtol=1e-5
    @test [IMAPDOAS.potassium_basis(k,-x,0.,1.) for x in offsets] ≈ expected rtol=1e-5
end
