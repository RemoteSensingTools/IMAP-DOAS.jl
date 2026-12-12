using Test, IMAPDOAS, LinearAlgebra

@testset "Direct sunlight on a wavenumber-defined window" begin
    window = Dict("range_cm1"=>[6199.9, 6201.1], "path"=>"direct_sun", "fixed_gases"=>["CO2"])
    config = Dict("recipe_version"=>1, "windows"=>Dict("fts"=>window))
    recipe = Recipe(config)
    ν = collect(6200.0:0.01:6201.0)
    λ = reverse(1e7 ./ ν)
    τν = hcat(0.2 .* exp.(-((ν .- 6200.4) ./ 0.1).^2), 0.3 .* exp.(-((ν .- 6200.6) ./ 0.2).^2))
    τ = reverse(τν; dims=1)
    n = length(λ)
    obs = Dict{String,Any}("wavelength_nm"=>λ, "detector_nm"=>λ, "solar"=>ones(n),
        "response"=>Matrix(1.0I,n,n), "pressure_hpa"=>[850.,400.], "optical_depth/CO2"=>τ,
        "radiance"=>ones(n), "noise_sigma"=>fill(0.001,n))
    predict() = simulate(prepare(recipe,Dict("fts"=>obs)), [1.0], Float64[])
    obs["incident_airmass"] = 2.
    @test predict() ≈ exp.(-2vec(sum(τ; dims=2)))
    center = argmin(abs.(λ .- 1e7 / 6200.4))
    @test predict()[center] ≈ exp(-2 * (0.2 + 0.3 * exp(-1)))
    # An observation adapter can supply layer-specific slant depths with a unit incident leg.
    delete!(obs, "incident_airmass")
    factors = [2.1, 1.85]
    obs["optical_depth/CO2"] = τ .* transpose(factors)
    @test predict() ≈ exp.(-τ * factors)
    obs["viewing_airmass"] = 1.
    @test_throws ArgumentError predict()
    window["emission"] = "surface"
    @test_throws ArgumentError Recipe(config)
    delete!(window, "emission")
    window["range_nm"] = [1610.,1615.]
    @test_throws ArgumentError Recipe(config)
end
