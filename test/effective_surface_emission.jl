using IMAPDOAS, LinearAlgebra, Test
import AtmosphericAbsorption as AA
import OptimalEstimationRetrievals as OE
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

function check_effective_surface_emission(backend; precision=Float64)
    (; center, gaussian_hwhm, λ, detector, R, solar_shape, receding, solar_factor, solar_grid, σ, recipe) =
        effective_surface_setup(; precision)
    solar = solar_shape.(solar_grid)
    solar_receding = solar_shape.(λ ./ solar_factor)
    met, upper, oxygen = 1000., 1300., 0.2095
    centers, t, q = [450.,800.], [254.,281.], [0.001,0.012]
    dry_column(dp,q) = 100dp/9.80665*(1-q)/0.0289647*6.02214076e23/1e4
    dry = dry_column.(400.,q)
    top_edges = [200.,600.]
    physical_depth = sum(oxygen*dry[i].*σ.(λ,centers[i],t[i]) for i in 1:2)
    extra_depth = oxygen*dry_column(upper-met,last(q)).*σ.(λ,met,last(t))
    sun, view = 1.35, 1.11
    input = Dict("wavelength_nm"=>λ,"detector_nm"=>detector,"response"=>R,"solar"=>solar,"solar_wavelength_nm"=>solar_grid,
        "pressure_hpa"=>centers,"temperature_k"=>t,"pressure_edges_hpa"=>[top_edges;met],
        "dry_air_column"=>dry,"prior_vmr/O2"=>fill(oxygen,2),"incident_airmass"=>sun,"viewing_airmass"=>view,
        "surface_pressure_hpa"=>met,"near_surface_specific_humidity"=>last(q),
        "prior_upper/pressure"=>upper,"prior_mean/pressure"=>met,"noise_sigma"=>fill(5e-5,length(detector)))
    continuum, sif, area, true_width = 0.92, 0.018, 0.0015, 17.
    z = collect(-8:0.1:8)
    gaussian = exp.(-z.^2 ./ 2)
    gaussian ./= sum(gaussian)
    offsets = gaussian_hwhm/sqrt(2log(2)).*z
    γ = true_width*0.001
    profile = [sum(gaussian .* (γ/π) ./ ((x-center .- offsets).^2 .+ γ^2)) for x in λ]
    ground = (sif .+ area.*profile) .* exp.(-view.*physical_depth)
    for p in (755.,1155.)
        reflector_depth = sum(oxygen*dry[i]*clamp((p-top_edges[i])/400,0,1).*σ.(λ,centers[i],t[i]) for i in 1:2)
        reflector_depth .+= clamp((p-met)/(upper-met),0,1).*extra_depth
        expected = R*(continuum.*solar_receding.*exp.(-(sun+view).*reflector_depth) .+ ground)
        incorrect = R*(continuum.*solar_receding.*exp.(-(sun+view).*reflector_depth) .+
                       (sif .+ area.*profile).*exp.(-view.*reflector_depth))
        @test maximum(abs,incorrect-expected) > 1e-4
        scene = prepare(recipe,Dict("red"=>merge(input,Dict("radiance"=>expected)));precision)
        @test only(only(scene.groups)).surface_optical_depth ≈ physical_depth rtol=2e-6
        @test simulate(scene,[continuum,sif,area],[p,true_width,receding]) ≈ expected atol=(precision === Float32 ? 4e-6 : 2e-8)
        fit = only(only(retrieve(recipe,scene;backend)).fits)
        @test fit.status === :converged
        @test fit.state[1:3] ≈ [continuum,sif,area] atol=2e-5
        @test fit.state[4:5] ≈ [p,true_width] atol=0.05
        @test fit.state[6] ≈ receding atol=1.0
    end
end

@testset "Effective reflected and physical surface paths" begin
    check_effective_surface_emission(CPU())
    check_effective_surface_emission(CPU();precision=Float32)
end
