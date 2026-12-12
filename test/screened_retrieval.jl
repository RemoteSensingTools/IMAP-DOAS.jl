using Test, IMAPDOAS, HDF5
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

@testset "One candidate in a two-spectrum scene" begin
    table,inputs = width_observation()
    line = table["windows"]["red"]["potassium"]
    line["detection"] = Dict("min_snr"=>3.,"lorentz_hwhm_pm"=>[7.5,15.,30.])
    line["fire_only"] = true
    table["windows"]["red"]["emission"] = "apparent"
    table["windows"]["other"] = Dict("range_nm"=>table["windows"]["red"]["range_nm"],"emission"=>"apparent")
    r = Recipe(table)
    red = inputs["red"]
    background = red["response"] * (0.8 .* red["solar"])
    y = hcat(red["radiance"],background)
    data = merge(red,Dict("radiance"=>y,"noise_sigma"=>repeat(red["noise_sigma"],1,2)))
    scene = prepare(r,Dict("red"=>data,"other"=>merge(data,Dict("radiance"=>hcat(background,background)))))
    result = retrieve(r,scene)
    @test !scene.is_fire
    for group in result
        positive,negative = group.fits
        @test positive.potassium_candidate && !negative.potassium_candidate
        @test only(positive.sif_products).reason === :potassium_candidate
        @test only(negative.sif_products).usable
        if only(group.windows) == "red"
            @test only(positive.prior_trace).initial_source == "potassium_width_screen"
            @test positive.potassium_screen["red"].status === :candidate
            @test positive.potassium_products["red"].intrinsic_fwhm_nm ≈ 0.0305648 rtol=2e-4
            @test negative.potassium_screen["red"].status === :not_detected
            @test isempty(negative.potassium_products)
        end
    end
    mktempdir() do dir
        h5open(joinpath(dir,"mixed.h5"),"w") do f
            sounding = create_group(f,"soundings/1")
            IMAPDOAS.write_sounding(sounding,scene,result)
            @test read(attributes(sounding)["potassium_candidate"]) == 1
            @test read(attributes(sounding)["is_fire"]) == 0
            @test read(sounding["red/1/potassium_screen/red/status"]) == "candidate"
            @test read(sounding["red/1/potassium_products/red/intrinsic_fwhm_sigma_nm"]) > 0
            @test read(sounding["other/1/sif_products/other/usable"]) == 0
            @test read(sounding["red/2/potassium_screen/red/status"]) == "not_detected"
            @test !haskey(sounding,"red/2/potassium_products")
        end
    end
    # Explicit always-on science mode can still study the fitted line on a nondetection.
    line["fire_only"] = false
    always = Recipe(table)
    probe = only(w for group in prepare(always,Dict("red"=>red,"other"=>red)).groups
                 for w in group if w.window.id == "red")
    @test !isnothing(probe.window.potassium)
    @test !isnothing(IMAPDOAS.screened_window(probe,1,Dict("red"=>[(detected=false,)]),false,false).window.potassium)
    delete!(line,"fire_only")
    @test only(w for w in Recipe(table).windows if w.id == "red").potassium.fire_only
    # An externally labeled observation still receives a fit if the spectrum gives no detection.
    flagged = prepare(r,Dict("red"=>merge(red,Dict("radiance"=>background)),
                             "other"=>merge(red,Dict("radiance"=>background)));is_fire=true)
    raw = only(only(filter(g->only(g.windows)=="red",retrieve(r,flagged))).fits)
    @test !raw.potassium_candidate && haskey(raw.potassium_products,"red")
    @test only(raw.sif_products).reason === :fire
end
