using Test, IMAPDOAS, LinearAlgebra

@testset "Intercompare the same physical samples in different window and fit coordinates" begin
    λ = collect(range(759,760; length=21))
    τ = @. 0.15exp(-((λ-759.58)/0.08)^2)
    gas = ColumnScale(:o2,:O2;prior=GaussianPrior(1.,0.3))
    w(id;kw...) = Window(id;range_nm=extrema(λ),states=(gas,),kw...)
    a,b = w(:a),w(:b)
    radiance = RetrievalModel((a,b,gas))
    mixed = RetrievalModel((b,w(:a;fit_space=LogRadianceSpace()),gas))
    data = Dict("wavelength_nm"=>λ,"detector_nm"=>λ,"solar"=>ones(21),
        "response"=>Matrix{Float64}(I,21,21),"radiance"=>1.2 .* exp.(-2τ),
        "noise_sigma"=>fill(0.002,21),"pressure_hpa"=>[500.],"optical_depth/O2"=>reshape(τ,:,1))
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
    narrower = Window(:a;range_nm=(759.2,760),states=(gas,))
    @test_throws "unmatched detector samples" compare_models((full=radiance,narrow=RetrievalModel((narrower,b,gas))),observations)
end
