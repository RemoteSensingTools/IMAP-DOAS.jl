using Test, IMAPDOAS, LinearAlgebra

function check_spectral_shapes(backend)
    λ = collect(range(769.9,770.1;length=51))
    i = 2:2:50
    d = λ[i]
    response = zeros(length(i),length(λ))
    for (j,k) in enumerate(i)
        response[j,k-1:k+1] .= (0.10,0.30,0.60)
    end
    solar = @. 1-0.6exp(-((λ-770.012)/0.01)^2)
    template = @. 0.15 + 0.85exp(-((d-769.95)/0.016)^2)
    sif = @. 1+2*(λ-770)
    w = Window(:red;range_nm=extrema(λ),reference_nm=770.,emission=ApparentSIF(),
        sif_shape=TabulatedShape(λ,sif),detector_offsets=(DetectorOffset(:straylight,TabulatedShape(d,template)),))
    model = RetrievalModel((w,))
    truth = [1.1,0.021,0.007]
    expected = hcat(response*solar,response*sif,template)*truth
    g = Dict("detector_nm"=>d,"wavelength_nm"=>λ,"response"=>response,"solar"=>solar,
             "radiance"=>expected,"noise_sigma"=>fill(1e-4,length(d)))
    scene = prepare(model,Dict("red"=>g))
    @test simulate(scene,truth,[]) ≈ expected
    fit = only(only(retrieve(model,scene;backend)).fits)
    @test fit.status == :converged
    @test fit.names == ["red.P0","red.sif","red.straylight"]
    @test fit.state ≈ truth atol=1e-10
    # The empirical detector correction stays fitted on a fire; SIF is suppressed.
    fire = prepare(model,Dict("red"=>g);is_fire=true)
    @test only(only(retrieve(model,fire;backend)).fits).names == ["red.P0","red.straylight"]
    @test_throws ArgumentError DetectorOffset(:P0)
    spec = Dict("range_nm"=>collect(extrema(λ)),"emission"=>"apparent",
        "sif_shape"=>Dict("kind"=>"tabulated","wavelength_nm"=>λ,"values"=>sif),
        "detector_offsets"=>[Dict("id"=>"straylight","shape"=>Dict("kind"=>"tabulated","wavelength_nm"=>d,"values"=>template))])
    recipe = Recipe(Dict("recipe_version"=>1,"windows"=>Dict("red"=>spec)))
    @test simulate(prepare(recipe,Dict("red"=>g)),truth,[]) ≈ expected
end

@testset "Interpolation brackets on regular and irregular wavelength grids" begin
    for T in (Float32,Float64), knots in (range(-2,2;length=513),[-2.,-1.999,-1.6,0.,0.00001,2.])
        grid = collect(T,knots)
        queries = vcat(grid,nextfloat.(grid),prevfloat.(grid),T(0.31))
        @test all(queries) do x
            i,f = IMAPDOAS.bracket(grid,x)
            j = clamp(searchsortedlast(grid,x),1,length(grid)-1)
            i == j && f == clamp((x-grid[j])/(grid[j+1]-grid[j]),0,1)
        end
    end
end
