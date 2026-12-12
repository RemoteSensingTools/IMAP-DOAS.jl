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
    # The tabulated SIF shape extends one node beyond the fine grid, as the
    # Catmull–Rom stencil reads it there; the shape is linear, so it is exact.
    δλ = step(range(769.9,770.1;length=51))
    λs = collect(range(first(λ)-δλ,last(λ)+δλ;length=length(λ)+2))
    shape = @. 1+2*(λs-770)
    w = Window(:red;range_nm=extrema(λ),reference_nm=770.,emission=ApparentSIF(),
        sif_shape=TabulatedShape(λs,shape),detector_offsets=(DetectorOffset(:straylight,TabulatedShape(d,template)),))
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
        "sif_shape"=>Dict("kind"=>"tabulated","wavelength_nm"=>λs,"values"=>shape),
        "detector_offsets"=>[Dict("id"=>"straylight","shape"=>Dict("kind"=>"tabulated","wavelength_nm"=>d,"values"=>template))])
    recipe = Recipe(Dict("recipe_version"=>1,"windows"=>Dict("red"=>spec)))
    @test simulate(prepare(recipe,Dict("red"=>g)),truth,[]) ≈ expected
end

# Typed tables and scene-file samples share one normalization rule (P1-b): a
# template of 2 at reference_nm would halve the reported SIF in either path.
const UNNORMALIZED_SIF_TEMPLATE = 2.0
function check_sif_shape_normalization()
    λ = collect(range(769.9,770.1;length=51))
    i = 2:2:50
    response = zeros(length(i),length(λ))
    for (j,k) in enumerate(i)
        response[j,k-1:k+1] .= (0.10,0.30,0.60)
    end
    reference = 770.
    base = Dict{String,Any}("detector_nm"=>λ[i],"wavelength_nm"=>λ,"response"=>response,"solar"=>ones(length(λ)),
                            "radiance"=>ones(length(i)),"noise_sigma"=>fill(1e-4,length(i)))
    window(shape) = Window(:red;range_nm=extrema(λ),reference_nm=reference,emission=ApparentSIF(),sif_shape=shape)
    scene_file(shape) = merge(base,Dict("sif_shape"=>shape,"sif_reference_nm"=>reference))
    constant = fill(UNNORMALIZED_SIF_TEMPLATE,length(λ))
    sloped = @. 1+2*(λ-reference)
    # Typed path: the table extends one node beyond the fine grid for the stencil.
    δλ = step(range(769.9,770.1;length=51))
    λs = collect(range(first(λ)-δλ,last(λ)+δλ;length=length(λ)+2))
    typed(values) = RetrievalModel((window(TabulatedShape(λs,values)),))
    @test_throws "SIF shape is $(UNNORMALIZED_SIF_TEMPLATE)" prepare(typed(fill(UNNORMALIZED_SIF_TEMPLATE,length(λs))),Dict("red"=>base))
    @test prepare(typed(@. 1+2*(λs-reference)),Dict("red"=>base)) isa SpectralScene
    # Scene-file path, in both working precisions.
    flat_model = RetrievalModel((window(nothing),))
    for precision in (Float64,Float32)
        @test_throws "SIF shape is $(UNNORMALIZED_SIF_TEMPLATE)" prepare(flat_model,Dict("red"=>scene_file(constant));precision)
        @test_throws ArgumentError prepare(flat_model,Dict("red"=>scene_file(sloped .* UNNORMALIZED_SIF_TEMPLATE));precision)
        @test prepare(flat_model,Dict("red"=>scene_file(sloped));precision) isa SpectralScene
    end
    # The tolerance follows the stored precision: Float32 samples normalized
    # between nodes pass in a Float64 run.
    between = reference + 0.5step(range(769.9,770.1;length=51))
    stored = Float32.(@. 1+2*(λ-between))
    offnode = RetrievalModel((Window(:red;range_nm=extrema(λ),reference_nm=between,emission=ApparentSIF()),))
    offnode_input = merge(base,Dict("sif_shape"=>stored,"sif_reference_nm"=>between))
    @test prepare(offnode,Dict("red"=>offnode_input)) isa SpectralScene
    @test_throws "SIF shape is" prepare(offnode,Dict("red"=>merge(offnode_input,Dict("sif_shape"=>1.001f0 .* stored))))
    # Without emission the samples are unused and unchecked.
    dark = RetrievalModel((Window(:red;range_nm=extrema(λ),reference_nm=reference),))
    @test prepare(dark,Dict("red"=>scene_file(constant))) isa SpectralScene
    return nothing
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

@testset "Tabulated SIF and detector-offset shapes" begin
    check_spectral_shapes(CPU())
    check_sif_shape_normalization()
end
