using IMAPDOAS, Test

# A prepared scene owns its windows, priors and bounds; the recipe passed to a
# retrieval entry must be the one that prepared it.
const IPrep = IMAPDOAS
const PREPARED_REFERENCE_NM = 770.0
const SHIFTED_REFERENCE_NM = 770.05
const PREPARED_TRUTH = [1.1,0.021]

function prepared_red_input()
    λ = collect(range(769.9,770.1;length=51))
    i = 2:2:50
    response = zeros(length(i),length(λ))
    for (j,k) in enumerate(i)
        response[j,k-1:k+1] .= (0.10,0.30,0.60)
    end
    solar = @. 1-0.6exp(-((λ-770.012)/0.01)^2)
    sif = @. 1+2*(λ-PREPARED_REFERENCE_NM)
    radiance = hcat(response*solar,response*sif)*PREPARED_TRUTH
    return λ, Dict("detector_nm"=>λ[i],"wavelength_nm"=>λ,"response"=>response,"solar"=>solar,"sif_shape"=>sif,
                   "sif_reference_nm"=>PREPARED_REFERENCE_NM,"radiance"=>radiance,"noise_sigma"=>fill(1e-4,length(i)))
end

prepared_red_model(λ;id=:red,reference_nm=PREPARED_REFERENCE_NM) =
    RetrievalModel((Window(id;range_nm=extrema(λ),reference_nm,emission=ApparentSIF()),))

function check_prepared_retrieval(backend=CPU())
    λ, g = prepared_red_input()
    model = prepared_red_model(λ)
    scene = prepare(model,Dict("red"=>g))
    reference = only(only(retrieve(model,scene;backend)).fits)
    @test reference.state ≈ PREPARED_TRUTH
    @test reference.nonlinear_at_bound isa Vector{UInt8} && isempty(reference.nonlinear_at_bound)

    # Another model with the same window ID but another reporting wavelength
    # would report the scene's SIF column at the wrong wavelength.
    other = prepared_red_model(λ;reference_nm=SHIFTED_REFERENCE_NM)
    renamed = prepared_red_model(λ;id=:blue)
    @test_throws "window layouts agree" retrieve(other,scene;backend)
    @test_throws "this recipe has blue[]" retrieve(renamed,scene;backend)
    for wrong in (other,renamed)
        @test_throws "prepared with a different model" retrieve(wrong,scene;backend)
        @test_throws "prepared with a different model" retrieve_batch(wrong,[scene];backend)
        @test_throws "prepared with a different model" IPrep.retrieve_chunk(wrong,[scene],backend)
        @test_throws "prepared with a different model" PreparedRetrieval(wrong,scene)
    end
    # Equal content, rebuilt from scratch, matches; so does another solver.
    @test only(only(retrieve(prepared_red_model(λ),scene;backend)).fits).state == reference.state
    stricter = IPrep.with_fields(model;algorithm=IPrep.OE.SafeguardedGaussNewton(tol=1e-8))
    @test only(only(retrieve(stricter,scene;backend)).fits).status == :converged

    # The primary entry binds the recipe at preparation.
    prepared = prepare_retrieval(model,Dict("red"=>g))
    groups = retrieve(prepared;backend)
    red = only(groups)
    @test red.windows == ["red"]
    fit = only(red.fits)
    @test fit.state == reference.state
    @test only(only(retrieve(prepared;backend,algorithm=stricter.algorithm)).fits).status == :converged
    @test_throws ArgumentError retrieve(prepared;algorithm=IPrep.OE.GaussNewton(max_iter=0))
    series = retrieve(PreparedRetrieval(model,[scene,scene]);backend)
    @test length(series) == 2 && all(r -> only(only(r).fits).state == reference.state,series)

    # One copy constructor changes named fields and keeps the rest.
    window = only(model.windows)
    dark = IPrep.with_fields(window;emission=NoEmission())
    @test dark.emission isa NoEmission && dark.range_nm == window.range_nm && dark.states == window.states
    @test_throws ArgumentError IPrep.with_fields(window;colour="red")
    @test (@inferred IPrep.with_fields(window;emission=NoEmission(),potassium=nothing)).emission isa NoEmission
    @test_throws MethodError PreparedRetrieval(model,1)

    # The fingerprint compares content: equal recipes match, and a prior, a
    # bound or the interpolation alone tells two models apart.
    fingerprint = IPrep.prepared_fingerprint
    @test fingerprint(model) == fingerprint(prepared_red_model(λ))
    @test fingerprint(model) != fingerprint(other)
    @test fingerprint(IPrep.with_fields(model;algorithm=stricter.algorithm,acceptance=IPrep.ReducedChi2Ceiling(IPrep.ConvergedOnly()))) ==
          fingerprint(model)
    @test fingerprint(IPrep.with_fields(model;spectral_interpolant=LinearInterpolant())) != fingerprint(model)
    water(sigma;lower=-2.) = State(:water,GasLogScale();species="H2O",prior=GaussianPrior(0.,sigma),lower,upper=2.,step=0.001)
    gas(state) = RetrievalModel((Window(:red;range_nm=extrema(λ),states=(:water,)),state))
    @test fingerprint(gas(water(1.))) == fingerprint(gas(water(1.)))
    @test fingerprint(gas(water(1.))) != fingerprint(gas(water(2.)))
    @test fingerprint(gas(water(1.))) != fingerprint(gas(water(1.;lower=-1.)))
    tightened = IPrep.with_fields(water(1.);lower=-1.)
    @test tightened.lower == -1. && tightened.prior == water(1.).prior && fingerprint(gas(tightened)) == fingerprint(gas(water(1.;lower=-1.)))
    toml = Dict("recipe_version"=>1,"windows"=>Dict("red"=>Dict("range_nm"=>collect(extrema(λ)),"emission"=>"apparent")))
    @test fingerprint(Recipe(toml)) == fingerprint(Recipe(deepcopy(toml)))
    return nothing
end

@testset "A prepared scene binds its recipe" begin
    check_prepared_retrieval(CPU())
end
