using Test, IMAPDOAS, LinearAlgebra

function check_continuum_polynomials(backend)
    λ = collect(range(758,759;length=41))
    pixels = collect(2:2:40)
    d = λ[pixels]
    u = @. 2*(λ-758.5)
    # Each detector integrates three neighboring samples with asymmetric weights.
    R = zeros(length(d),length(λ))
    for (i,k) in pairs(pixels)
        R[i,k-1:k+1] .= (0.2,0.3,0.5)
    end
    solar = @. 1 - 0.55exp(-((λ-758.53)/0.05)^2)
    g = Dict{String,Any}("wavelength_nm"=>λ,"detector_nm"=>d,"response"=>R,
        "solar"=>solar,"noise_sigma"=>fill(1e-5,length(d)))
    coefficients = [1.2,-0.11,0.13,0.02]
    # Orders two and three of each family in closed form.
    polys = Dict(Legendre()=>(x->(3x^2-1)/2, x->(5x^3-3x)/2),
                 Chebyshev()=>(x->2x^2-1, x->4x^3-3x), Monomial()=>(x->x^2, x->x^3))
    # Every family's recurrence, which both the fine-grid kernel (before the
    # ILS) and the detector basis (after the ILS) evaluate.
    ud = u[pixels]
    for (family,(p2,p3)) in polys
        basis = IMAPDOAS.continuum_basis(Polynomial(family,3),d .- 758.5,eachindex(d),0.5)
        @test basis ≈ hcat(ones(length(ud)),ud,p2.(ud),p3.(ud))
    end
    # One family on each side of the ILS through the forward model and retrieval.
    for (family,placement) in ((Chebyshev(),BeforeILS()),(Monomial(),AfterILS()))
        p2,p3 = polys[family]
        evalpoly_at(x) = coefficients[1]+coefficients[2]*x+coefficients[3]*p2(x)+coefficients[4]*p3(x)
        obs = placement isa BeforeILS ? R*(solar .* evalpoly_at.(u)) : (R*solar) .* evalpoly_at.(u[pixels])
        g["radiance"] = obs
        w = Window(:band;range_nm=extrema(λ),polynomial=Polynomial(family,3),continuum=placement)
        recipe = RetrievalModel((w,))
        scene = prepare(recipe,Dict("band"=>g))
        @test simulate(scene,coefficients,[]) ≈ obs
        fit = only(only(retrieve(recipe,scene;backend)).fits)
        @test fit.status == :converged
        @test fit.state ≈ coefficients atol=1e-10
    end
    # Log-domain absolute SIF uses the entire continuum evaluated at the
    # reference detector. Nonzero even terms exercise the covariance transform.
    rel = 0.03
    P = hcat(ones(length(d)),u[pixels],2 .* u[pixels].^2 .- 1)
    g["radiance"] = exp.(P*coefficients[1:3]) .* (R*solar .+ rel)
    w = Window(:band;range_nm=extrema(λ),polynomial=Polynomial(Chebyshev(),2),
               fit_space=LogRadianceSpace(),emission=ApparentSIF(),states=(:f,))
    recipe = RetrievalModel((w,State(:f,RelativeSIF())))
    fit = only(only(retrieve(recipe,prepare(recipe,Dict("band"=>g));backend)).fits)
    @test fit.status == :converged
    @test fit.state ≈ [coefficients[1:3];rel] atol=1e-6
    prod = only(fit.sif_products)
    row = P[length(d)÷2+1,:]
    c = exp(dot(row,fit.state[1:3]))
    gradient = [prod.amplitude .* row;c]
    @test prod.amplitude ≈ c*fit.state[4]
    @test prod.sigma ≈ sqrt(dot(gradient,fit.covariance,gradient))

    spec = Dict("range_nm"=>collect(extrema(λ)), "polynomial"=>Dict("basis"=>"monomial","degree"=>2))
    @test IMAPDOAS.parse_window("band",spec).polynomial === Polynomial(Monomial(),2)
    @test_throws ArgumentError IMAPDOAS.parse_window("band",merge(spec,Dict("continuum_degree"=>2)))
    @test_throws ArgumentError Window(:bad;range_nm=extrema(λ),polynomial=Polynomial(DetectorPolynomial(),2))
end

@testset "Continuum polynomial families before and after the ILS" begin
    check_continuum_polynomials(CPU())
end
