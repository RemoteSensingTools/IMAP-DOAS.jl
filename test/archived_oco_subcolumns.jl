using IMAPDOAS, LinearAlgebra, Test

# Archived OCO subcolumns of H₂O and CO₂ with independent layer optics; also an
# analytic Jacobian fixture.
function archived_subcolumn_problem(; precision=Float64)
    λ = collect(range(1600.,1601.;length=100))
    n = length(λ)
    line(center) = exp.(-((λ .- center) ./ 0.04).^2)
    dry = [3.,5.,7.,4.,6.,8.] .* 1e23
    water = [0.02,0.015,0.02,0.10,0.125,0.04]
    carbon = [405.,411.,419.,421.,431.,441.] .* 1e-6
    full_levels = [100.,350.,600.,700.,805.,1000.]
    pressure = [100.,350.,600.,700.,805.,980.]
    water_amount = dry .* water
    carbon_amount = dry .* carbon
    τc = hcat((0.12 .* line(center) for center in (1600.36,1600.44,1600.52,1600.60,1600.69,1600.76))...)
    water_line(p) = 1e-23 .* (line(1600.17) .+ (p/1000) .* line(1600.84))
    pressures = [10.,1300.]
    temperatures = [200.,300.]
    # The table holds one node beyond each end of the window, which the default
    # Catmull–Rom ABSCO lookup reads; its interior nodes are the window samples.
    λtable = [2λ[1]-λ[2]; λ; 2λ[end]-λ[end-1]]
    table_line(center) = exp.(-((λtable .- center) ./ 0.04).^2)
    water_table(p) = 1e-23 .* (table_line(1600.17) .+ (p/1000) .* table_line(1600.84))
    cube = [water_table(p)[i] * (1 + 20broadener)
            for i in reverse(eachindex(λtable)),broadener in [0.,0.2],_ in temperatures,p in pressures]
    IMAA = IMAPDOAS.AA
    spectroscopy = IMAA.AbscoLUT(1,0,reverse(1e7 ./ λtable),pressures,repeat(temperatures,1,2),[0.,0.2],cube;architecture=IMAA.CPU())
    # The effective centers are 108, 371, 648, 980, 1207.5 and 1160 hPa.
    # At 0.8*1160 only layers 4 and 6 are in the lower water group.
    # The 350 and 700 hPa carbon layers contribute to both adjacent groups.
    water_layers = [[1,2,3],[4,6]]
    carbon_layers = [[1,2],[2,3,4],[4,5,6]]
    τw = hcat((water_line(p) .* amount for (p,amount) in zip([108.,371.,648.,980.,1207.5,1160.],water_amount))...)
    sum_layers(τ,groups) = hcat((vec(sum(τ[:,layers];dims=2)) for layers in groups)...)
    τ = hcat(sum_layers(τw,water_layers),sum_layers(τc,carbon_layers))
    amount = vcat([sum(water_amount[layers]) for layers in water_layers],
                  [sum(carbon_amount[layers]) for layers in carbon_layers])
    # An asymmetric three-point ILS separates the high-resolution forward
    # calculation from the detector radiance and its Jacobian.
    response = [0.6*(i==j)+0.1*(max(1,i-1)==j)+0.3*(min(n,i+1)==j) for i in 1:n,j in 1:n]
    air_mass = 2.7
    truth = [1.2,0.94,1.12,0.96,1.08,1.04]
    σ = 0.001
    modeled(x) = x[1] .* (response * exp.(-air_mass .* (τ * x[2:end])))
    g = Dict("detector_nm"=>λ,"wavelength_nm"=>λ,"solar"=>ones(n),"response"=>response,
        "incident_airmass"=>1.5,"viewing_airmass"=>1.2,"radiance"=>modeled(truth),"noise_sigma"=>fill(σ,n),
        "pressure_hpa"=>pressure,"oco_full_level_pressure_hpa"=>full_levels,"temperature_k"=>fill(250.,6),
        "dry_air_column"=>dry,"prior_vmr/H2O"=>water,"broadener_vmr/H2O"=>water ./ (1 .+ water),
        "prior_vmr/CO2"=>carbon,"optical_depth/CO2"=>τc)
    Sc = [0.5 0.07 0.03; 0.07 0.45 -0.02; 0.03 -0.02 0.9]
    h2o = GasProfile(:water,:H2O,ArchivedOCOSubcolumns(((0.,0.8),(0.8,1.)));prior=GaussianPrior(PhysicalEstimate(GasReference()),1.))
    co2 = GasProfile(:carbon,:CO2,ArchivedOCOSubcolumns(((0.,0.35),(0.35,0.7),(0.7,1.)));prior=ProfilePrior(ones(3),Sc))
    window = Window(:co2;range_nm=extrema(λ),continuum_degree=0,continuum=AfterILS(),states=(h2o,co2))
    model = RetrievalModel((window,h2o,co2);spectroscopy=(H2O=spectroscopy,))
    scene = prepare(model,Dict("co2"=>g);precision)
    return NamedTuple(Base.@locals())
end

@testset "Archived OCO subcolumns in multiplier and amount coordinates" begin
    (; λ, n, dry, water, pressure, water_amount, carbon_amount, τw, sum_layers, water_layers, carbon_layers,
       τ, amount, response, air_mass, truth, σ, modeled, g, Sc, model, scene, spectroscopy) = archived_subcolumn_problem()
    prepared = only(only(scene.groups))
    @test prepared.coefficients ≈ τ rtol=5e-14
    @test all(iszero,prepared.fixed)
    @test simulate(scene,truth[1:1],truth[2:end]) ≈ modeled(truth) rtol=5e-14
    @test all(p -> p.mean == 1,values(prepared.priors))
    @test occursin("inclusive pressure fractions (0.35, 0.7)",sprint(inspect,model))
    fit = only(only(retrieve(model,scene)).fits)
    @test fit.status == :converged
    @test fit.state ≈ truth atol=9e-5
    @test fit.modeled ≈ modeled(fit.state) rtol=5e-14

    # Build the independent model Jacobian in amount coordinates, scaled by
    # 10^22 molecules/cm² for conditioning of the linear algebra.
    amount_scale = vcat(1.,amount ./ 1e22)
    D = Diagonal(amount_scale)
    X = Diagonal(vcat(1.,1 ./ amount_scale[2:end]))
    depth = exp.(-air_mass .* (τ * fit.state[2:end]))
    K = hcat(response*depth,-air_mass * fit.state[1] .* (response * (depth .* τ))) / σ * X
    P = zeros(6,6)
    P[2:3,2:3] = I(2)
    P[4:6,4:6] = inv(Sc)
    measurement_information = K' * K
    amount_covariance = inv(measurement_information + X * P * X)
    @test D * fit.covariance * D ≈ amount_covariance rtol=1e-5
    @test D * fit.averaging_kernel / D ≈ amount_covariance * measurement_information rtol=1e-5

    for (species,gas_amount,ix,layers) in (("H2O",water_amount,2:3,water_layers),("CO2",carbon_amount,4:6,carbon_layers))
        diag = profile_diagnostics(fit,prepared,species)
        @test diag.subcolumns.reference_column_cm2 ≈ amount[ix .- 1]
        @test diag.subcolumns.archive_dry_air_subvcd_cm2 ≈ [sum((species=="H2O" ? gas_amount : dry)[l]) for l in layers]
        @test diag.subcolumns.retrieved_column_cm2 ≈ (D * fit.state)[ix] .* 1e22
        @test diag.subcolumns.covariance ./ 1e44 ≈ amount_covariance[ix,ix] rtol=1e-5
        posterior = [sum(fit.state[j] for (j,l) in zip(ix,layers) if k in l;init=0.) * gas_amount[k]/dry[k] for k in 1:6]
        @test diag.posterior_vmr ≈ posterior
        column = fit.columns["co2.$species"]
        @test column.vertical_column ≈ dot(posterior,dry)
        @test column.reference_vertical_column ≈ sum(amount[ix .- 1])
        @test column.dry_mole_fraction ≈ dot(posterior,dry)/sum(dry)
        @test column.sigma ≈ sqrt(sum(amount_covariance[ix,ix])) * 1e22 / sum(dry) rtol=1e-5
        @test column.averaging_kernel ≈ vec(sum((D * fit.averaging_kernel)[ix,:];dims=1)) .* 1e22 ./ sum(dry)
    end

    # Reconstruct the archive amounts after the comparison releases its spectral arrays.
    comparison = compare_models((first=model,second=model),Dict("co2"=>g))
    for species in (:H2O,:CO2)
        direct = profile_diagnostics(fit,prepared,species)
        matched = profile_diagnostics(comparison,:second,:co2,species)
        @test matched.subcolumns == direct.subcolumns
    end

    # Parse the fractional basis through the public recipe format and reuse
    # the independently evaluated H₂O optics as the prepared input.
    spec = Dict("recipe_version"=>1, "profiles"=>Dict("water"=>Dict("species"=>"H2O","oco_pressure_fractions"=>[[0.,0.8],[0.8,1.]])),
        "windows"=>Dict("co2"=>Dict("states"=>["water"],"range_nm"=>collect(extrema(λ)))))
    recipe = Recipe(spec)
    @test all(s -> s.mean==1,recipe.states)
    @test first(recipe.windows).states == ["water_layer1","water_layer2"]
    working = merge(g,Dict("optical_depth/H2O"=>τw))
    @test only(only(prepare(recipe,Dict("co2"=>working)).groups)).coefficients ≈ τ[:,1:2]
    invalid = copy(working)
    delete!(invalid,"prior_vmr/H2O")
    @test_throws ArgumentError prepare(recipe,Dict("co2"=>invalid))
    signed_dry = copy(dry)
    signed_dry[2] *= -1
    signed = merge(working,Dict("dry_air_column"=>signed_dry))
    @test_throws "negative dry-air layer weights" prepare(recipe,Dict("co2"=>signed))
    @test_throws "gas columns must be finite and nonnegative" optical_depth(spectroscopy,λ,pressure,fill(250.,6),signed_dry .* water;
                                                                                        model.absco_interpolation)
    signed["oco_atmosphere"] = "oco_v42_4"
    signed_window = only(only(prepare(model,Dict("co2"=>signed)).groups))
    signed_water = copy(τw)
    signed_water[:,2] .*= -1
    @test signed_window.coefficients[:,1:2] ≈ sum_layers(signed_water,water_layers)
    @test_throws ArgumentError ArchivedOCOSubcolumns([[0.,0.8],[0.7,1.]])
    @test_throws ArgumentError ArchivedOCOSubcolumns([[0.,1.01]])
    @test_throws ArgumentError ArchivedOCOSubcolumns([])
    empty = GasProfile(:empty,:H2O,ArchivedOCOSubcolumns([[0.,0.01]]))
    missing = RetrievalModel((Window(:co2;range_nm=extrema(λ),states=(empty,)),empty))
    @test_throws "contains no OCO pressure layers" prepare(missing,Dict("co2"=>working))
end

@testset "Gas column at zero scale" begin
    dry = [3.,5.,7.,4.,6.,8.] .* 1e23
    vmr = fill(0.20946,length(dry))
    pressure = [100.,350.,600.,700.,805.,1000.]
    full = ColumnScale(:oxygen,:O2)
    partial = State(:oxygen,GasScale();species=:O2,pressure_hpa=(600.,805.))
    function at_scale(state, x)
        w = Window(:oxygen;range_nm=(757.,758.),states=(state,))
        data = (; dry_air_column_molec_cm2=dry,pressure_hpa=pressure,window=w,states=(state,))
        return IMAPDOAS.gas_column_product(data,"O2",vmr,data.states,0,[x],ones(1,1),ones(1,1))
    end
    @test iszero(at_scale(full,0.).vertical_column)
    @test at_scale(full,1e-20).vertical_column ≈ dot(dry,vmr)*1e-20
    @test at_scale(partial,0.).vertical_column ≈ dot(dry[[1,2,3,6]],vmr[[1,2,3,6]])
end
