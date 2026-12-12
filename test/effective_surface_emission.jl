using IMAPDOAS, LinearAlgebra, Test
import AtmosphericAbsorption as AA
import OptimalEstimationRetrievals as OE

# The 770 nm window shared with `effective_surface_scenes` (stacked_retrieval.jl):
# detector grid and response, a receding solar spectrum, an O₂ ABSCO table and
# the recipe that fits an effective O₂ reflecting boundary, surface SIF and a
# K I line with its width and a residual solar velocity.
function effective_surface_setup(; precision=Float64)
    center, gaussian_hwhm = 770.108, 0.002
    λ = collect(769.6:0.001:770.3)
    detector = λ[30:8:end-30]
    R = [exp(-0.5*((w-d)/0.012)^2) for d in detector, w in λ]
    R ./= sum(R;dims=2)
    solar_shape(x) = 1 - 0.25*exp(-((x-769.94)/0.022)^2)
    receding, c = 2275.,299792458.
    solar_factor = 1+receding/c
    # Include the injected rest wavelengths as knots in the independent table.
    solar_grid = collect(769.53:0.0001:770.37) ./ solar_factor
    pressure_grid = [100., 450., 800., 1000., 1200.]
    T_grid = repeat([220., 310.],1,length(pressure_grid))
    σ(w,p,t) = 1.5e-25*((0.3+p/1400)*exp(-((w-769.80)/0.040)^2) +
                         (0.5+t/500)*exp(-((w-center)/0.085)^2))
    # One table node beyond each end of the window, read by the default Catmull–Rom lookup.
    λtable = [2λ[1]-λ[2]; λ; 2λ[end]-λ[end-1]]
    lookup = [σ(λtable[k],p,t) for k in reverse(eachindex(λtable)), _ in (0.,),
              t in T_grid[:,1], p in pressure_grid]
    atlas = AA.AbscoLUT(AA.resolve_molecule("O2"),-1,reverse(1e7 ./ λtable),pressure_grid,
                        T_grid,[0.0],lookup;architecture=AA.CPU())
    p_state = State(:pressure,ReflectorPressure(EffectiveOxygenPath());lower=100.,step=1.,
        prior=GaussianPrior(SceneField("prior_mean/pressure"),Specified(300.0)))
    width = State(:width,PotassiumWidth();prior=Uninformative(10.0),lower=1.,upper=60.,step=0.1)
    velocity = State(:velocity,ResidualSolarVelocity();prior=Uninformative(0.),lower=-4000.,upper=4000.)
    line = PotassiumLine(center,gaussian_hwhm,0.015,SurfaceSIF(),false)
    w = Window(:red;range_nm=extrema(λ),reference_nm=771.,continuum_degree=0,
        emission=SurfaceSIF(),states=(:pressure,:width,:velocity),fixed_gases=("O2",),potassium=line)
    tol = precision === Float32 ? 1e-5 : 1e-8
    recipe = RetrievalModel((w,p_state,width,velocity);spectroscopy=Dict("O2"=>atlas),
        algorithm=OE.SafeguardedGaussNewton(max_iter=40,tol=tol))
    return (; center, gaussian_hwhm, λ, detector, R, solar_shape, receding, solar_factor, solar_grid, σ, p_state, recipe)
end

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
