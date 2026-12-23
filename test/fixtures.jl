# Scenes, recipes and checks shared by several test files and by the CUDA
# suites, in one module that each process loads once. A test file that uses
# them starts with
#
#     isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
#     using Main.TestFixtures
#
# Everything here is a plain function or constant, and nothing here is
# mutated by a test; a fixture builds its synthetic measurement from
# closed-form lines, so the expected state is known.
module TestFixtures

using IMAPDOAS, LinearAlgebra, Test, HDF5
import AtmosphericAbsorption as AA
import OptimalEstimationRetrievals as OE
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index
import TOML
using Printf: @sprintf
include("test_groups.jl")

export drop_testsets, extended_tests, comparison_precisions, TEST_GROUP, DefaultTests, ExtendedTests
export rich_window_input, rich_window_scene, dense_covariance_mixed_input, dense_covariance_mixed_fixture, stacked_scenes,
       effective_surface_setup, effective_surface_scenes, curved_reflector_scene, mixed_fit_scene, profile_mode_problem,
       archived_subcolumn_problem, width_observation
export DENSE_MIXED_WAVELENGTH, DENSE_MIXED_OFFSET_SHAPE, DENSE_MIXED_NOISE,
       DENSE_MIXED_SIF_SHAPE_WAVELENGTH, DENSE_MIXED_SIF_SHAPE
export UndifferentiatedKind, InertKind, InertTerm, NaturalCubicSpline
export recipe_files, walking_water_recipe!, shift_oxygen_recipe!, offline_l1, offline_met, independent_dry_columns, synthetic_oxygen_absco
export STATE_OFFSET_FRACTION, FULL_STATE_COVARIANCE_TOL, COVARIANCE_REFERENCE_STEP_FRACTION,
       PRODUCT_ROUND_TRIP_RTOL, PRODUCT_SIGMA_RTOL, dense_joint_covariance, check_dense_covariance,
       check_product_round_trip, product_of_results, single_sounding_fits, compare_stacked

"""
Drop a top-level `@testset` when including a CPU test file: the CUDA suites
include those files for their `check_*` functions,

    include(drop_testsets, "historical_sif.jl")

and run the checks on the device.
"""
drop_testsets(ex) = Meta.isexpr(ex, :macrocall) && ex.args[1] === Symbol("@testset") ? nothing : ex

# ---------------------------------------------------------------- scenes and recipes

# Every state kind and window option the kernel differentiates: a fine-grid
# Legendre continuum, surface SIF, shift, two calibration orders, a solar
# stretch and a linear and a logarithmic gas scale.
# Optional detector offsets add columns that the Jacobian skips, `extra`
# states are appended to the window and `masked` channels have no measurement.
function rich_window_input(; precision=Float64, basis=Legendre(), placement=BeforeILS(), emission=SurfaceSIF(),
                           jacobian=AnalyticJacobian(), offsets=(), solver=OE.SafeguardedGaussNewton, extra=(), masked=(),
                           interpolant=IMAPDOAS.DEFAULT_SPECTRAL_INTERPOLANT)
    window = Window(:rich; range_nm=(769.6,771.2), reference_nm=770.3, polynomial=Polynomial(basis,2),
                    continuum=placement, emission, detector_offsets=offsets,
                    states=(:shift,:linear,:quadratic,:stretch,:oxygen,:water,(Symbol(s.id) for s in extra)...))
    states = (State(:shift,Shift(); prior=Uninformative(1.5), lower=-15., upper=15., step=0.02),
              State(:linear,WavelengthCalibration(1); prior=Uninformative(0.8), lower=-30., upper=30., step=0.02),
              State(:quadratic,WavelengthCalibration(2); prior=Uninformative(-0.6), lower=-30., upper=30., step=0.02),
              State(:stretch,SolarStretch(); prior=Uninformative(1.00001), lower=0.99995, upper=1.00005, step=1e-6),
              State(:oxygen,GasScale(); species="O2", prior=Uninformative(0.9), lower=0.1, upper=3., step=0.001),
              State(:water,GasLogScale(); species="H2O", prior=Uninformative(0.2), lower=-2., upper=2., step=0.001),
              extra...)
    recipe = RetrievalModel((window,states...); nonlinear_jacobian=jacobian, spectral_interpolant=interpolant,
                            algorithm=solver(max_iter=30,tol=precision === Float32 ? 2e-5 : 1e-8))
    fine = collect(769.55:0.002:771.25)
    detector = fine[53:8:end-52]
    rest = collect(769.2:0.00025:771.6)
    gas = collect(769.2:0.001:771.6)
    bell(λ,c,w) = exp(-((λ-c)/w)^2)
    sun(λ) = 1 - 0.51bell(λ,769.91,0.023) - 0.32bell(λ,770.54,0.025) - 0.39bell(λ,771.04,0.020)
    oxygen(λ) = 0.21bell(λ,769.69,0.014) + 0.22bell(λ,770.03,0.021) + 0.27bell(λ,770.65,0.026)
    water(λ) = 0.06bell(λ,769.84,0.018) + 0.09bell(λ,770.41,0.017) + 0.05bell(λ,770.97,0.022)
    R = [abs(λ-d) <= 0.065 ? exp(-4log(2)*((λ-d)/0.036)^2) : 0.0 for d in detector, λ in fine]
    R ./= sum(R;dims=2)
    shape = [1 + 0.3*(λ-770.3) for λ in fine]
    input = Dict("wavelength_nm"=>fine,"detector_nm"=>detector,"response"=>R,
        "solar_wavelength_nm"=>rest,"solar"=>sun.(rest),"absorption_wavelength_nm"=>gas,
        "pressure_hpa"=>[600.],"optical_depth/O2"=>reshape(oxygen.(gas),:,1),"optical_depth/H2O"=>reshape(water.(gas),:,1),
        "incident_airmass"=>1.3,"viewing_airmass"=>1.1,"telluric_doppler_factor"=>1+2e-6,"solar_doppler_factor"=>1-3e-6,
        "radiance"=>zeros(length(detector)),"noise_sigma"=>fill(1e-3,length(detector)))
    emission isa NoEmission || merge!(input,Dict("sif_shape"=>shape,"sif_reference_nm"=>770.3))
    # Simulate the measurement away from the initial state.
    coefficients = [[0.8,0.05,-0.02,0.01][1:3+!(emission isa NoEmission)]; fill(0.003,length(offsets))]
    modeled = simulate(prepare(recipe,Dict("rich"=>input)),coefficients,[2.1,1.2,-0.9,1.000015,1.05,0.25,zeros(length(extra))...])
    input["radiance"] = modeled .+ 2e-4 .* sin.(1.7 .* eachindex(modeled))
    input["radiance"][collect(masked)] .= NaN
    return recipe, input
end
function rich_window_scene(; precision=Float64, options...)
    recipe, input = rich_window_input(;precision,options...)
    return recipe, prepare(recipe,Dict("rich"=>input);precision)
end

"""
A joint log-radiance and radiance group with finite nonlinear priors, a
relative SIF in the log window and a SIF and a tabulated detector offset in
the radiance window: the fitted joint covariance includes the prior rows of
the nonlinear states and orders the radiance window's linear terms P, sif,
offset. Returns the recipe and its inputs by window; `dense_covariance_mixed_fixture`
returns the recipe and the prepared scene.
"""
function dense_covariance_mixed_input(;transform=identity)
    λ = DENSE_MIXED_WAVELENGTH
    recipe = transform(Recipe(Dict("recipe_version"=>1,"solver"=>Dict("tolerance"=>1e-9,"max_iter"=>40),
        "states"=>Dict("o2"=>Dict("kind"=>"scale","species"=>"O2","mean"=>1.0,"sigma"=>0.05),
                       "f"=>Dict("kind"=>"relative_sif","mean"=>0.0,"sigma"=>0.05)),
        "windows"=>Dict(
            "a"=>Dict("range_nm"=>[758.,759.],"fit_space"=>"log_radiance","emission"=>"apparent",
                      "continuum_degree"=>2,"states"=>["o2","f"]),
            "b"=>Dict("range_nm"=>[758.,759.],"emission"=>"apparent","states"=>["o2"],
                      "sif_shape"=>Dict("kind"=>"tabulated","wavelength_nm"=>DENSE_MIXED_SIF_SHAPE_WAVELENGTH,
                                        "values"=>DENSE_MIXED_SIF_SHAPE),
                      "detector_offsets"=>[Dict("id"=>"straylight","shape"=>Dict("kind"=>"tabulated",
                          "wavelength_nm"=>λ,"values"=>DENSE_MIXED_OFFSET_SHAPE))])))))
    solar = @. 1 - 0.3*exp(-((λ-758.35)/0.04)^2)
    tau = @. 0.2*exp(-((λ-758.65)/0.06)^2)
    beam = solar .* exp.(-2.2 .* tau)
    n = length(λ)
    perturbation = [sin(1.3k) for k in 1:n]
    table = Dict("wavelength_nm"=>λ,"detector_nm"=>λ,"response"=>Matrix{Float64}(I,n,n),
        "solar"=>solar,"noise_sigma"=>fill(DENSE_MIXED_NOISE,n),"pressure_hpa"=>[750.],"optical_depth/O2"=>reshape(tau,:,1),
        "incident_airmass"=>[1.],"viewing_airmass"=>[1.])
    a = 0.8 .* (beam .+ 0.02) .* exp.(DENSE_MIXED_NOISE .* perturbation)
    b = 2 .* beam .+ 0.01 .+ 0.004 .* DENSE_MIXED_OFFSET_SHAPE .+ DENSE_MIXED_NOISE .* reverse(perturbation)
    return recipe, Dict("a"=>merge(table,Dict("radiance"=>a)),"b"=>merge(table,Dict("radiance"=>b)))
end
function dense_covariance_mixed_fixture(;transform=identity)
    recipe, inputs = dense_covariance_mixed_input(;transform)
    return recipe, prepare(recipe,inputs)
end
const DENSE_MIXED_WAVELENGTH = collect(range(758.,759.;length=24))
const DENSE_MIXED_OFFSET_SHAPE = cos.(range(0,3π;length=24))
const DENSE_MIXED_NOISE = 0.001
# A linear SIF shape tabulated beyond the window, as the spectral interpolation requires.
const DENSE_MIXED_SIF_SHAPE_WAVELENGTH = collect(757.8:0.1:759.2)
const DENSE_MIXED_SIF_SHAPE = [1 - 0.3*(x - 758.5) for x in DENSE_MIXED_SIF_SHAPE_WAVELENGTH]

# Independent single-sounding scenes in the 758–759 nm window. Each sounding has
# its own SIF, H₂O, shift, air masses, Doppler factors, gas and solar grid
# lengths and noise. Two have masked detectors, one has no usable detector and
# one uses a different detector selection, which needs its own batch.
function stacked_scenes(; precision=Float64, solver=OE.SafeguardedGaussNewton, first_guess=RecipeFirstGuess())
    band = Window(:stack; range_nm=(758.,759.), reference_nm=757., continuum_degree=1,
                  continuum=AfterILS(), emission=ApparentSIF(), states=(:shift,:water))
    shift = State(:shift, Shift(); prior=Uninformative(-4.), lower=-15., upper=15., step=0.025, first_guess)
    water = State(:water, GasLogScale(); species="H2O", lower=-1., upper=1., step=0.001)
    tol = precision === Float32 ? 1e-5 : 1e-7
    recipe = RetrievalModel((band,shift,water); algorithm=solver(max_iter=30,tol=tol))
    padded = collect(757.96:0.004:759.04)
    wavelength = padded[11:end-10]
    bell(λ, center, width) = exp(-((λ-center)/width)^2)
    solar(λ) = 1 - 0.54*bell(λ,758.21,0.016) - 0.32*bell(λ,758.47,0.027) - 0.43*bell(λ,758.78,0.019)
    upper_water(λ) = 0.040*bell(λ,758.34,0.020) + 0.021*bell(λ,758.63,0.017)
    lower_water(λ) = 0.108*bell(λ,758.34,0.024) + 0.051*bell(λ,758.63,0.022)
    function observation(k; selection=21:3:length(wavelength)-20, masked=Int[])
        detector = wavelength[selection]
        shift_pm = -3 + 1.7k
        water_scale = 0.8 + 0.15k
        incident, viewing = 1.2 + 0.11k, 1.02 + 0.03k
        telluric, solar_doppler = 1 + 2e-6*(k-3), 1 - 3e-6*k
        sif = 0.004k
        continuum = [0.87-0.02k, -0.06+0.01k]
        # Distinct grid lengths per sounding exercise the padded device layout.
        gas_grid = padded[1:end-mod(k,3)] ./ telluric
        solar_grid = padded[1+mod(k,2):end] ./ (telluric*solar_doppler)
        response = [abs(λ-d) <= 0.080 ? exp(-4*log(2)*((λ-d)/0.040)^2) : 0.0 for d in detector, λ in wavelength]
        response ./= sum(response;dims=2)
        reflected = map(wavelength) do λ
            λgas = (λ + shift_pm/1000)/telluric
            slant = (incident+viewing)*water_scale*(upper_water(λgas)+lower_water(λgas))
            solar(λgas/solar_doppler)*exp(-slant)
        end
        clean = map(eachindex(detector)) do i
            x = (detector[i]-758.5)/0.5
            (continuum[1] + continuum[2]*x)*dot(response[i,:],reflected) + sif
        end
        noise = collect(range(0.0012,0.0018;length=length(detector)))
        radiance = clean .+ noise .* [sin(2.17i+k) + cos(1.33i+0.45k) for i in eachindex(detector)]
        noise[masked] .= Inf
        Dict("wavelength_nm"=>wavelength, "detector_nm"=>detector, "response"=>response,
            "solar_wavelength_nm"=>solar_grid, "solar"=>solar.(solar_grid), "absorption_wavelength_nm"=>gas_grid,
            "pressure_hpa"=>[450.0,850.0],
            "optical_depth/H2O"=>hcat(upper_water.(gas_grid),lower_water.(gas_grid)) .* (1 + 0.05k),
            "dry_air_column"=>[4e24,1.5e25], "prior_vmr/H2O"=>[0.002,0.009] .* (1 + 0.05k),
            "incident_airmass"=>incident, "viewing_airmass"=>viewing, "telluric_doppler_factor"=>telluric,
            "solar_doppler_factor"=>solar_doppler, "radiance_scale_photons"=>2e20,
            "radiance"=>radiance, "noise_sigma"=>noise)
    end
    scene(k; kw...) = prepare(recipe,Dict("stack"=>observation(k;kw...));precision,frame=k,footprint=1,sounding_id=k)
    ready = [scene(1), scene(2;masked=[3,4,9]), scene(3), scene(4;selection=22:3:length(wavelength)-20),
             scene(5;masked=[1]), scene(6), scene(7;masked=collect(1:length(21:3:length(wavelength)-20)))]
    # A hard L1 rejection keeps its slot without window groups.
    rejected = SpectralScene((),8,1,Int64(8),UInt64(1),:l1_quality)
    scenes = IMAPDOAS.SpectralScene[ready[1:3]...,rejected,ready[4:end]...]
    return recipe, scenes
end

# The 770 nm window shared with `effective_surface_scenes`:
# detector grid and response, a receding solar spectrum, an O₂ ABSCO table and
# the recipe that fits an effective O₂ reflecting boundary, surface SIF and a
# K I line with its width and a residual solar velocity; with `atmospheric_velocity`, also
# a residual atmospheric velocity, which moves the reflected-path and the
# separately prepared surface optical depths.
function effective_surface_setup(; precision=Float64, atmospheric_velocity=false)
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
    # The gas grid is the fine grid; with the velocity it reaches beyond it by
    # more than the Doppler reach of the velocity bounds.
    margin = EFFECTIVE_SURFACE_GAS_MARGIN_NM
    gas_grid = atmospheric_velocity ? collect(range(λ[1]-margin,λ[end]+margin;step=λ[2]-λ[1])) : λ
    # One table node beyond each end of the gas grid, read by the default Catmull–Rom lookup.
    λtable = [2gas_grid[1]-gas_grid[2]; gas_grid; 2gas_grid[end]-gas_grid[end-1]]
    lookup = [σ(λtable[k],p,t) for k in reverse(eachindex(λtable)), _ in (0.,),
              t in T_grid[:,1], p in pressure_grid]
    atlas = AA.AbscoLUT(AA.resolve_molecule("O2"),-1,reverse(1e7 ./ λtable),pressure_grid,
                        T_grid,[0.0],lookup;architecture=AA.CPU())
    p_state = State(:pressure,ReflectorPressure(EffectiveOxygenPath());lower=100.,step=1.,
        prior=GaussianPrior(SceneField("prior_mean/pressure"),Specified(300.0)))
    width = State(:width,PotassiumWidth();prior=Uninformative(10.0),lower=1.,upper=60.,step=0.1)
    velocity = State(:velocity,ResidualSolarVelocity();prior=Uninformative(0.),lower=-4000.,upper=4000.)
    line = PotassiumLine(center,gaussian_hwhm,0.015,SurfaceSIF(),false)
    # The step of the solar velocity, so the reference differences of the
    # analytic Jacobian test (`REFERENCE_STEP_FRACTION` of it) stay above rounding.
    atmosphere = atmospheric_velocity ? (State(:atmosphere,ResidualAtmosphericVelocity();prior=Uninformative(0.),lower=-4000.,upper=4000.,
                                   step=IMAPDOAS.state_defaults(ResidualSolarVelocity()).step),) : ()
    w = Window(:red;range_nm=extrema(λ),reference_nm=771.,continuum_degree=0,
        emission=SurfaceSIF(),states=(:pressure,:width,:velocity,map(s -> Symbol(s.id),atmosphere)...),
        fixed_gases=("O2",),potassium=line)
    tol = precision === Float32 ? 1e-5 : 1e-8
    recipe = RetrievalModel((w,p_state,width,velocity,atmosphere...);spectroscopy=Dict("O2"=>atlas),
        algorithm=OE.SafeguardedGaussNewton(max_iter=40,tol=tol))
    return (; center, gaussian_hwhm, λ, gas_grid, detector, R, solar_shape, receding, solar_factor, solar_grid, σ, p_state, recipe)
end

# Soundings with their own Met surface pressure, layer edges, humidity and
# geometry fit an effective O₂ reflecting boundary, surface SIF and a K I line.
# The window, tables and recipe are those of `effective_surface_setup`.
function effective_surface_scenes(; precision=Float64, atmospheric_velocity=false)
    setup = effective_surface_setup(; precision, atmospheric_velocity)
    (; detector, receding, recipe) = setup
    scenes = map(1:3) do k
        input, met = effective_surface_input(setup,k)
        scene = prepare(recipe,Dict("red"=>merge(input,Dict("radiance"=>zeros(length(detector)))));precision)
        truth = [0.92-0.01k,0.018+0.002k,0.0015]
        atmosphere = atmospheric_velocity ? [EFFECTIVE_SURFACE_ATMOSPHERE_M_S*k] : Float64[]
        modeled = simulate(scene,truth,[met-200+150k,17.0+k,receding-30k,atmosphere...])
        noisy = modeled .+ 5e-5 .* sin.(1.7 .* eachindex(modeled) .+ k)
        prepare(recipe,Dict("red"=>merge(input,Dict("radiance"=>noisy)));precision,frame=k,footprint=2,sounding_id=10+k)
    end
    return recipe, IMAPDOAS.SpectralScene[scenes...]
end

"""Reach (nm) of the gas grid of `effective_surface_setup(; atmospheric_velocity=true)` beyond its fine grid."""
const EFFECTIVE_SURFACE_GAS_MARGIN_NM = 0.02

"""Residual atmospheric velocity (m/s) of sounding `k` of `effective_surface_scenes(; atmospheric_velocity=true)`, per `k`."""
const EFFECTIVE_SURFACE_ATMOSPHERE_M_S = 35.0

"""Air column (molecules cm⁻² of dry air) of 1 hPa at a gravity of 9.78 m s⁻²: 100 Pa/g · N_A/M_dry, per 10⁴ cm²."""
const DRY_AIR_CM2_PER_HPA = 100/9.78 * 6.02214076e23/0.0289647 / 1e4

# Inputs of sounding `k` of `effective_surface_scenes`, without radiance, and its Met surface pressure.
function effective_surface_input(setup,k)
    (; λ, gas_grid, detector, R, solar_shape, solar_grid, p_state) = setup
    met = 980. + 15k
    upper = p_state.kind.policy.maximum_pressure_factor * met
    q = [0.001,0.010+0.002k]
    sun, view = 1.25 + 0.1k, 1.05 + 0.03k
    detector_noise = fill(5e-5,length(detector))
    k == 2 && (detector_noise[5:7] .= Inf)
    input = Dict("wavelength_nm"=>λ,"detector_nm"=>detector,"response"=>R,"solar"=>solar_shape.(solar_grid),
        "solar_wavelength_nm"=>solar_grid,"pressure_hpa"=>[450.,800.],"temperature_k"=>[254.,281.],
        "pressure_edges_hpa"=>[200.,600.,met],"dry_air_column"=>DRY_AIR_CM2_PER_HPA .* [400.,met-600.] .* (1 .- q),
        "prior_vmr/O2"=>fill(0.2095,2),"incident_airmass"=>sun,"viewing_airmass"=>view,
        "surface_pressure_hpa"=>met,
        "prior_upper/pressure"=>upper,"prior_mean/pressure"=>met,"noise_sigma"=>detector_noise)
    gas_grid === λ || (input["absorption_wavelength_nm"] = gas_grid)
    return input, met
end

"""Height of the `curved_reflector_scene` state above the Met surface (hPa), inside the lowest layer."""
const CURVED_REFLECTOR_HEIGHT_HPA = 150.0
"""O₂ `optical_depth_quadratic` of each layer in `curved_reflector_scene`, as a fraction of its depth."""
const CURVED_REFLECTOR_CURVATURE_FRACTION = 0.3

"""
The first sounding of `effective_surface_scenes` with O₂ absorption that is
not uniform in pressure within each layer (a nonzero `optical_depth_quadratic`),
and a state (pressure, K I width, solar velocity) whose reflector lies
`CURVED_REFLECTOR_HEIGHT_HPA` above the Met surface, inside the atmosphere:
there the reflector pressure derivative has its curvature term. Returns the
recipe, the scene and that state.
"""
function curved_reflector_scene(; precision=Float64)
    setup = effective_surface_setup(; precision)
    (; detector, receding, recipe) = setup
    input, met = effective_surface_input(setup,1)
    dark = Dict("radiance"=>zeros(length(detector)))
    depth = only(only(prepare(recipe,Dict("red"=>merge(input,dark))).groups)).reflector_layer_depth
    # The input layers; the prepared depth adds the effective slab beyond the surface as its last column.
    input["optical_depth_quadratic/O2"] = CURVED_REFLECTOR_CURVATURE_FRACTION .* Array(depth)[:,1:end-1]
    scene = prepare(recipe,Dict("red"=>merge(input,dark));precision)
    state = [met-CURVED_REFLECTOR_HEIGHT_HPA,18.0,receding-30]
    modeled = simulate(scene,[0.91,0.02,0.0015],state)
    return recipe, prepare(recipe,Dict("red"=>merge(input,Dict("radiance"=>modeled)));precision), reshape(state,:,1)
end

# A shared absorber is evaluated once in two likelihoods with different units.
function mixed_fit_scene(;precision=Float64,independent=false)
    recipe = Recipe(Dict("recipe_version"=>1, "states"=>Dict(
        "o2"=>Dict("kind"=>"scale","species"=>"O2","mean"=>1.,"sigma"=>1.),
        "f"=>Dict("kind"=>"relative_sif","mean"=>0.02)),
        "windows"=>Dict("a"=>Dict("range_nm"=>[758.,759.],"fit_space"=>"log_radiance",
            "emission"=>"apparent","states"=>["o2","f"]),
            "b"=>Dict("range_nm"=>[758.,759.],"states"=>independent ? String[] : ["o2"],
                "fixed_gases"=>independent ? ["O2"] : String[]))))
    λ = collect(range(758.,759.;length=24))
    solar = @. 1 - 0.3*exp(-((λ-758.35)/0.04)^2)
    tau = @. 0.2*exp(-((λ-758.65)/0.06)^2)
    beam = solar .* exp.(-2 .* tau)
    table = Dict("wavelength_nm"=>λ,"detector_nm"=>λ,"response"=>Matrix{Float64}(I,24,24),
        "solar"=>solar,"noise_sigma"=>fill(0.001,24),"pressure_hpa"=>[750.],
        "optical_depth/O2"=>reshape(tau,:,1),"incident_airmass"=>1.0,"viewing_airmass"=>1.0)
    a,b = 0.8 .* (beam .+ 0.02), 2 .* beam
    noise_b = independent ? fill(Inf,length(b)) : table["noise_sigma"]
    scene = prepare(recipe,Dict("a"=>merge(table,Dict("radiance"=>a)),
        "b"=>merge(table,Dict("radiance"=>b,"noise_sigma"=>noise_b)));precision)
    return recipe,scene,a,b
end

# Two profile modes and a log scale of CO₂.
function profile_mode_problem(; precision=Float64)
    # The upper edges 400 and 700 belong to the pressure interval ending there.
    # The ordinary log scale is disjoint from the modes, including at 150 hPa.
    pressure = [100.0,150.0,400.0,700.0,900.0,1080.0]
    edges = [150.0,400.0,700.0,950.0]
    U = [0.6 0.2; -0.1 0.6; 0.3 -0.4]
    modes = GasProfile(:gas,"CO2",ProfileModes(edges,U))
    upper = State(:upper,GasLogScale();species="CO2",pressure_hpa=(0.0,150.0),lower=-0.4,upper=0.4)
    window = Window(:profile;range_nm=(1600.0,1601.2),states=(modes,upper))
    recipe = RetrievalModel((window,modes,upper);algorithm=OE.SafeguardedGaussNewton(max_iter=30,tol=1e-7))
    fine = collect(1600.0:0.004:1601.2)
    kept = 3:4:length(fine)-2
    detector = fine[kept]
    bell(λ,center,width) = exp(-((λ-center)/width)^2)
    τ = [0.20bell(λ,1600.10+0.17k,0.026+0.002k) +
         0.026bell(λ,1600.07+0.16mod(k,5),0.018) for λ in fine, k in eachindex(pressure)]
    R = zeros(length(detector),length(fine))
    for (i,k) in pairs(kept)
        R[i,k-1:k+1] .= (0.17,0.66,0.17)
    end
    incident, viewing = 1.4, 1.1
    dry = [1.0e23,1.2e23,2.5e23,3.0e23,4.0e23,3.0e23]
    vmr = [420e-6,403e-6,410e-6,422e-6,425e-6,433e-6]
    truth = [0.84 0.91; 0.25 -0.14; -0.18 0.16; 0.17 -0.08]
    function injected_factors(j)
        m = 1 .+ U*truth[2:3,j]
        upper_scale = exp(truth[4,j])
        return [upper_scale,upper_scale,m...,1.0]
    end
    observations = hcat([truth[1,j].*(R*exp.(-(incident+viewing).*(τ*injected_factors(j))))
                         for j in axes(truth,2)]...)
    data = Dict{String,Any}("wavelength_nm"=>fine,"detector_nm"=>detector,"response"=>R,
        "solar"=>ones(length(fine)),"pressure_hpa"=>pressure,"optical_depth/CO2"=>τ,
        "dry_air_column"=>dry,"prior_vmr/CO2"=>vmr,"incident_airmass"=>incident,
        "viewing_airmass"=>viewing,"radiance"=>observations,"noise_sigma"=>fill(0.001,size(observations)))
    scene = prepare(recipe,Dict("profile"=>data);precision)
    return NamedTuple(Base.@locals())
end

# Archived OCO subcolumns of H₂O and CO₂ with independent layer optics.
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

# A K I line: the Gaussian–Lorentzian convolution integrated independently, seen
# through a detector response broader than the intrinsic line.
function width_observation(; prior=9., upper=40., true_width=15.)
    g, center = 0.002, 770.108
    λ = collect(center .+ (-0.21:0.001:0.21))
    detector = λ[26:8:end-25]
    R = [exp(-0.5*((w-d)/0.012)^2) for d in detector, w in λ]
    R ./= sum(R;dims=2)
    solar = @. 1 - 0.4*exp(-((λ-center+0.065)/0.014)^2)
    z = collect(-8:0.1:8)
    gaussian_mass = exp.(-z.^2 ./ 2)
    gaussian_mass ./= sum(gaussian_mass)
    offsets = (g/sqrt(2log(2))) .* z
    lorentz = true_width * 0.001
    profile = [sum(gaussian_mass .* (lorentz/π) ./ ((w-center .- offsets).^2 .+ lorentz^2)) for w in λ]
    area = 0.001
    y = R * (0.8 .* solar .+ area .* profile)
    table = Dict("recipe_version"=>1,
        "windows"=>Dict("red"=>Dict("range_nm"=>collect(extrema(λ)),"states"=>["width"],
            "potassium"=>Dict("center_nm"=>center,"gaussian_hwhm_nm"=>g,"lorentz_hwhm_nm"=>0.006,"plane"=>"apparent"))),
        "states"=>Dict("width"=>Dict("kind"=>"potassium_width","mean"=>prior,"sigma"=>2000.,
            "upper"=>upper,"lower"=>0.,"step"=>0.05)),
        "solver"=>Dict("tolerance"=>1e-9,"max_iter"=>40))
    data = Dict("red"=>Dict("wavelength_nm"=>λ,"detector_nm"=>detector,"response"=>R,
        "solar"=>solar,"radiance"=>y,"noise_sigma"=>fill(5e-5,length(y))))
    return table,data
end

# ---------------------------------------------------------------- extensions defined outside IMAPDOAS

"""
State kind defined outside IMAPDOAS without an analytic derivative. The
forward model ignores it.
"""
struct UndifferentiatedKind <: IMAPDOAS.StateKind end

"""
State kind defined outside IMAPDOAS that the forward model ignores, with its
own analytic term. Extending the analytic Jacobian needs only a term type and
its `radiance_term` and `radiance_derivative` methods.
"""
struct InertKind <: IMAPDOAS.StateKind end
struct InertTerm <: IMAPDOAS.RadianceTerm end
IMAPDOAS.radiance_term(::InertKind,slot::IMAPDOAS.StateSlot) = InertTerm()
IMAPDOAS.radiance_derivative(::InertTerm,J,s,d) = (zero(d.P),zero(d.P))
for K in (UndifferentiatedKind,InertKind)
    @eval IMAPDOAS.state_defaults(::$K) = (unit="1", lower=-Inf, step=0.01)
    # Neither moves the detector or the solar wavelengths.
    @eval IMAPDOAS.detector_wavelength_role(::$K) = IMAPDOAS.FixedDetectorWavelength()
    @eval IMAPDOAS.moves_solar_wavelength(::$K) = false
    @eval IMAPDOAS.moves_absorption_wavelength(::$K) = false
end
# Product labels of the kinds defined here.
IMAPDOAS.kind_label(::Type{UndifferentiatedKind}) = "undifferentiated_test_kind"
IMAPDOAS.kind_label(::Type{InertKind}) = "inert_test_kind"

"""
Natural cubic spline on a uniform grid, defined only in the tests: its
`prepare_interpolant!` solves for the node curvatures of every spectrum or
optical-depth column with a KernelAbstractions Thomas solve, one work item per
column, in the working precision and on the values' backend, into storage from
`interpolant_workspace`. It exercises the preparation interface on CPU and
CUDA without changes to IMAPDOAS. Outside the grid it holds the end values.
"""
struct NaturalCubicSpline <: IMAPDOAS.SpectralInterpolant end
IMAPDOAS.stencil_reach(::NaturalCubicSpline) = (0,1)
# The natural spline's node equations M[i-1] + 4M[i] + M[i+1] = 6Δ²v[i] in node
# units, with zero curvature at both ends.
const SPLINE_DIAGONAL = 4
const SPLINE_RHS_SCALE = 6
# Thomas solve of one column `c` of the n × m node values; `sounding(c)` is its
# sounding, whose node count `lengths` gives (all nodes without lengths). The
# padding beyond a sounding's nodes keeps zero curvature.
@inline spline_nodes(::Nothing,n,b) = n
@inline spline_nodes(lengths,n,b) = lengths[b]
@kernel function natural_curvature!(curvature, sweep, values, lengths, per_sounding)
    c = @index(Global)
    T = eltype(curvature)
    n = size(values,1)
    m = spline_nodes(lengths,n,(c-1) ÷ per_sounding + 1)
    for i in 1:n
        curvature[i,c] = zero(T)
    end
    if m >= 3
        # Forward sweep over the interior nodes 2:m-1.
        for i in 2:m-1
            rhs = T(SPLINE_RHS_SCALE)*(values[i+1,c] - 2values[i,c] + values[i-1,c])
            pivot = T(SPLINE_DIAGONAL) - (i > 2 ? sweep[i-1,c] : zero(T))
            sweep[i,c] = one(T)/pivot
            curvature[i,c] = (rhs - (i > 2 ? curvature[i-1,c] : zero(T)))/pivot
        end
        for i in m-2:-1:2
            curvature[i,c] -= sweep[i,c]*curvature[i+1,c]
        end
    end
end
"""Curvature and sweep storage shaped like the values, on their backend."""
IMAPDOAS.interpolant_workspace(::NaturalCubicSpline,values) = (; curvature=similar(values), sweep=similar(values))
function IMAPDOAS.prepare_interpolant!(ws,::NaturalCubicSpline,grid,lengths,values)
    n = size(values,1)
    columns = length(values) ÷ n
    per_sounding = isnothing(lengths) ? 1 : columns ÷ length(lengths)
    flat(x) = reshape(x,n,columns)
    backend = KA.get_backend(values)
    # A kernel launch with an empty range fails on CUDA (no gas coefficients, say).
    columns > 0 && natural_curvature!(backend)(flat(ws.curvature),flat(ws.sweep),flat(values),lengths,per_sounding;ndrange=columns)
    return (; values, ws.curvature)
end
IMAPDOAS.prepare_interpolant(scheme::NaturalCubicSpline,grid,lengths,values) =
    IMAPDOAS.prepare_interpolant!(IMAPDOAS.interpolant_workspace(scheme,values),scheme,grid,lengths,values)
function spline_coefficients(grid,prepared,k,b)
    at(x,i) = IMAPDOAS.at_sounding(x,i,b)
    return at(prepared.values,k), at(prepared.values,k+1), at(prepared.curvature,k), at(prepared.curvature,k+1)
end
function IMAPDOAS.interpolant_value(::NaturalCubicSpline,grid,prepared,k,f,b)
    p0, p1, m0, m1 = spline_coefficients(grid,prepared,k,b)
    g = 1-f
    return g*p0 + f*p1 + ((g^3-g)*m0 + (f^3-f)*m1)/6
end
function IMAPDOAS.interpolant_slope(::NaturalCubicSpline,grid,prepared,k,f,x,b)
    p0, p1, m0, m1 = spline_coefficients(grid,prepared,k,b)
    g = 1-f
    slope = (p1-p0 + ((1-3g^2)*m0 + (3f^2-1)*m1)/6)/(grid[k+1]-grid[k])
    return grid[1] <= x <= grid[end] ? slope : zero(slope)
end

# ---------------------------------------------------------------- offline OCO L1B, Met and recipe files

# A recipe-controlled solar feature and terrestrial line keep the ingestion test
# offline. The real-file mode tests L1B/Met and ILS parity, not an operational SIF product.
function recipe_files(dir)
    write(joinpath(dir,"solar.108"), @sprintf("%3d%13.6f%9.5f%9.5f%9.5f%9.5f%9.5f%9.5f",
          26, 1e7/769.90, 0.42, 0.37, 0.10, 0.12, 0.20, 0.22) * "\n")
    write(joinpath(dir,"oxygen.par"), rpad(@sprintf("%2d1%12.6f%10.3e%10.3e%5.3f%5.3f%10.3f%4.2f%8.5f",
          7, 1e7/770.10, 1e-26, 1.0, 0.06, 0.09, 100., 0.7, 0.0),160) * "\n")
    write(joinpath(dir,"science.toml"), """
        recipe_version = 1
        [solar]
        source = "toon"
        file = "solar.108"
        [spectroscopy.O2]
        source = "hitran"
        file = "oxygen.par"
        edition = "HITRAN2024"
        [windows.a]
        range_nm = [769.0, 771.0]
        reference_nm = 771.0
        continuum_degree = 1
        instrument = "measured"
        emission = "apparent"
        fixed_gases = ["O2"]
        """)
end

# Rewrite the recipe of `recipe_files` in `dir`: a walking (previous-accepted)
# shift and an H₂O log scale with an offline water line list.
function walking_water_recipe!(dir)
    file = joinpath(dir,"science.toml")
    recipe = TOML.parsefile(file)
    recipe["windows"]["a"]["states"] = ["shift","water"]
    recipe["spectroscopy"]["H2O"] = Dict("source"=>"hitran","file"=>"water.par","edition"=>"HITRAN2024")
    recipe["states"] = Dict(
        "shift"=>Dict("kind"=>"shift","lower"=>-5.0,"upper"=>5.0,"mean"=>0.0,"sigma"=>1.0,
                      "sequence"=>Dict("kind"=>"previous_accepted","process_sigma"=>0.25,"accept_chi2"=>2.0)),
        "water"=>Dict("kind"=>"log_scale","species"=>"H2O","mean"=>0.0,"sigma"=>1.0,"lower"=>-3.0,"upper"=>3.0))
    open(io -> TOML.print(io,recipe;sorted=true),file,"w")
    write(joinpath(dir,"water.par"), rpad(@sprintf("%2d1%12.6f%10.3e%10.3e%5.3f%5.3f%10.3e%4.2f%8.5f",
        1,1e7/770.22,1.0e-22,1.0,0.06,0.09,100.,0.7,0.0),160) * "\n")
    return file
end

# A Float32 O₂ ABSCO table at Float64 node wavenumbers around the O₂ line of
# `recipe_files`, saved to `path`.
function synthetic_oxygen_absco(path)
    ν = collect(12950.0:0.01:13020.0)
    pressure = [10.,200.,500.,800.,1100.]
    temperature = [t + 0.03p for t in (180.,230.,280.,330.), p in pressure]
    line = 1e7/770.10
    cube = Float32[2e-25*(0.05+p/2e4)^2/((x-line)^2+(0.05+p/2e4)^2)*(0.8+t/1000) + 1e-28
                   for x in ν, _ in 1:1, t in axes(temperature,1), p in pressure]
    lut = AA.AbscoLUT(AA.resolve_molecule("O2"),-1,ν,Float32.(pressure),Float32.(temperature),Float32[0],
                      cube;architecture=AA.CPU())
    AA.save_absco_lut(path,lut)
end

# Rewrite the recipe of `recipe_files` in `dir` to fit a wavelength shift and an
# O₂ column scale, so the batched nonlinear solver and its line search run.
# `spectroscopy` replaces entries of the recipe's spectroscopy table.
function shift_oxygen_recipe!(dir; spectroscopy=Dict{String,Any}())
    file = joinpath(dir,"science.toml")
    recipe = TOML.parsefile(file)
    merge!(recipe["spectroscopy"],spectroscopy)
    delete!(recipe["windows"]["a"],"fixed_gases")
    recipe["windows"]["a"]["states"] = ["shift","oxygen"]
    recipe["states"] = Dict(
        "shift"=>Dict("kind"=>"shift","lower"=>-5.0,"upper"=>5.0,"mean"=>0.0,"sigma"=>1.0),
        "oxygen"=>Dict("kind"=>"scale","species"=>"O2","mean"=>1.0,"sigma"=>1.0,"lower"=>0.1,"upper"=>3.0))
    open(io -> TOML.print(io,recipe;sorted=true),file,"w")
    return file
end

function offline_l1(path; frames=2)
    nf, np, pixels = 8, frames, 1016
    ids = [2025071511271900 + 10*t + fp for fp in 1:nf,t in 1:np]
    h5open(path,"w") do h
        h["SoundingGeometry/sounding_id"] = ids
        quality = zeros(UInt64,nf,np)
        quality[8,2] = 1
        h["SoundingGeometry/sounding_qual_flag"] = quality
        h["FootprintGeometry/footprint_o2_qual_flag"] = zeros(Int32,nf,np)
        h["SoundingGeometry/sounding_zenith"] = [13.0 + fp/4 + t for fp in 1:nf, t in 1:np]
        h["SoundingGeometry/sounding_solar_zenith"] = [49.0 - fp/3 - t for fp in 1:nf, t in 1:np]
        h["SoundingGeometry/sounding_relative_velocity"] = [230.0 - 56fp + t for fp in 1:nf,t in 1:np]
        h["SoundingGeometry/sounding_solar_relative_velocity"] = [-130.0 - 8fp - t for fp in 1:nf,t in 1:np]
        h["SoundingGeometry/sounding_latitude"] = [-40.0 + 10fp + t for fp in 1:nf,t in 1:np]
        h["SoundingGeometry/sounding_altitude"] = [-100.0 + 400fp + 30t for fp in 1:nf,t in 1:np]
        h["Metadata/MaxMS"] = [7.0e20]
        h["InstrumentHeader/measureable_signal_max_observed"] = [8.8e20]
        coef = zeros(3,nf,1)
        for fp in 1:nf
            coef[:,fp,1] = [0.7600 + fp*1e-7, 1.24e-5, -1e-11]
        end
        h["InstrumentHeader/dispersion_coef_samp"] = coef
        flags = zeros(Int16,pixels,nf,1)
        flags[800,:,:] .= 2
        h["InstrumentHeader/bad_sample_list"] = flags
        knots = [-0.070,-0.038,-0.012,0.008,0.031,0.066]
        h["InstrumentHeader/ils_delta_lambda"] = repeat(knots ./ 1000, 1, pixels,nf,1)
        h["InstrumentHeader/ils_relative_response"] = repeat([0.,0.15,0.7,1.,0.33,0.],1,pixels,nf,1)
        h["InstrumentHeader/snr_coef"] = [k==1 ? 0.052+fp/3000 : 0.12+p/1e5
                                           for k in 1:2,p in 1:pixels,fp in 1:nf,b in 1:1]
        scale = [3e19 + fp*1e18 + t*4e17 for fp in 1:nf,t in 1:np]
        radiance = [scale[fp,t] * (0.82 - 0.09*exp(-((p-800)/3.2)^2) + p*1e-5)
                    for p in 1:pixels,fp in 1:nf,t in 1:np]
        radiance[808,1,2] = NaN
        radiance[812,2,1] = 9e20
        radiance[813,2,1] = 7.5e20  # exceeds noise normalization but falls below saturation
        h["SoundingMeasurements/radiance_o2"] = radiance
        h["SoundingMeasurements/rad_continuum_o2"] = scale
    end
    return ids
end

function offline_met(path, ids; reduced, invalid=:none, surface_bands=1)
    # Deliberately reverse frame order, so index-by-index matching gives the wrong profile.
    metids = reverse(ids;dims=2)
    invalid == :duplicate && (metids[1,1] = metids[1,2])
    invalid == :absent && (metids[1,1] += 500)
    nf, nt = size(ids)
    pressure = [p + 35fp + 400*(nt+1-j) for p in (1800.,31000.,80200.), fp in 1:nf, j in 1:nt]
    h5open(path,"w") do h
        key(p) = reduced ? replace(p,'/'=>'_') : p
        if reduced
            h["SoundingGeometry_sounding_id_Date"] = Int32.(div.(metids .- 2_000_000_000_000_000,1_000_000))
            h["SoundingGeometry_sounding_id_Time"] = Int32.(mod.(metids,1_000_000))
        else
            h["SoundingGeometry/sounding_id"] = metids
        end
        h[key("Meteorology/vector_pressure_levels_met")] = pressure
        h[key("Meteorology/temperature_profile_met")] = [204+14k+fp+t for k in 1:3,fp in 1:nf,t in 1:nt]
        h[key("Meteorology/specific_humidity_profile_met")] = [1e-4*k*(fp+t) for k in 1:3,fp in 1:nf,t in 1:nt]
        h[key("FootprintMeteorology/footprint_surface_pressure_met")] =
            [98400.0+20fp+300j+1400(b-1) for b in 1:surface_bands,fp in 1:nf,j in 1:nt]
    end
end

# Dry-air columns (molecules cm⁻²) between the edges (Pa) in thin slices, with the GRS 80
# gravity formula and inverse-square reduction with height, independent of the package.
function independent_dry_columns(edges,temperature,q,latitude,altitude; slices=2000)
    surface_gravity = 9.780327 * (1 + 0.0053024sind(latitude)^2 - 0.0000058sind(2latitude)^2)
    columns = zeros(length(q))
    for k in reverse(eachindex(q))
        dp = (edges[k+1]-edges[k])/slices
        for i in 1:slices
            g = surface_gravity * (6371e3/(6371e3+altitude))^2
            columns[k] += (1-q[k]) * dp/g * 6.02214076e23/0.0289647/1e4
            altitude += dp/(edges[k+1]-(i-0.5)dp) * 287.05*temperature[k]*(1+0.6078q[k]) / g
        end
    end
    return columns
end

# ---------------------------------------------------------------- shared checks

"""Offset of the evaluated state from the initial state, as a fraction of each state's step."""
const STATE_OFFSET_FRACTION = 0.37

# Joint posterior covariance against a dense Float64 Laplace covariance,
# relative to the reference σᵢσⱼ. Measured: 2e-7 (CPU and CUDA Float64), 8.5e-7 (CPU Float32), 9.2e-7 (CUDA Float32).
const FULL_STATE_COVARIANCE_TOL = Dict(Float64=>1e-6, Float32=>1e-5)
# Central-difference steps of the reference Jacobian, as fractions of the state
# steps. The noise-free fit returns the true shift, where the spectral
# interpolant is only C¹, so the reference error falls linearly with the step
# (2e-6 at 1e-2, 2e-7 at 1e-3) rather than as its fourth power.
const COVARIANCE_REFERENCE_STEP_FRACTION = 1e-3

"""
Dense Float64 Laplace covariance of sounding `k` of the one-group `scene` at
the fitted state of `fit`: the inverse of KᵀSₑ⁻¹K plus the prior precision of
every state (the reported linear priors, flat, and the nonlinear priors), with K = [D(θ) ∂m/∂θ] in fit space, m(θ) = D(θ)c + a(θ)
where a is the log-radiance affine column (zero in radiance space), from
fourth-order central differences.
"""
function dense_joint_covariance(scene,fit,k)
    group = only(scene.groups)
    args = IMAPDOAS.group_inputs(group,scene,IMAPDOAS.walk_history(Float64);acceptance=IMAPDOAS.DEFAULT_FIT_ACCEPTANCE)
    p, q, n = length(args.linear), length(args.states), size(args.y,1)
    ids = String[s.id for s in args.states]
    θ = [fit.product_state[p+j] - IMAPDOAS.fitted_origin(s.kind) for (j,s) in pairs(args.states)]
    c = fit.product_state[1:p]
    design! = IMAPDOAS.group_design(IMAPDOAS.window_designs(group,ids,CPU(),k:k),group,CPU();affine_offset=true)
    design(x) = design!(zeros(n,p+1,1),reshape(x,:,1))[:,:,1]
    model(x) = (D = design(x); D[:,1:p]*c .+ D[:,end])
    G = zeros(n,q)
    for j in 1:q
        h = COVARIANCE_REFERENCE_STEP_FRACTION*args.steps[j]
        shifted(δ) = (x = copy(θ); x[j] += δ; model(x))
        G[:,j] .= (8 .* (shifted(h) .- shifted(-h)) .- (shifted(2h) .- shifted(-2h))) ./ (12h)
    end
    mask = IMAPDOAS.valid_channel.(args.y[:,k],args.noise[:,k])
    K = [design(θ)[:,1:p] G][mask,:] ./ args.noise[mask,k]
    prior = Diagonal([inv.(Float64.(fit.prior_sigma[1:p]).^2); inv.(Float64.(args.σ[:,k]).^2)])
    return inv(Symmetric(K'K + prior))
end

"""The fitted joint covariance of sounding `k` against the dense reference."""
function check_dense_covariance(scene,fit,k)
    dense = dense_joint_covariance(scene,fit,k)
    σ = sqrt.(diag(dense))
    @test maximum(abs.(Float64.(fit.covariance) .- dense) ./ (σ*σ')) <= FULL_STATE_COVARIANCE_TOL[Float64]
    return nothing
end

"""
A columnar product of the prepared `scene` whose row `k` holds the results
`rows[k]` (one per fit group, as `retrieve` returns them), written through the
product interface of `run_retrieval` with every spectrum and every optional
content. The run behind it reads a scene file that gives only the window grids.
"""
function product_of_results(recipe,scene,rows,dir)
    grids = joinpath(dir,"grids.h5")
    h5open(grids,"w") do f
        for k in eachindex(rows), group in scene.groups, w in group
            f["soundings/$k/windows/$(w.window.id)/detector_nm"] = w.center_nm .+ Float64.(w.detector_offset_nm)
        end
    end
    product = ColumnarOutput(IMAPDOAS.RetrievalIO.CDF5(),AllSpectra();omit=())
    run = Run(recipe;scene=grids,output=joinpath(dir,"fit.nc"),product)
    return IMAPDOAS.with_product(product,run) do sink
        IMAPDOAS.record_product_metadata!(sink,run)
        sources = Dict{String,UInt32}()
        for (k,results) in enumerate(rows)
            IMAPDOAS.write_sounding!(sink,k,scene,results;prior_sources=sources,recipe)
        end
        IMAPDOAS.finish_product!(sink,recipe,fill(scene.sounding_id,length(rows)),sources,nothing)
    end
end

"""The product of `product_of_results` whose row `k` holds `fits[k]`, fits of the scene's one fit group."""
function product_of_fits(recipe,scene,fits,dir)
    windows = [w.window.id for w in only(scene.groups)]
    result(fit) = (;windows,frame=scene.frame,footprint=scene.footprint,sounding_id=scene.sounding_id,fits=[fit])
    return product_of_results(recipe,scene,[[result(fit)] for fit in fits],dir)
end

"""
The full state of `fits` as a product stores it (at the stored precision,
placed by its state names), and each window's continuum rebuilt from the
product: it reproduces the stored reference levels and the in-memory model at
every detector wavelength. The fit group is named after the group's windows,
so joint groups (`a+b`) are read by position.
"""
function check_product_round_trip(recipe,scene,fits;spectral_interpolant=nothing)
    group = only(scene.groups)
    name = join([w.window.id for w in group],"+")
    format = IMAPDOAS.RetrievalIO.CDF5()
    mktempdir() do dir
        path = product_of_fits(recipe,scene,fits,dir)
        column(field) = IMAPDOAS.RetrievalIO.read_variable(format,path,name*"__"*field)
        for (k,fit) in enumerate(fits)
            stored = read_fit(format,path,k,name)
            p = [findfirst(==(n),fit.names) for n in stored.names]
            @test sort(stored.names) == sort(fit.names)
            for key in (:kinds,:state_window,:prior_mean,:prior_sigma)
                @test isequal(getproperty(stored,key),getproperty(fit,key)[p])
            end
            @test isequal(stored.posterior_sigma,Float32.(fit.posterior_sigma[p]))
            @test isequal(stored.covariance,Float32.(fit.covariance[p,p]))
            for (label,terms) in (("no_sif",:no_sif),("with_sif",:with_sif)),
                    (key,T) in ((:radiance,Float64),(:radiance_sigma,Float32),(:normalized,Float64),(:normalized_sigma,Float32))
                @test isequal(column("continuum_$(label)_$(key)")[:,k],[T(getproperty(getproperty(c,terms),key)) for c in fit.continuum])
            end
            for (i,window) in enumerate(group)
                id = window.window.id
                model = continuum_model(format,path,k,id;spectral_interpolant)
                memory = continuum_model(fit,window)
                @test typeof(model) == typeof(memory)
                λ = column("continuum_wavelength_nm")[i,k]
                @test isequal(fitted_continuum(model,λ),column("continuum_no_sif_radiance")[i,k])
                @test isequal(fitted_continuum(model,λ,WithFluorescence()),column("continuum_with_sif_radiance")[i,k])
                @test isapprox(fitted_continuum_sigma(model,λ),column("continuum_no_sif_radiance_sigma")[i,k];rtol=PRODUCT_SIGMA_RTOL,nans=true)
                @test isapprox(fitted_continuum_sigma(model,λ,WithFluorescence()),column("continuum_with_sif_radiance_sigma")[i,k];
                               rtol=PRODUCT_SIGMA_RTOL,nans=true)
                all(isfinite,fit.product_state) || continue
                detector = window.center_nm .+ Float64.(window.detector_offset_nm)
                for terms in (ContinuumOnly(),WithFluorescence())
                    @test fitted_continuum(model,detector,terms) ≈ fitted_continuum(memory,detector,terms) rtol=PRODUCT_ROUND_TRIP_RTOL
                    @test fitted_continuum_sigma(model,detector,terms) ≈ fitted_continuum_sigma(memory,detector,terms) rtol=PRODUCT_SIGMA_RTOL
                end
            end
        end
    end
end
# Product and in-memory continuum at the detector wavelengths: the same
# Float64 arithmetic on identical inputs, up to the order of operations.
const PRODUCT_ROUND_TRIP_RTOL = 1e-12
# Continuum uncertainties rebuilt from a product: the product stores the
# covariance and the reference-level uncertainties in Float32.
const PRODUCT_SIGMA_RTOL = 1e-5

# The batched solver on one sounding at a time, as the unchunked CUDA path fits each scene.
function single_sounding_fits(recipe,scene,backend)
    isempty(scene.groups) && return IMAPDOAS.retrieve_scene(recipe,scene,backend,IMAPDOAS.walk_history(Float64))
    map(collect(scene.groups)) do group
        args = IMAPDOAS.group_inputs(group,scene,IMAPDOAS.walk_history(Float64);acceptance=IMAPDOAS.DEFAULT_FIT_ACCEPTANCE)
        (;windows=[w.window.id for w in group],fits=IMAPDOAS.batch_fit(group,args,recipe.algorithm,backend,
                                                               any(IMAPDOAS.requires_affine,group);
                                                               jacobian=IMAPDOAS.nonlinear_jacobian(recipe)))
    end
end

# Float32 designs can differ in the last bit when the convolution multiplies
# more columns at once. The iterative fit amplifies that to small posterior
# differences and can move a stopping test by one iteration.
function compare_stacked(chunked,reference;tol,exact=tol < 1e-6)
    worst = (state=0.0,covariance=0.0,modeled=0.0)
    @test length(chunked) == length(reference)
    for (groups,expected) in zip(chunked,reference)
        @test length(groups) == length(expected)
        for (group,ref) in zip(groups,expected)
            @test group.windows == ref.windows
            for (fit,base) in zip(group.fits,ref.fits)
                @test fit.status === base.status
                @test fit.mask == base.mask
                @test fit.names == base.names
                @test exact ? fit.iterations == base.iterations : abs(fit.iterations-base.iterations) <= 1
                @test fit.prior_trace == base.prior_trace
                @test isequal(fit.nonlinear_prior_mean,base.nonlinear_prior_mean)
                @test isequal(fit.nonlinear_initial,base.nonlinear_initial)
                # Stalled fits sit at their solution too, so their states are compared.
                base.status in (:converged,:no_descent) || continue
                sd = sqrt.(diag(base.covariance))
                worst = (state=max(worst.state,maximum(abs,(fit.state-base.state)./sd)),
                         covariance=max(worst.covariance,maximum(abs,(fit.covariance-base.covariance)./(sd*sd'))),
                         modeled=max(worst.modeled,maximum(abs,(fit.modeled-base.modeled)[fit.mask])))
            end
        end
    end
    @test worst.state <= tol && worst.covariance <= tol
    return worst
end

# ---------------------------------------------------------------- A: analytic Jacobians

export ANALYTIC_JACOBIAN_RTOL, FLOAT32_JACOBIAN_RTOL, BoxSmoothedLinear, slope_reference, with_interpolant,
       wavelength_state, reference_jacobian, analytic_jacobian_errors, extension_window_scene, analytic_jacobian_cases,
       FLOAT32_FIT_TOLERANCE, group_evaluation, RICH_CASE, LINEAR_SLOPE_CASES, checked_with
export ATMOSPHERE_TRUTH, ATMOSPHERE_C_M_S, atmosphere_data, atmosphere_recipe, large_atmospheric_velocity_scene

# The speed of light written out, so the synthesis below does not use IMAPDOAS.
const ATMOSPHERE_C_M_S = 299792458.0
# Injected states of the two soundings of `atmosphere_data`: continuum P0 and
# P1, detector shift (pm), atmospheric and solar velocity (m/s), relative SIF.
const ATMOSPHERE_TRUTH = (p0=(0.16,0.23), p1=(0.0008,-0.0006), shift_pm=(4.2,-3.7),
                          atmosphere_m_s=(23.0,-31.0), sun_m_s=(17.0,-12.0), sif=(-0.016,0.021))
# Bounds (m/s) of the atmospheric velocity of `atmosphere_recipe`: wide enough
# for velocities whose line displacement exceeds the table interpolation error.
const ATMOSPHERE_BOUND_M_S = 4.0e4

"""
Scene data of two soundings of a 1.1 nm window at 770 nm with three solar and
two gas lines, synthesized without IMAPDOAS from `states` (a NamedTuple like
`ATMOSPHERE_TRUTH`). `gas_scale` multiplies the gas optical depth,
`solar_depth` the solar line depths.
"""
function atmosphere_data(states=ATMOSPHERE_TRUTH; gas_scale=1.0, solar_depth=1.0)
    c = ATMOSPHERE_C_M_S
    fine = collect(769.65:0.003:770.95)
    detector = fine[36:7:end-35]
    pixels = collect(780:779+length(detector))
    centered_pixel = pixels .- pixels[length(pixels) ÷ 2 + 1]
    rest = collect(769.4:0.0003:771.2)
    bell(x,c,w) = exp(-((x-c)/w)^2)
    sun(x) = 1 - solar_depth*(0.52bell(x,769.97,0.023) + 0.37bell(x,770.42,0.029) + 0.43bell(x,770.73,0.018))
    gas(x) = gas_scale*(0.18bell(x,770.16,0.025) + 0.28bell(x,770.56,0.024))
    response = [abs(λ-d) <= 0.08 ? exp(-4log(2)*((λ-d)/0.039)^2) : 0.0 for d in detector, λ in fine]
    response ./= sum(response;dims=2)
    incident, viewing = 1.4, 1.2
    earth, solar = [1.000019,0.999988], [0.999973,1.000049]
    function synthesize(j)
        λ_telluric = (fine .+ states.shift_pm[j]/1000) ./ earth[j]
        λ_gas = λ_telluric ./ (1 + states.atmosphere_m_s[j]/c)
        λ_sun = λ_telluric ./ solar[j] ./ (1 + states.sun_m_s[j]/c)
        reflected = sun.(λ_sun) .* exp.(-(incident+viewing) .* gas.(λ_gas))
        exp.(states.p0[j] .+ states.p1[j] .* centered_pixel) .* (response*reflected .+ states.sif[j])
    end
    y = hcat(synthesize(1),synthesize(2))
    return Dict{String,Any}(
        "wavelength_nm"=>fine, "detector_nm"=>detector, "detector_pixel"=>pixels,
        "response"=>response, "solar_wavelength_nm"=>rest, "solar"=>sun.(rest),
        "absorption_wavelength_nm"=>rest, "pressure_hpa"=>[800.0],
        "optical_depth/O2"=>reshape(gas.(rest),:,1), "incident_airmass"=>incident,
        "viewing_airmass"=>viewing, "telluric_doppler_factor"=>earth, "solar_doppler_factor"=>solar,
        "radiance"=>y, "noise_sigma"=>fill(0.001,size(y)))
end

"""
Science TOML of the window of `atmosphere_data` with the named states
(`shift`, `atmosphere`, `sun`, `sif`), the velocities with prior σ `velocity_sigma`.
"""
function atmosphere_recipe(states; precision=Float64, velocity_sigma="inf")
    bound = ATMOSPHERE_BOUND_M_S
    tables = Dict(
        "shift" => "kind = \"shift\"\nunit = \"pm\"\nmean = 0.0\nsigma = inf\nlower = -15.0\nupper = 15.0\nstep = 0.05",
        "atmosphere" => "kind = \"residual_atmospheric_velocity\"\nmean = 0.0\nsigma = $velocity_sigma\nlower = $(-bound)\nupper = $bound",
        "sun" => "kind = \"residual_solar_velocity\"\nunit = \"m/s\"\nmean = 0.0\nsigma = $velocity_sigma\nlower = -500.0\nupper = 500.0\nstep = 1.0",
        "sif" => "kind = \"relative_sif\"\nunit = \"1\"\nlower = -0.1\nupper = 0.1")
    text = """
        recipe_version = 1
        [solver]
        algorithm = "safeguarded_gauss_newton"
        jacobian = "analytic"
        max_iter = 30
        tolerance = $(precision === Float32 ? 2e-5 : 1e-9)
        [windows.red]
        range_nm = [769.75, 770.85]
        continuum_degree = 1
        fit_space = "log_radiance"
        emission = "apparent"
        fixed_gases = ["O2"]
        states = [$(join(repr.(states),", "))]
        """ * join(("[states.$s]\n" * tables[s] for s in states),"\n")
    return Recipe(TOML.parse(text))
end

"""
A detector shift next to a large atmospheric velocity, ±3 × 10⁴ m/s, at
which the absorption wavelength differs from the telluric one by 10⁻⁴ of
itself: the detector-shift column must carry that factor. Returns the
recipe, the scene and the state at which to check.
"""
function large_atmospheric_velocity_scene(; precision=Float64)
    recipe = atmosphere_recipe(["shift","atmosphere","sif"]; precision)
    scene = prepare(recipe,Dict("red"=>atmosphere_data());precision)
    return recipe, scene, [2.0 -1.5; 3.0e4 -3.0e4; 0.01 -0.01]
end

"""
The rich window without emission, with a detector offset and a state of a
kind defined outside IMAPDOAS (`InertKind`): the Jacobian skips the offset
column and adds the external kind's own term.
"""
extension_window_scene(; precision=Float64) =
    rich_window_scene(; precision, emission=NoEmission(), offsets=(DetectorOffset(:straylight),),
                      extra=(State(:inert,InertKind();prior=GaussianPrior(0.,1.)),))

# Fixtures for every analytic derivative, as functions of the scene precision:
# each state kind, emission, placement and fit space once, and each continuum
# basis. The analytic Jacobian tests, the frozen numbers, the Float32 purity
# check and the CUDA device-code check run every case. A fixture returns the
# recipe and scene, and may add the state at which to check (otherwise the
# initial state, a little off its kinks). Before the ILS the continuum is
# evaluated at the shifted and calibrated wavelengths, so its derivative
# enters the wavelength columns.
function analytic_jacobian_cases()
    cases = Pair{String,Function}[]
    for (basis,emission) in ((Legendre(),SurfaceSIF()),(Chebyshev(),SurfaceSIF()),(Monomial(),ApparentSIF()))
        push!(cases,"BeforeILS $(nameof(typeof(basis))) $(nameof(typeof(emission)))" =>
                    (T -> rich_window_scene(;precision=T,basis,emission)))
    end
    push!(cases,"AfterILS" => (T -> rich_window_scene(;precision=T,placement=AfterILS())))
    push!(cases,"no emission, detector offset, state kind defined outside IMAPDOAS" => (T -> extension_window_scene(;precision=T)))
    push!(cases,"log radiance with relative SIF" => (T -> mixed_fit_scene(;precision=T)[1:2]))
    push!(cases,"AfterILS shift and log water" => (T -> ((r,s) = stacked_scenes(;precision=T); (r,first(s)))))
    push!(cases,"reflector, potassium width, solar velocity" =>
                (T -> ((r,s) = effective_surface_scenes(;precision=T); (r,first(s)))))
    push!(cases,"atmospheric velocity with a separate surface column" =>
                (T -> ((r,s) = effective_surface_scenes(;precision=T,atmospheric_velocity=true); (r,first(s)))))
    push!(cases,"detector shift with a large atmospheric velocity" => (T -> large_atmospheric_velocity_scene(;precision=T)))
    push!(cases,"reflector inside the atmosphere, curved layer depths" => (T -> curved_reflector_scene(;precision=T)))
    push!(cases,"profile modes and log scale" => (T -> ((;recipe,scene) = profile_mode_problem(;precision=T); (recipe,scene))))
    push!(cases,"archived OCO subcolumns" => (T -> ((;model,scene) = archived_subcolumn_problem(;precision=T); (model,scene))))
    return cases
end

"""The rich window: the case with shift, calibration and stretch columns."""
const RICH_CASE = "BeforeILS Legendre SurfaceSIF"
"""
Cases of the linear interpolant. Each case runs with the recipes'
Catmull–Rom scheme. The linear interpolant's wavelength columns use slopes
smoothed over one node spacing: they run on the rich window and on the shift
case, whose samples sit on gas nodes, where the smoothed slope is the mean of
both brackets. The test spline, defined outside IMAPDOAS, runs on the rich window.
"""
const LINEAR_SLOPE_CASES = (RICH_CASE,"AfterILS shift and log water")
"""Whether the case `name` runs with an interpolation scheme, the linear one on `linear_cases`."""
checked_with(::CatmullRomInterpolant,name,linear_cases=LINEAR_SLOPE_CASES) = true
checked_with(::LinearInterpolant,name,linear_cases=LINEAR_SLOPE_CASES) = name in linear_cases
checked_with(::NaturalCubicSpline,name,linear_cases=LINEAR_SLOPE_CASES) = name == RICH_CASE

"""
Largest state difference, in posterior σ of the Float64 fit, between a
Float32 and a Float64 fit with the safeguarded solver. The Float32 fits stop
near their convergence floor: measured at most 0.0036σ for the fixtures of
test/analytic_fits.jl and 0.0144σ for those of test/frozen_numbers.jl (a
continuum coefficient of the atmospheric-velocity case with a separate
surface column), so the bound leaves a margin of three or more.
"""
const FLOAT32_FIT_TOLERANCE = 0.05

"""
The evaluation of one prepared group of `scene` in precision `T` on the CPU:
its fit inputs `args`, state ids, affine offset flag, sizes `n` (detector
samples), `p` (linear terms), `q` (nonlinear states) and `b` (soundings),
and the design and analytic Jacobian callables of its window designs.
"""
function group_evaluation(group, scene, ::Type{T}) where T
    args = IMAPDOAS.group_inputs(group, scene, IMAPDOAS.walk_history(T); acceptance=IMAPDOAS.DEFAULT_FIT_ACCEPTANCE)
    ids = String[s.id for s in args.states]
    affine = any(IMAPDOAS.requires_affine, group)
    n, p, q, b = size(args.y, 1), length(args.linear), length(ids), size(args.y, 2)
    designs = IMAPDOAS.window_designs(group, ids, CPU(), 1:b)
    return (; args, ids, affine, n, p, q, b, designs,
              design! = IMAPDOAS.group_design(designs, group, CPU(); affine_offset=affine),
              jacobian! = IMAPDOAS.group_jacobian(designs, group, ids, CPU(); affine_offset=affine))
end

"""
Largest column error of the Float64 analytic Jacobian, relative to the
column's largest finite-difference value. With `LinearInterpolant`,
wavelength states (shift, calibration, solar stretch and velocity) use slopes
smoothed over one node spacing (`interpolant_slope`), so their columns are
compared with differences of the forward model built with `BoxSmoothedLinear`,
whose exact derivative those slopes are.
"""
const ANALYTIC_JACOBIAN_RTOL = 1e-6
"""
Fraction of each state's recipe step used for the reference differences. The
linear interpolants of the solar, gas and emission inputs have kinks at their
nodes; a short step keeps few samples straddling one.
"""
const REFERENCE_STEP_FRACTION = 1e-5
"""
Reference step fraction for states evaluated on kinks. The samples sit within
rounding, about 1e-10 of a grid step, of a node; central differences see the
symmetric slope only with a step far beyond that offset.
"""
const KINK_REFERENCE_STEP_FRACTION = 1e-3
"""Largest column error of the Float32 device Jacobian against the CPU Float64 analytic Jacobian."""
const FLOAT32_JACOBIAN_RTOL = 1e-4

"""
Linear interpolant smoothed with a box of one node spacing on a uniform grid,
held constant outside the grid. Its exact derivative is the slope of
`LinearInterpolant` (`interpolant_slope`), so differences of a forward model
built with it check the wavelength columns of the analytic Jacobian exactly.
"""
struct BoxSmoothedLinear <: IMAPDOAS.SpectralInterpolant end
IMAPDOAS.prepare_interpolant(::BoxSmoothedLinear,grid,lengths,values) = values
IMAPDOAS.stencil_reach(::BoxSmoothedLinear) = (1,2)
IMAPDOAS.interpolant_slope(::BoxSmoothedLinear,args...) = IMAPDOAS.interpolant_slope(LinearInterpolant(),args...)
function IMAPDOAS.interpolant_value(::BoxSmoothedLinear,grid,values,k,f,b)
    v(i) = IMAPDOAS.at_sounding(values,clamp(i,1,length(grid)),b)
    half = one(f)/2
    # Average of the interpolant over [u - 1/2, u + 1/2] in node units.
    if f >= half
        a = f-half
        return (1-a)*v(k) + (v(k+1)-v(k))*(1-a^2)/2 + a*v(k+1) + (v(k+2)-v(k+1))*a^2/2
    else
        c = half-f
        return c*v(k-1) + (v(k)-v(k-1))*(1-(1-c)^2)/2 + (1-c)*v(k) + (v(k+1)-v(k))*(1-c)^2/2
    end
end

"""Scheme whose forward model has the exact derivative used for wavelength states of `scheme`."""
slope_reference(scheme) = scheme
slope_reference(::LinearInterpolant) = BoxSmoothedLinear()

"""The same prepared windows, evaluated with interpolation scheme `scheme`."""
with_interpolant(group,::Nothing) = group
with_interpolant(group,scheme) = map(w -> (; w..., interpolant=scheme),group)

"""Whether a state moves the sample wavelengths, so its derivative uses the smoothed slopes."""
wavelength_state(kind) = kind isa Union{Shift,WavelengthCalibration,IMAPDOAS.SolarWavelengthState,ResidualAtmosphericVelocity}

# Sixth-order central differences of the group model D(θ)c + offset(θ).
function reference_jacobian(design!,D,θ,c,steps,affine)
    n, q, b = size(D,1), size(θ,1), size(θ,2)
    p = size(c,1)
    model(x) = (design!(D,x); m = similar(D,n,b); for k in 1:b
                    m[:,k] = view(D,:,1:p,k)*view(c,:,k) .+ (affine ? view(D,:,p+1,k) : zero(view(D,:,1,k))) end; m)
    G = zeros(eltype(D),n,q,b)
    for s in 1:q, k in 1:b
        # A step exactly representable at θ keeps the stencil symmetric.
        h = (θ[s,k] + steps[s]) - θ[s,k]
        shifted(δ) = (x = copy(θ); x[s,k] += δ; model(x)[:,k])
        G[:,s,k] .= (45 .* (shifted(h) .- shifted(-h)) .- 9 .* (shifted(2h) .- shifted(-2h)) .+ (shifted(3h) .- shifted(-3h))) ./ (60h)
    end
    return G
end

"""
Per-state errors of the analytic Jacobian of every group of `scene` on
`backend`, relative to the largest reference value of each column, on measured
channels. The reference is sixth-order central differences of the CPU design,
or, with `reference_scene` (the same setup in Float64), its CPU analytic Jacobian.
With `interpolant`, the windows use that interpolation scheme; `state`
replaces the evaluated state matrix.
"""
function analytic_jacobian_errors(recipe, scene; backend=CPU(), reference_scene=nothing, offset=STATE_OFFSET_FRACTION,
                                  interpolant=nothing, state=nothing)
    errors = Dict{String,Float64}()
    reference = something(reference_scene,scene)
    for (prepared,prepared_base) in zip(scene.groups,reference.groups)
        group, base = with_interpolant(prepared,interpolant), with_interpolant(prepared_base,interpolant)
        args = IMAPDOAS.group_inputs(base,reference,IMAPDOAS.walk_history(eltype(first(base).y));acceptance=IMAPDOAS.DEFAULT_FIT_ACCEPTANCE)
        ids = String[s.id for s in args.states]
        affine = any(IMAPDOAS.requires_affine,group)
        R = eltype(args.y)
        n, p, q, b = size(args.y,1), length(args.linear), length(ids), size(args.y,2)
        # Fixture states can sit on interpolation nodes or layer edges, where
        # the model has kinks; evaluate a little off them unless `offset` is zero.
        θ = isnothing(state) ? clamp.(args.initial .+ offset .* args.steps,args.lo,args.hi) : state
        # Against a Float64 reference both Jacobians see the state rounded to the
        # tested precision, which isolates the arithmetic from the quantization
        # of the state itself (such as a Float32 solar stretch near one).
        isnothing(reference_scene) || (θ = R.(eltype(first(group).y).(θ)))
        reference_designs = IMAPDOAS.window_designs(base,ids,CPU(),1:b)
        reference_design = IMAPDOAS.group_design(reference_designs,base,CPU();affine_offset=affine)
        D = reference_design(zeros(R,n,p+affine,b),θ)
        # Least-squares coefficients make the contracted derivatives realistic.
        c = reduce(hcat,map(1:b) do k
            mask = IMAPDOAS.valid_channel.(args.y[:,k],args.noise[:,k])
            target = args.y[mask,k] .- (affine ? D[mask,p+1,k] : zero(args.y[mask,k]))
            D[mask,1:p,k] \ target
        end)
        # The tested Jacobian, in the scene's precision on `backend`.
        T = eltype(first(group).y)
        put(x) = IMAPDOAS.to_backend(backend,T.(x))
        designs = IMAPDOAS.window_designs(group,ids,backend,1:b)
        design! = IMAPDOAS.group_design(designs,group,backend;affine_offset=affine)
        jacobian! = IMAPDOAS.group_jacobian(designs,group,ids,backend;affine_offset=affine)
        expected = Array(design!(put(zeros(T,n,p+affine,b)),put(θ)))
        Dj, G = put(zeros(T,n,p+affine,b)), put(zeros(T,n,q,b))
        jacobian!(Dj,G,put(θ),put(c))
        @test isequal(Array(Dj),expected)
        Ga = Array(G)
        Gr = if isnothing(reference_scene)
            fraction = iszero(offset) ? KINK_REFERENCE_STEP_FRACTION : REFERENCE_STEP_FRACTION
            reference_jacobian(reference_design,zeros(R,n,p+affine,b),θ,c,fraction .* args.steps,affine)
        else
            Gref = zeros(R,n,q,b)
            IMAPDOAS.group_jacobian(reference_designs,base,ids,CPU();affine_offset=affine)(zeros(R,n,p+affine,b),Gref,θ,c)
            Gref
        end
        mask = IMAPDOAS.valid_channel.(args.y,args.noise)
        for (s,id) in pairs(ids)
            ref = [Gr[i,s,k] for k in 1:b for i in 1:n if mask[i,k]]
            got = [Ga[i,s,k] for k in 1:b for i in 1:n if mask[i,k]]
            scale = maximum(abs,ref)
            errors[id] = max(get(errors,id,0.0),iszero(scale) ? maximum(abs,got) : maximum(abs,got .- ref)/scale)
        end
    end
    return errors
end

# ---------------------------------------------------------------- potassium, SIF and surface paths
export potassium_offset_observation, POTASSIUM_OFFSET_AMPLITUDE

"""Amplitude of the detector offset in `potassium_offset_observation`."""
const POTASSIUM_OFFSET_AMPLITUDE = 0.012

"""
The K I line of `width_observation` with an additive tabulated detector offset
of `POTASSIUM_OFFSET_AMPLITUDE` in the radiance. Returns the table, the inputs
and the offset pattern at the detector wavelengths.
"""
function potassium_offset_observation()
    table,data = width_observation()
    obs = data["red"]
    λ = obs["detector_nm"]
    pattern = sin.(range(0,5π;length=length(λ)))
    table["windows"]["red"]["detector_offsets"] = [Dict("id"=>"instrument_pattern","shape"=>Dict("kind"=>"tabulated","wavelength_nm"=>λ,"values"=>pattern))]
    obs["radiance"] = obs["radiance"] .+ POTASSIUM_OFFSET_AMPLITUDE .* pattern
    return table,data,pattern
end

end # module TestFixtures
