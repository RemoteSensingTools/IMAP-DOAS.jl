using IMAPDOAS, LinearAlgebra, Test
import OptimalEstimationRetrievals as OE
const IBatch = IMAPDOAS
# JET is in the test environment, not in examples/cuda, whose CUDA suites reuse these checks.
Base.find_package("JET") === nothing || @eval import JET
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

# Defers on every backend, so the batched sums also run on CPU matrices.
struct AnyBackendLayerSums <: IBatch.AbstractLayerOptics end
IBatch.defers_layer_sums(::AnyBackendLayerSums,backend,precision,::IBatch.NonScattering,states,nspectra) =
    IBatch.defers_layer_sums(BatchedLayerOptics(),NVIDIA(),Float32,IBatch.NonScattering(),states,nspectra)
IBatch.batched_layer_provider(::AnyBackendLayerSums,::IBatch.AA.AbscoLUT) = true

# Two ABSCO gases with sliding temperature axes and a water-broadener axis.
# Every sounding has its own layers, temperatures, columns, broadeners and
# Doppler-shifted absorption grid. `archived` uses signed OCO layer weights,
# archived O₂ subcolumns and native-band rejection of an empty subcolumn.
# `reflector` (a `ReflectorPressurePolicy`) instead fixes both gases and fits a
# reflecting pressure with its own Met edges; `spiked` puts a narrow spike into
# the dry O₂ cross sections, which the Catmull–Rom lookup undershoots below
# zero beside it. `ripple` perturbs the simulated radiance. `screened = false`
# returns dark scenes as the native reader prepares them, before the batch
# screens their deferred effective O₂ slabs. `curved` gives every Met layer
# of O₂ a curvature (`optical_depth_quadratic/O2`) of
# `CURVED_REFLECTOR_CURVATURE_FRACTION` of its host layer depth. Reflector
# soundings have hydrostatic layer columns, so the virtual slab holds about a
# third of the Met O₂ column, as in the atmosphere. `atmosphere` (a
# `ResidualAtmosphericVelocity` state or `nothing`) adds that state to a
# reflector window, simulated at `reflector_velocity`, and widens the gas grids
# by one node at each end for its Doppler reach.
function batched_optics_scenes(; precision=Float64, table=Float64, nodes=Float64, architecture=IBatch.AA.CPU(),
                               layer_optics=FullLayerOptics(), archived=false, poisoned=false, rounded=false,
                               backend=CPU(), oxygen_layers=(0.,600.),
                               absco_interpolation=IBatch.DEFAULT_ABSCO_INTERPOLATION,
                               reflector=nothing, emission=ApparentSIF(), spiked=false, ripple=SCENE_RIPPLE,
                               screened=true, curved=false, atmosphere=nothing)
    AA = IBatch.AA
    λ = collect(770.0:0.002:770.6)
    detector = λ[21:5:end-20]
    R = [exp(-0.5*((w-d)/0.006)^2) for d in detector, w in λ]
    R ./= sum(R;dims=2)
    # `rounded` stores Float32 table values and nodes at any precision.
    stored(x) = rounded ? Float64(Float32(x)) : x
    ν = stored.(collect(range(1e7/770.7,1e7/769.9;length=241)))
    pressure_grid = [100.,400.,700.,1000.,1150.]
    T_grid = [t + 0.02p for t in (190.,240.,290.,340.), p in pressure_grid]
    broadener = [0.0,0.03]
    lorentz(x,c,γ) = γ^2/((x-c)^2+γ^2)
    oxygen(x,q,t,p) = 1e-24*(1+3q)*((0.4+p/1500)*lorentz(x,12978.5,0.02+p/2e4) +
                                    (0.6+t/600)*lorentz(x,12984.9,0.03+p/3e4))
    water(x,q,t,p) = 1e-22*(1+8q)*(0.5+t/700)*lorentz(x,12981.7,0.025+p/2.5e4)
    function lut(f,mol;table=table,nodes=nodes,architecture=architecture)
        cube = table[stored(f(ν[i],q,T_grid[it,ip],pressure_grid[ip])) for i in eachindex(ν), q in broadener,
                     it in axes(T_grid,1), ip in eachindex(pressure_grid)]
        # One nonfinite O₂ node lies inside every sounding's absorption grid.
        poisoned && mol == "O2" && (cube[120,:,:,:] .= NaN)
        spiked && mol == "O2" && (cube[SPIKE_NODE,1,:,:] .*= SPIKE_FACTOR)
        AA.AbscoLUT(AA.resolve_molecule(mol),-1,nodes.(ν),table.(pressure_grid),table.(T_grid),table.(broadener),
                    cube;architecture)
    end
    spectroscopy(; kw...) = Dict("O2"=>lut(oxygen,"O2";kw...),"H2O"=>lut(water,"H2O";kw...))
    shift = State(:shift,Shift();prior=Uninformative(0.),lower=-15.,upper=15.,step=0.025)
    modes = GasProfile(:modes,"H2O",ProfileModes([300.,700.,1100.],reshape([0.7,-0.4],2,1)))
    oxygen_state = archived ?
        GasProfile(:oxygen,"O2",ArchivedOCOSubcolumns(((0.,0.4),(0.4,1.)));
                   prior=GaussianPrior(PhysicalEstimate(GasReference()),0.5)) :
        State(:oxygen,GasScale();species="O2",pressure_hpa=oxygen_layers,lower=0.,upper=3.,step=0.002)
    pressure_state = isnothing(reflector) ? nothing :
        State(:pressure,ReflectorPressure(reflector);lower=100.,step=1.,
              prior=GaussianPrior(SceneField("prior_mean/pressure"),Specified(REFLECTOR_PRIOR_SIGMA_HPA)))
    w, components = if isnothing(reflector)
        Window(:red;range_nm=(770.04,770.56),reference_nm=770.3,continuum_degree=1,continuum=AfterILS(),
               emission,states=(shift,oxygen_state,modes)), (shift,oxygen_state,modes)
    else
        boundary = (shift,pressure_state,velocity_states(atmosphere)...)
        Window(:red;range_nm=(770.04,770.56),reference_nm=770.3,continuum_degree=1,continuum=AfterILS(),
               emission,states=boundary,fixed_gases=("O2","H2O")), boundary
    end
    gas_step = 0.0015
    gas_reach = isnothing(atmosphere) ? 0.0 : gas_step
    tol = precision === Float32 ? 1e-5 : 1e-8
    model(spectroscopy) = RetrievalModel((w,components...);spectroscopy,absco_interpolation,
                                         algorithm=OE.SafeguardedGaussNewton(max_iter=40,tol=tol))
    recipe = model(spectroscopy())
    # Every variant fits the same radiance, simulated with Float64 host lookups.
    truth = poisoned ? recipe : model(spectroscopy(;table=Float64,nodes=Float64,architecture=AA.CPU()))
    function observation(k)
        telluric, solar_factor = 1 + 2.5e-6*(k-2), 1 - 3e-6*k
        # A stacked reflecting boundary needs one Met layer count per batch.
        layers = isodd(k) && isnothing(reflector) ? 3 : 4
        pressure = (layers == 3 ? [250.,550.,900.] : [150.,420.,680.,950.]) .+ 10k
        q = (layers == 3 ? [0.002,0.01,0.04] : [0.001,0.006,0.012,0.02]) .* (1+0.1k)
        edges = [50.,285.,550.,815.,1000.] .+ 10k
        dry = isnothing(reflector) ? fill(6e23,layers) .* (1 .+ 0.1 .* (1:layers)) :
            IBatch.dry_molecular_column.(IBatch.hydrostatic_moist_mass.(diff(edges)),q)
        archived && (dry[2] = -0.2*dry[2])
        input = Dict{String,Any}("wavelength_nm"=>λ,"detector_nm"=>detector,"response"=>R,
            "absorption_wavelength_nm"=>collect(769.98-gas_reach:gas_step:770.62+gas_reach)[1:end-mod(k,3)] ./ telluric,
            "solar_wavelength_nm"=>λ ./ (telluric*solar_factor),"solar"=>ones(length(λ)),
            "pressure_hpa"=>pressure,"temperature_k"=>210 .+ 0.07 .* pressure .+ 3k,"dry_air_column"=>dry,
            "prior_vmr/O2"=>fill(0.2095,layers),"prior_vmr/H2O"=>q,"broadener_vmr/O2"=>q,"broadener_vmr/H2O"=>q,
            "incident_airmass"=>1.2+0.1k,"viewing_airmass"=>1.05+0.02k,"telluric_doppler_factor"=>telluric,
            "solar_doppler_factor"=>solar_factor,"noise_sigma"=>fill(2e-4,length(detector)))
        if !isnothing(reflector)
            surface = last(edges)
            merge!(input,Dict("pressure_edges_hpa"=>edges,"surface_pressure_hpa"=>surface,
                              "near_surface_specific_humidity"=>last(q),"prior_mean/pressure"=>surface,
                              "prior_upper/pressure"=>IBatch.reflector_limit(pressure_state.kind,surface)))
        end
        if archived
            # No level of the fourth sounding lies above 0.4 of its bottom level.
            levels = k == 4 ? [450.,600.,800.,1000.] : pressure .+ 5
            merge!(input,Dict("oco_atmosphere"=>"oco_v42_4","oco_full_level_pressure_hpa"=>levels,"native_band"=>1))
        end
        return input
    end
    function scene(k)
        input = observation(k)
        if curved
            dark = Dict("radiance"=>zeros(length(detector)))
            depth = only(only(prepare(truth,Dict("red"=>merge(input,dark))).groups)).reflector_layer_depth
            input["optical_depth_quadratic/O2"] =
                TestFixtures.CURVED_REFLECTOR_CURVATURE_FRACTION .* depth[:,1:length(input["pressure_hpa"])]
        end
        screened || return IBatch.read_sounding(Dict("windows/red"=>merge(input,Dict("radiance"=>zeros(length(detector))))),
            recipe,precision,k,1,IBatch.prepare_sources(recipe,recipe.spectroscopy,backend;layer_optics);sounding_id=k)
        try
            radiance = zeros(length(detector))
            if !poisoned
                reference = prepare(truth,Dict("red"=>merge(input,Dict("radiance"=>radiance))))
                nonlinear = !isnothing(reflector) ? [0.4k,reflector_truth(input,k),reflector_velocity(atmosphere,k)...] :
                            archived ? [0.4k,0.95+0.02k,1.03,0.1] : [0.4k,0.95+0.02k,0.1]
                modeled = simulate(reference,SCENE_LINEAR_STATE,nonlinear)
                radiance = modeled .+ ripple .* sin.(1.3 .* eachindex(modeled) .+ k)
            end
            return prepare(recipe,Dict("red"=>merge(input,Dict("radiance"=>radiance)));precision,layer_optics,
                           backend,frame=k,footprint=1,sounding_id=k)
        catch err
            err isa IBatch.InvalidSounding || rethrow()
            return SpectralScene((),k,1,Int64(k),UInt64(0),err.reason)
        end
    end
    return recipe, IBatch.SpectralScene[scene(k) for k in 1:5]
end

windows_of(scenes) = [only(only(s.groups)) for s in scenes if s.status === :ready]

"""Amplitude of the sinusoidal perturbation of the simulated radiance of `batched_optics_scenes`."""
const SCENE_RIPPLE = 2e-4
"""Linear coefficients (continuum and SIF) of the radiance simulated by `batched_optics_scenes`."""
const SCENE_LINEAR_STATE = [0.9,-0.03,0.01]
"""Table node of the dry O₂ spike of `batched_optics_scenes(; spiked=true)`, inside every absorption grid."""
const SPIKE_NODE = 100
"""Factor of that spike: its Catmull–Rom undershoot makes the neighbouring cross sections negative."""
const SPIKE_FACTOR = 100
"""
Simulated reflector pressure of sounding `k` below its upper bound (hPa): an
effective O₂ path (upper bound 1.3 times the surface) lies in the lowest Met
layer for the first two soundings and in the virtual layer for the others, a
physical reflector (upper bound at the surface) from the third Met layer to
near the surface.
"""
const REFLECTOR_TRUTH_DEPTHS_HPA = (400.,320.,200.,60.,25.)
"""Prior σ of the reflector pressure of `batched_optics_scenes` (hPa), centred on the Met surface."""
const REFLECTOR_PRIOR_SIGMA_HPA = 300.0
reflector_truth(input,k) = input["prior_upper/pressure"] - REFLECTOR_TRUTH_DEPTHS_HPA[k]
"""Bound (m/s) of the residual atmospheric velocity `REFLECTOR_ATMOSPHERE`: its Doppler reach, 0.77 pm at 770 nm, lies within the one added gas node of 1.5 pm."""
const REFLECTOR_VELOCITY_BOUND_M_S = 300.0
"""Its magnitude (m/s) in the soundings of the checks, alternating in sign: 0.64 pm at 770 nm, a seventh of the Lorentz half width of the simulated O₂ lines."""
const REFLECTOR_VELOCITY_M_S = 250.0
const REFLECTOR_ATMOSPHERE = State(:atmosphere,ResidualAtmosphericVelocity();prior=Uninformative(0.),
                                   lower=-REFLECTOR_VELOCITY_BOUND_M_S,upper=REFLECTOR_VELOCITY_BOUND_M_S)
"""The atmospheric velocity state of a reflector window and its values in sounding `k`: none without one."""
velocity_states(::Nothing) = ()
velocity_states(state::State) = (state,)
reflector_velocity(::Nothing,k) = ()
reflector_velocity(::State,k) = (REFLECTOR_VELOCITY_M_S*(-1)^k,)

# Device sums against host layer depths of the same soundings. A Float32
# table is compared with the host evaluation of its stored values in Float64.
# `oxygen_layers = nothing` scales the whole O₂ column, one weight column.
function check_layer_sums(backend; precision=Float64, table=precision, archived=false,
                          architecture=IBatch.AA.CPU(), rtol, oxygen_layers=(0.,600.),
                          absco_interpolation=IBatch.DEFAULT_ABSCO_INTERPOLATION)
    rounded = table === Float32
    _, host = batched_optics_scenes(;archived,rounded,oxygen_layers,absco_interpolation)
    _, deferred = batched_optics_scenes(;precision,table,nodes=table,archived,architecture,rounded,oxygen_layers,
                                        layer_optics=AnyBackendLayerSums(),absco_interpolation)
    hosts, sums = windows_of(host), windows_of(deferred)
    @test all(w -> w.fixed isa IBatch.DeferredLayerSums,sums) && all(w -> w.fixed isa Vector{Float64},hosts)
    rows = maximum(w -> length(w.absorption_wavelength_nm),hosts)
    fixed, coefficients = IBatch.batched_layer_sums([w.fixed for w in sums],rows,precision,backend)
    @test eltype(fixed) === eltype(coefficients) === precision
    expected_fixed = IBatch.stack_columns(Float64,[w.fixed for w in hosts])
    expected = IBatch.stack_layers(Float64,[w.coefficients for w in hosts],rows)
    scale, fixed_scale = maximum(abs,expected), maximum(abs,expected_fixed)
    error = maximum(abs,Array(coefficients) .- expected)/scale
    @test error <= rtol
    @test maximum(abs,Array(fixed) .- expected_fixed) <= rtol*fixed_scale
    # Padding beyond each sounding's own grid stays zero.
    @test all(iszero(Array(fixed)[length(w.absorption_wavelength_nm)+1:end,k]) for (k,w) in pairs(hosts))
    # A window fitted on its own resolves the same sums on the host.
    resolved = IBatch.resolve_layer_sums(first(sums),backend)
    @test resolved.coefficients isa Matrix{precision} && resolved.fixed isa Vector{precision}
    @test maximum(abs,resolved.coefficients .- first(hosts).coefficients) <= rtol*scale
    # Dropping a state keeps the remaining columns and the fixed depth.
    kept = [1,3]
    subset = IBatch.select_state_columns(first(sums).coefficients,kept)
    f, c = IBatch.batched_layer_sums([subset],length(first(hosts).absorption_wavelength_nm),precision,backend)
    @test maximum(abs,Array(c)[:,:,1] .- first(hosts).coefficients[:,kept]) <= rtol*scale
    @test maximum(abs,vec(Array(f)) .- first(hosts).fixed) <= rtol*fixed_scale
    return error
end

# Stacked fits of deferred windows reproduce the fits of host layer optics.
# Float32 device fits are compared with CPU Float64 fits of host layer optics:
# the host Float32 lookup itself differs from those by more than the device sums.
function check_layer_sum_fits(backend; precision=Float64, table=Float64, archived=false,
                              architecture=IBatch.AA.CPU(), tol)
    rounded = table === Float32
    exact = precision === Float64
    # The fitted precision sets the convergence tolerance of the recipe.
    _, host = batched_optics_scenes(;precision=Float64,archived,rounded)
    recipe, deferred = batched_optics_scenes(;precision,table,nodes=table,archived,architecture,rounded,
                                             layer_optics=AnyBackendLayerSums())
    @test [s.status for s in deferred] == [s.status for s in host]
    reference = IBatch.retrieve_chunk(recipe,host,exact ? backend : CPU())
    chunked = IBatch.retrieve_chunk(recipe,deferred,backend)
    # A scene fitted on its own resolves its deferred sums first.
    single = IBatch.retrieve_chunk(recipe,deferred[1:1],backend;batch_size=1)
    if exact
        compare_stacked(chunked,reference;tol)
        compare_stacked(single,reference[1:1];tol)
    else
        compare_precisions(chunked,reference,recipe;tol)
        compare_precisions(single,reference[1:1],recipe;tol)
    end
end

# Float32 rounding moves the state of a fit that converged in both precisions
# by less than this many posterior σ in these fixtures (largest seen: 0.014σ).
const PRECISION_STATE_EPSILON = 0.02
# Status mismatches allowed in one chunk; more would be systematic.
const MAX_STATUS_MISMATCHES = 1

# A Float32 fit may end `no_descent` where the Float64 fit converged: its cost
# cannot resolve the last step (see the retrieval guide). Such a fit must be
# accepted by the recipe's policy only because its remaining step is small;
# its state may then differ from the Float64 optimum by at most that step plus
# the rounding of a converged fit. The Float64 reference must be converged
# within its own stopping rule, √d² ≤ √(tol·s) for all s states.
function compare_precisions(chunked,reference,recipe;tol)
    worst = 0.0
    mismatches = 0
    for (groups,expected) in zip(chunked,reference)
        @test length(groups) == length(expected)
        for (group,ref) in zip(groups,expected), (fit,base) in zip(group.fits,ref.fits)
            @test fit.mask == base.mask && fit.names == base.names
            sd = sqrt.(diag(base.covariance))
            difference = maximum(abs,(fit.state-base.state)./sd)
            if fit.solver_status == base.solver_status
                worst = max(worst,difference)
                continue
            end
            mismatches += 1
            @test fit.solver_status == OE.BatchNoDescent && base.solver_status == OE.BatchConverged
            @test fit.newton_decrement <= recipe.acceptance.policy.bound
            @test fit.accepted && base.accepted
            @test difference <= fit.newton_decrement + PRECISION_STATE_EPSILON
            @test base.newton_decrement <= sqrt(recipe.algorithm.tol * length(fit.names))
        end
    end
    @test mismatches <= MAX_STATUS_MISMATCHES
    @test worst <= tol
    return worst
end

function check_layer_sum_failures(backend; architecture=IBatch.AA.CPU())
    @test_throws "invalid optical_depth/O2" batched_optics_scenes(;poisoned=true)
    _, deferred = batched_optics_scenes(;poisoned=true,architecture,layer_optics=AnyBackendLayerSums())
    sums = [w.fixed for w in windows_of(deferred)]
    # The message names the gas, window and sounding.
    @test_throws "invalid optical_depth/O2 in red of sounding 1 (frame 1, footprint 1)" IBatch.batched_layer_sums(
        sums,maximum(s -> s.samples,sums),Float64,backend)
end

device_leaves(x::AbstractArray,out) = push!(out,x)
device_leaves(x::Union{Tuple,NamedTuple},out) = (foreach(v -> device_leaves(v,out),values(x)); out)
device_leaves(x,out) = out

# A Float32 stacked design of deferred windows holds only Float32 values and
# integer indices, from the spectroscopy table to the detector basis, and
# its evaluation infers a concrete Float32 result, whether its batches are
# stacked anew or written into a fitting task's reused staging (`ChunkStaging`).
function check_device_precision(backend; architecture=IBatch.AA.CPU(), opt=nothing)
    _, scenes = batched_optics_scenes(;precision=Float32,table=Float32,nodes=Float32,architecture,rounded=true,
                                      layer_optics=AnyBackendLayerSums())
    ws = windows_of(scenes)
    _, states = IBatch.layout((first(ws),))
    ids = String[s.id for s in states]
    sums = [w.fixed for w in ws]
    rows = maximum(s -> s.samples,sums)
    fixed, coefficients = @inferred IBatch.batched_layer_sums(sums,rows,Float32,backend)
    @test eltype(fixed) === eltype(coefficients) === Float32
    for gas in first(sums).gases
        @test eltype(gas.provider.σ) === eltype(gas.provider.ν) === Float32
        @test gas.stencil isa Union{IBatch.AA.LinearSpectralStencil{Float32},IBatch.AA.CatmullRomSpectralStencil{Float32}}
        @test eltype(gas.stencil.lower) === Int32 && gas.data isa IBatch.AA.AbscoCornerWeights{Float32}
    end
    response = IBatch.shared_response!(IdDict{Any,Any}(),backend,first(ws))
    θ = IBatch.to_backend(backend,repeat(Float32[0.4,1.0,0.1],1,length(ws)))
    @test length(ids) == size(θ,1)
    # The staging a chunk fit looks up for this window and working precision.
    staging = IBatch.ChunkStaging(backend)
    for staged in (IBatch.NO_STAGING,IBatch.window_staging(staging,first(ws).window.id,eltype(first(ws).λ)))
        design = IBatch.stacked_window_design(ws,ids,backend,response;staged)
        leaves = device_leaves(design.work,device_leaves(design.arrays,Any[]))
        @test all(a -> eltype(a) === Float32 || eltype(a) <: Integer,leaves)
        @test design.kernel.spectral.grid_center_nm isa Float32 && design.kernel.spectral.half_width isa Float32
        @test eltype(@inferred design(θ)) === Float32
        opt === nothing || opt(design,θ,fixed,coefficients,first(sums))
    end
    IBatch.release!(staging)
    return nothing
end

# JET checks of the device design and of one provider's layer-sum launch. They
# are defined only where the test environment loads JET; `@eval` defers the
# macro until then. The batch groups gases by provider at run time, so each
# provider's launch, not the grouping, is the concrete call.
isdefined(@__MODULE__,:JET) && @eval function device_precision_opt(design,θ,fixed,coefficients,sum)
    JET.@test_opt target_modules=(IBatch,) design(θ)
    gas = first(sum.gases)
    put(x) = IBatch.device_copy(IBatch.model_backend(fixed),x)
    batch = IBatch.AA.batch_stencils([gas.stencil])
    stencils = (; stencil=IBatch.Adapt.adapt(IBatch.model_backend(fixed),batch),
                  nodes=[IBatch.AA.stencil_node_range(gas.stencil)], lengths=put(Int32[sum.samples]))
    entries = [(Int32(1),gas,Int32(1))]
    # Samples × (fixed depth, one column per state) × soundings, as the batch accumulates them.
    depths = similar(fixed,(size(fixed,1),1+size(coefficients,2),size(fixed,2)))
    JET.@test_opt target_modules=(IBatch,) IBatch.accumulate_layer_sums!(depths,gas.provider,entries,stencils)
    return nothing
end

# The production path: `BatchedLayerOptics` on NVIDIA with Float32 GPU tables
# whose Float64 nodes are shared through the run's node cache, so both gases of
# a sounding share one spectral stencil.
function production_layer_scenes(backend; architecture)
    return batched_optics_scenes(;precision=Float32,table=Float32,nodes=Float64,architecture,rounded=true,
                                 layer_optics=BatchedLayerOptics(),backend)
end

function check_production_layer_sums(backend; architecture, rtol, tol)
    _, host = batched_optics_scenes(;rounded=true)
    recipe, deferred = production_layer_scenes(backend;architecture)
    ws, hosts = windows_of(deferred), windows_of(host)
    @test all(w -> w.fixed isa IBatch.DeferredLayerSums,ws)
    @test all(w -> length(w.fixed.gases) == 2 && w.fixed.gases[1].stencil.lower === w.fixed.gases[2].stencil.lower,ws)
    rows = maximum(w -> length(w.absorption_wavelength_nm),hosts)
    fixed, coefficients = IBatch.batched_layer_sums([w.fixed for w in ws],rows,Float32,backend)
    expected = IBatch.stack_layers(Float64,[w.coefficients for w in hosts],rows)
    expected_fixed = IBatch.stack_columns(Float64,[w.fixed for w in hosts])
    @test maximum(abs,Array(coefficients) .- expected) <= rtol*maximum(abs,expected)
    @test maximum(abs,Array(fixed) .- expected_fixed) <= rtol*maximum(abs,expected_fixed)
    compare_precisions(IBatch.retrieve_chunk(recipe,deferred,backend),IBatch.retrieve_chunk(recipe,host,CPU()),recipe;tol)
    # A Float64 device run keeps host layer optics.
    _, exact = batched_optics_scenes(;table=Float32,nodes=Float64,architecture,rounded=true,
                                     layer_optics=BatchedLayerOptics(),backend)
    @test all(w -> w.fixed isa Vector{Float64},windows_of(exact))
    return nothing
end

# Public retrievals resolve deferred sums, including a potassium template, and
# leave scenes without deferred sums untouched.
function check_scene_resolution(backend; precision=Float64, tol=SCENE_RESOLUTION_TOLERANCE, kw...)
    recipe, deferred = batched_optics_scenes(;precision,layer_optics=AnyBackendLayerSums(),kw...)
    # CPU Float64 fits of host layer optics of the same stored table values.
    _, host = batched_optics_scenes(;rounded=get(kw,:rounded,false))
    @test (@inferred IBatch.resolve_layer_sums(host[1],backend)) === host[1]
    scene = deferred[1]
    w = only(only(scene.groups))
    templated = (; w..., potassium_template=w)
    with_template = SpectralScene(IBatch.PreparedWindowGroups([(templated,)],precision),scene.frame,scene.footprint,
                                  scene.sounding_id,scene.quality_flag,scene.status,scene.is_fire)
    resolved = only(only(IBatch.resolve_layer_sums(with_template,backend).groups))
    @test resolved.fixed isa Vector{precision} && resolved.potassium_template.fixed isa Vector{precision}
    @test resolved.coefficients == resolved.potassium_template.coefficients
    expected = retrieve(recipe,host[1];backend=CPU())
    for fits in (retrieve(recipe,scene;backend),first(retrieve_batch(recipe,deferred[1:2];backend)))
        for (group,ref) in zip(fits,expected), (fit,base) in zip(group.fits,ref.fits)
            @test fit.status === base.status
            @test maximum(abs,(fit.state-base.state)./sqrt.(diag(base.covariance))) <= tol
        end
    end
end

"""Largest state difference, in posterior σ, of a resolved deferred scene from host layer optics."""
const SCENE_RESOLUTION_TOLERANCE = 1e-6

# Reflector pressures (hPa) at which the cut is checked in a window with Met
# edges `e` (four Met layers, then the effective O₂ edge if any): an interior
# edge, mid lowest Met layer, the Met surface, mid virtual layer and the upper
# bound of the state (the last edge; the Met surface for a physical reflector).
reflector_test_pressures(e) =
    unique([e[3],(e[4]+e[5])/2,e[5],(e[5]+last(e))/2,last(e)])

# The stacked design and analytic Jacobian of prepared windows `ws`, and the
# Jacobian columns of the reflector pressure and, if fitted, the atmospheric velocity.
function stacked_reflector_design(ws,backend)
    _, states = IBatch.layout((first(ws),))
    ids = String[s.id for s in states]
    design = IBatch.stacked_window_design(ws,ids,backend,IBatch.shared_response!(IdDict{Any,Any}(),backend,first(ws)))
    jacobian! = IBatch.group_jacobian((design,),(first(ws),),ids,backend)
    return design, jacobian!, findall(in(("pressure","atmosphere")),ids)
end

# Stacked state matrices of `reflector_test_pressures`: shift `0.4k`, pressure
# `P[k]` and the `reflector_velocity` of the window's `atmosphere` state.
reflector_states(ws,::Type{T},atmosphere=nothing) where T =
    [stack(T[0.4k,reflector_test_pressures(ws[k].reflector_edges_hpa)[min(j,end)],reflector_velocity(atmosphere,k)...]
           for k in eachindex(ws)) for j in 1:5]

# τ(p), the stacked design and its Jacobian `columns` at state θ.
function reflector_optics(design,jacobian!,columns,θ,backend)
    T = eltype(θ)
    put(x) = IBatch.to_backend(backend,x)
    block = Array(design(put(θ)))
    depth = Array(design.work.depth)
    n, p, b = size(block)
    c = repeat(T.(SCENE_LINEAR_STATE)[1:p],1,b)
    D, G = put(zeros(T,n,p,b)), put(zeros(T,n,size(θ,1),b))
    jacobian!(D,G,put(θ),put(c))
    return (; depth, block, jacobian=Array(G)[:,columns,:])
end

# Relative to the largest reference value; absolute where the reference is zero.
relative_error(a,b) = (scale = maximum(abs,b); maximum(abs,a .- b)/(iszero(scale) ? one(scale) : scale))
# The same for each Jacobian column (states of different units) of `n × states × soundings` arrays.
column_error(a,b) = maximum(j -> relative_error(view(a,:,j,:),view(b,:,j,:)),axes(b,2))
optics_error(got,want) = (; depth=relative_error(got.depth,want.depth), block=relative_error(got.block,want.block),
                           jacobian=column_error(got.jacobian,want.jacobian))

# Deferred reflecting layers against host layer optics of the same soundings:
# the layers the device builds, their single-window resolution and selection,
# and the optical depth, design and pressure Jacobian of stacked designs at
# layer edges, inside layers, in the virtual layer and at the upper bound.
# With an `atmosphere` velocity state, at which the reflecting layers, the
# virtual layer and the surface column are sampled, also its Jacobian column.
# The deferred design is compared with a host design of its own precision, so
# only the layer depths differ.
function check_reflector_layer_sums(backend; precision=Float64, table=precision, architecture=IBatch.AA.CPU(),
                                    reflector, emission, rtol, curved=false, atmosphere=nothing)
    rounded = table === Float32
    _, host = batched_optics_scenes(;rounded,reflector,emission,curved,atmosphere)
    _, host_t = batched_optics_scenes(;precision,rounded,reflector,emission,curved,atmosphere)
    _, deferred = batched_optics_scenes(;precision,table,nodes=table,architecture,rounded,reflector,emission,curved,backend,
                                        atmosphere,layer_optics=AnyBackendLayerSums())
    hosts, hosts_t, ws = windows_of(host), windows_of(host_t), windows_of(deferred)
    @test length(ws) == length(hosts) == 5
    @test all(w -> w.fixed isa IBatch.DeferredLayerSums && w.reflector_layer_depth isa IBatch.DeferredLayerSums,ws)
    # Edges and curvature are scene inputs, identical on both paths.
    @test all(d.reflector_edges_hpa == h.reflector_edges_hpa && d.reflector_layer_curvature == h.reflector_layer_curvature
              for (d,h) in zip(ws,hosts_t))
    @test !curved || all(w -> any(!iszero,w.reflector_layer_curvature),ws)
    rows = maximum(w -> length(w.absorption_wavelength_nm),hosts)
    batch = IBatch.batched_layer_sums([w.fixed for w in ws],rows,precision,backend)
    expected = IBatch.stack_layers(Float64,[w.reflector_layer_depth for w in hosts],rows)
    @test eltype(batch.reflector) === precision && size(batch.reflector) == size(expected)
    error = relative_error(Array(batch.reflector),expected)
    @test error <= rtol
    # Under a fitted boundary every gas is fixed (`validate_window`), so all
    # absorption is in the reflecting layers and none in the fixed depth.
    @test all(iszero,Array(batch.fixed)) && all(w -> all(iszero,w.fixed),hosts)
    # A window fitted on its own resolves the same layers and surface column.
    resolved = IBatch.resolve_layer_sums(first(ws),backend)
    @test resolved.reflector_layer_depth isa Matrix{precision}
    @test relative_error(resolved.reflector_layer_depth,first(hosts).reflector_layer_depth) <= rtol
    surface = get(first(hosts),:surface_optical_depth,nothing)
    isnothing(surface) || @test relative_error(resolved.surface_optical_depth,surface) <= rtol
    # Dropping the shift state keeps every reflecting layer.
    kept = IBatch.select_state_columns(first(ws).fixed,[2])
    @test relative_error(Array(IBatch.batched_layer_sums([kept],rows,precision,backend).reflector)[:,:,1],
                         expected[:,:,1]) <= rtol
    # Stacked designs at the test pressures.
    device, host_design = stacked_reflector_design(ws,backend), stacked_reflector_design(hosts_t,backend)
    worst = (; depth=0.0, block=0.0, jacobian=0.0)
    for θ in reflector_states(hosts_t,precision,atmosphere)
        got, want = reflector_optics(device...,θ,backend), reflector_optics(host_design...,θ,backend)
        worst = map(max,worst,optics_error(got,want))
    end
    @test worst.depth <= rtol && worst.block <= rtol && worst.jacobian <= rtol
    return (; layers=error, worst...)
end

# The analytic pressure Jacobian of a stacked deferred design equals central
# differences of the design at the test pressures, including layer edges,
# where the analytic derivative takes the symmetric half slopes; so does the
# Jacobian of an `atmosphere` velocity state.
function check_reflector_derivative(backend; reflector, emission, curved=false, architecture=IBatch.AA.CPU(),
                                    atmosphere=nothing)
    _, deferred = batched_optics_scenes(;reflector,emission,curved,architecture,backend,atmosphere,
                                        layer_optics=AnyBackendLayerSums())
    ws = windows_of(deferred)
    design, jacobian!, columns = stacked_reflector_design(ws,backend)
    group = IBatch.group_design((design,),(first(ws),),backend)
    worst = 0.0
    for θ in reflector_states(ws,Float64,atmosphere)
        analytic = reflector_optics(design,jacobian!,columns,θ,backend).jacobian
        n, p, b = size(design(IBatch.to_backend(backend,θ)))
        c = repeat(SCENE_LINEAR_STATE[1:p],1,b)
        # The test pressures sit exactly on the edges, so a short symmetric
        # step straddles each kink without the rounding offset of a node.
        steps = [state.step for state in last(IBatch.layout((first(ws),)))] .* TestFixtures.REFERENCE_STEP_FRACTION
        put(x) = IBatch.to_backend(backend,x)
        reference = reference_jacobian((D,x) -> copyto!(D,Array(group(put(D),put(x)))),zeros(n,p,b),θ,c,steps,false)[:,columns,:]
        worst = max(worst,column_error(analytic,reference))
    end
    @test worst <= ANALYTIC_JACOBIAN_RTOL
    return worst
end

"""
Largest error, in posterior σ, of the reflector pressure of a noise-free
Float64 deferred retrieval after its prior pull. Gauss–Newton converges
quadratically without residual, so the fits end far inside their stopping
rule (largest seen: 4e-10 σ).
"""
const REFLECTOR_RECOVERY_SIGMA = 1e-6
"""
The same for a noise-free Float32 device retrieval: its cost resolves the
state to about sqrt(2 eps χ²) posterior σ (see `compare_precisions`), so the
bound is that of Float32 states that converged in both precisions
(`PRECISION_STATE_EPSILON`; largest seen here on the L40S: 4.2e-3 σ).
"""
const REFLECTOR_RECOVERY_SIGMA_FLOAT32 = PRECISION_STATE_EPSILON

# A stacked retrieval of deferred windows recovers the simulated reflector
# pressure from noise-free radiances, from the lowest Met layer to the
# virtual layer (or the surface), and matches the fit of host layer optics
# (Float32 device fits: CPU Float64 fits, see `compare_precisions`).
# Without noise the optimal estimate differs from the truth only by the prior
# pull Ŝ Sₐ⁻¹ (xₐ − x): only the pressure has a prior, centred on the Met
# surface, so the pull is Ŝ_pp (p_surface − p_true)/σₐ².
function check_reflector_fits(backend; reflector, emission, tol, curved=false, precision=Float64, table=precision,
                              architecture=IBatch.AA.CPU(), recovery=REFLECTOR_RECOVERY_SIGMA)
    rounded = table === Float32
    recipe, deferred = batched_optics_scenes(;precision,table,nodes=table,architecture,rounded,reflector,emission,curved,
                                             backend,ripple=0.0,layer_optics=AnyBackendLayerSums())
    _, host = batched_optics_scenes(;rounded,reflector,emission,curved,ripple=0.0)
    fits = IBatch.retrieve_chunk(recipe,deferred,backend)
    if precision === Float64
        compare_stacked(fits,IBatch.retrieve_chunk(recipe,host,backend);tol)
    else
        compare_precisions(fits,IBatch.retrieve_chunk(recipe,host,CPU()),recipe;tol)
    end
    worst = 0.0
    for (k,(groups,w)) in enumerate(zip(fits,windows_of(deferred)))
        fit = only(only(groups).fits)
        # A Float32 fit may stop `no_descent` within its acceptance bound (`compare_precisions`).
        @test precision === Float64 ? fit.status === :converged : fit.accepted
        e, j = w.reflector_edges_hpa, findfirst(==("pressure"),fit.names)
        truth = last(e) - REFLECTOR_TRUTH_DEPTHS_HPA[k]
        variance = fit.covariance[j,j]
        pull = variance*(e[5]-truth)/REFLECTOR_PRIOR_SIGMA_HPA^2
        worst = max(worst,abs(fit.state[j]-truth-pull)/sqrt(variance))
    end
    @test worst <= recovery
    return worst
end

# A negative effective O₂ slab rejects a deferred sounding as it rejects a host
# one: during dictionary preparation, and in a stream of prepared scenes,
# where the batch screens the slabs before fitting and only the failing
# scenes are replaced.
function check_reflector_screening(backend; precision=Float64, table=precision, architecture=IBatch.AA.CPU())
    path = IBatch.EffectiveOxygenPath()
    rounded = table === Float32
    deferred_scenes(; kw...) = batched_optics_scenes(;precision,table,nodes=table,architecture,rounded,reflector=path,backend,
                                                     layer_optics=AnyBackendLayerSums(),kw...)[2]
    _, host = batched_optics_scenes(;reflector=path,spiked=true)
    deferred = deferred_scenes(;spiked=true)
    negative = IBatch.NEGATIVE_EFFECTIVE_OXYGEN.reason
    @test all(s -> s.status === negative,host) && all(s -> s.status === negative,deferred)
    raw(spiked) = deferred_scenes(;spiked,screened=false)
    scenes = [raw(true)[1:2]; raw(false)[3:5]]
    @test all(s -> s.status === :ready,scenes)
    delivered = Any[]
    chunk = (; size=5, screen=s -> IBatch.screen_deferred_scenes(s,backend), fit=s -> [x.status for x in s])
    IBatch.stream_chunks(push -> foreach(push,scenes),x -> push!(delivered,x),chunk)
    @test [first(d).status for d in delivered] == [last(d) for d in delivered] == [negative,negative,:ready,:ready,:ready]
    @test [first(d).sounding_id for d in delivered] == 1:5
    # Rejected scenes pass through, and a batch without a negative slab is returned as it is.
    @test [s.status for s in IBatch.screen_deferred_scenes([host[1:1]; scenes],backend)] ==
          [negative,negative,negative,:ready,:ready,:ready]
    clean = raw(false)
    @test IBatch.screen_deferred_scenes(clean,backend) === clean
end

@testset "Batched layer sums" begin
    @test IBatch.LAYER_OPTICS["batched_layer_sums"] === BatchedLayerOptics()
    # Only Float32 device fits of one spectrum defer, and only to Float32 GPU tables.
    batched, nonscattering = BatchedLayerOptics(), IBatch.NonScattering()
    @test !IBatch.defers_layer_sums(batched,CPU(),Float32,nonscattering,(),1)
    @test IBatch.defers_layer_sums(batched,NVIDIA(),Float32,nonscattering,(),1)
    @test !IBatch.defers_layer_sums(batched,NVIDIA(),Float64,nonscattering,(),1)
    @test !IBatch.defers_layer_sums(batched,NVIDIA(),Float32,nonscattering,(),2)
    @test !IBatch.batched_layer_provider(batched,IBatch.PreparedDepth())
    AA = IBatch.AA
    small(T) = AA.AbscoLUT(7,-1,collect(1.0:4.0),T[1,2],ones(T,2,2),T[0],ones(T,4,1,2,2);architecture=AA.CPU())
    @test !IBatch.batched_layer_provider(batched,small(Float32))
    @test !IBatch.batched_layer_provider(batched,small(Float64))
    @test IBatch.layer_sum_node_wavenumbers(small(Float32)) == collect(1.0:4.0)
    # Float32 nodes are refused or reported when exact lookups would read them.
    staged = Dict("O2"=>AA.AbscoLUT(7,-1,Float32.(1:4),Float32[1,2],ones(Float32,2,2),Float32[0],ones(Float32,4,1,2,2);
                                    architecture=AA.CPU()))
    @test IBatch.float32_table_nodes(staged["O2"]) && !IBatch.float32_table_nodes(small(Float32))
    @test_throws "store Float32 node wavenumbers" IBatch.check_table_nodes(ErrorTableNodes(),staged,Float64,FullLayerOptics())
    @test_throws "batched device layer sums" IBatch.check_table_nodes(ErrorTableNodes(),staged,Float32,batched)
    @test_logs (:warn,r"Float32 node wavenumbers") IBatch.check_table_nodes(WarnTableNodes(),staged,Float64,FullLayerOptics())
    @test isnothing(IBatch.check_table_nodes(ErrorTableNodes(),staged,Float32,FullLayerOptics()))
    @test isnothing(IBatch.check_table_nodes(AllowTableNodes(),staged,Float64,FullLayerOptics()))
    cpu = CPU()
    # Each branch of the sums once: Catmull–Rom partial O₂ layers, signed
    # archived weights, the whole O₂ column (one weight column), and below the
    # linear stencil in Float32.
    check_layer_sums(cpu; rtol=1e-12)
    check_layer_sums(cpu; archived=true, rtol=1e-12)
    check_layer_sums(cpu; oxygen_layers=nothing, rtol=1e-12)
    # Repeats across stencils and precisions.
    extended_tests() do
        check_layer_sums(cpu; rtol=1e-12, absco_interpolation=IBatch.AA.LinearSpectralInterpolation())
        check_layer_sums(cpu; archived=true, rtol=1e-12, absco_interpolation=IBatch.AA.LinearSpectralInterpolation())
        check_layer_sums(cpu; precision=Float32, rtol=2e-6)
    end
    # The fused linear host Float32 lookup rounds the query wavenumbers to the
    # table's type; the node-sum stencils (batched, and the host Catmull–Rom
    # lookup) bracket Float64 queries.
    linear = IBatch.AA.LinearSpectralInterpolation()
    error = check_layer_sums(cpu; precision=Float32, rtol=2e-6, absco_interpolation=linear)
    _, host32 = batched_optics_scenes(;precision=Float32,table=Float32,nodes=Float32,rounded=true,absco_interpolation=linear)
    _, host64 = batched_optics_scenes(;rounded=true,absco_interpolation=linear)
    rounding = maximum(maximum(abs,a.coefficients .- b.coefficients) for (a,b) in zip(windows_of(host32),windows_of(host64))) /
               maximum(maximum(abs,b.coefficients) for b in windows_of(host64))
    @test error < rounding/10
    _, rejected = batched_optics_scenes(;archived=true,layer_optics=AnyBackendLayerSums())
    @test [s.status for s in rejected] == [:ready,:ready,:ready,:empty_oco_subcolumn,:ready]
    check_layer_sum_fits(cpu; tol=1e-8)
    extended_tests(() -> check_layer_sum_fits(cpu; archived=true, tol=1e-8))
    check_layer_sum_failures(cpu)
    # test/float32_purity.jl checks the device precision of a stacked design.
    check_scene_resolution(cpu)
    # A fitted reflecting boundary: an effective O₂ path seen by surface
    # emission, and a physical reflector with apparent emission. The first
    # also fits a residual atmospheric velocity: the deferred layers, virtual
    # layer and surface column on its widened gas grid give the host design
    # and Jacobian columns, and its analytic column the central differences.
    surface_path = (; reflector=IBatch.EffectiveOxygenPath(), emission=SurfaceSIF(), curved=true)
    physical = (; reflector=IBatch.PhysicalReflectorPressure(), emission=ApparentSIF())
    for case in ((; surface_path..., atmosphere=REFLECTOR_ATMOSPHERE),physical)
        check_reflector_layer_sums(cpu; rtol=1e-12, case...)
        check_reflector_derivative(cpu; case...)
    end
    # The effective path reaches from the lowest Met layer into the virtual layer.
    check_reflector_fits(cpu; tol=1e-8, surface_path...)
    check_reflector_screening(cpu)
    extended_tests() do
        check_reflector_fits(cpu; tol=1e-8, physical...)
        check_reflector_layer_sums(cpu; precision=Float32, rtol=2e-6, surface_path...)
    end
end
