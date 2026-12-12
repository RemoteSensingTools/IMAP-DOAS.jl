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
function batched_optics_scenes(; precision=Float64, table=Float64, nodes=Float64, architecture=IBatch.AA.CPU(),
                               layer_optics=FullLayerOptics(), archived=false, poisoned=false, rounded=false,
                               backend=CPU(), oxygen_layers=(0.,600.),
                               absco_interpolation=IBatch.DEFAULT_ABSCO_INTERPOLATION)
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
    w = Window(:red;range_nm=(770.04,770.56),reference_nm=770.3,continuum_degree=1,continuum=AfterILS(),
               emission=ApparentSIF(),states=(shift,oxygen_state,modes))
    tol = precision === Float32 ? 1e-5 : 1e-8
    model(spectroscopy) = RetrievalModel((w,shift,oxygen_state,modes);spectroscopy,absco_interpolation,
                                         algorithm=OE.SafeguardedGaussNewton(max_iter=40,tol=tol))
    recipe = model(spectroscopy())
    # Every variant fits the same radiance, simulated with Float64 host lookups.
    truth = poisoned ? recipe : model(spectroscopy(;table=Float64,nodes=Float64,architecture=AA.CPU()))
    function observation(k)
        telluric, solar_factor = 1 + 2.5e-6*(k-2), 1 - 3e-6*k
        layers = isodd(k) ? 3 : 4
        pressure = (layers == 3 ? [250.,550.,900.] : [150.,420.,680.,950.]) .+ 10k
        q = (layers == 3 ? [0.002,0.01,0.04] : [0.001,0.006,0.012,0.02]) .* (1+0.1k)
        dry = fill(6e23,layers) .* (1 .+ 0.1 .* (1:layers))
        archived && (dry[2] = -0.2*dry[2])
        input = Dict{String,Any}("wavelength_nm"=>λ,"detector_nm"=>detector,"response"=>R,
            "absorption_wavelength_nm"=>collect(769.98:0.0015:770.62)[1:end-mod(k,3)] ./ telluric,
            "solar_wavelength_nm"=>λ ./ (telluric*solar_factor),"solar"=>ones(length(λ)),
            "pressure_hpa"=>pressure,"temperature_k"=>210 .+ 0.07 .* pressure .+ 3k,"dry_air_column"=>dry,
            "prior_vmr/O2"=>fill(0.2095,layers),"prior_vmr/H2O"=>q,"broadener_vmr/O2"=>q,"broadener_vmr/H2O"=>q,
            "incident_airmass"=>1.2+0.1k,"viewing_airmass"=>1.05+0.02k,"telluric_doppler_factor"=>telluric,
            "solar_doppler_factor"=>solar_factor,"noise_sigma"=>fill(2e-4,length(detector)))
        if archived
            # No level of the fourth sounding lies above 0.4 of its bottom level.
            levels = k == 4 ? [450.,600.,800.,1000.] : pressure .+ 5
            merge!(input,Dict("oco_atmosphere"=>"oco_v42_4","oco_full_level_pressure_hpa"=>levels,"native_band"=>1))
        end
        return input
    end
    function scene(k)
        input = observation(k)
        try
            radiance = zeros(length(detector))
            if !poisoned
                reference = prepare(truth,Dict("red"=>merge(input,Dict("radiance"=>radiance))))
                nonlinear = archived ? [0.4k,0.95+0.02k,1.03,0.1] : [0.4k,0.95+0.02k,0.1]
                modeled = simulate(reference,[0.9,-0.03,0.01],nonlinear)
                radiance = modeled .+ 2e-4 .* sin.(1.3 .* eachindex(modeled) .+ k)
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
# its evaluation infers a concrete Float32 result.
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
    design = IBatch.stacked_window_design(ws,ids,backend,IBatch.shared_response!(IdDict{Any,Any}(),backend,first(ws)))
    leaves = device_leaves(design.work,device_leaves(design.arrays,Any[]))
    @test all(a -> eltype(a) === Float32 || eltype(a) <: Integer,leaves)
    @test design.kernel.spectral.grid_center_nm isa Float32 && design.kernel.spectral.half_width isa Float32
    θ = IBatch.to_backend(backend,repeat(Float32[0.4,1.0,0.1],1,length(ws)))
    @test length(ids) == size(θ,1)
    @test eltype(@inferred design(θ)) === Float32
    opt === nothing || opt(design,θ,fixed,coefficients,first(sums))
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
    check_device_precision(cpu; opt=isdefined(@__MODULE__,:JET) ? device_precision_opt : nothing)
    check_scene_resolution(cpu)
end
