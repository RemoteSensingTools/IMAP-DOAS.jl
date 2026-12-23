# Standalone: julia --project=test test/native_oco.jl
# Native OCO ingestion: L1B and Met read independently of the reader, measured
# ILS operators, detector masks and pixel maps, chunked and walking retrievals,
# and the sounding-identified product.
# Set IMAP_OCO_L1B and IMAP_OCO_MET to replay frames 5305–5306, all eight
# footprints of 58704a, against an independent read of its unmodified products.
#
# The native runs use the two recipe types the other native test files share:
# a bounded independent shift and O₂ scale (`shift_oxygen_recipe!`, Float64),
# which the batched solver fits, and the walking shift and water log scale
# (`walking_water_recipe!`, Float32, as in native_sequence_checkpoint.jl).
module NativeOCOCheck
using HDF5: h5open, attributes, API
import IMAPDOAS as I
using IMAPDOAS: read_run, prepare, run_retrieval, read_fit
import IMAPDOAS.RetrievalIO as RIO
import InstrumentOperator
using SparseArrays: SparseMatrixCSC, nonzeros, sparse
using Printf: @sprintf
using Test
import JET
import TOML
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

function check_measured_ils(::Type{T}) where T
    λ, d = T.(1:5), T[2,3]
    R = sparse(T[0.25 0.8 -0.05 0 0; 0 0.4 0.6 0 0])
    x = reshape(T.(1:10),5,2)
    y = zeros(T,2,2)
    op = I.backend_response(I.CPU(),I.MeasuredResponse(),R,λ,d)
    @test op isa InstrumentOperator.CompactVariableKernelInstrument
    @test I.convolve_response!(y,op,x) ≈ R*x
    @test I.backend_response(I.CPU(),I.PreparedResponse(),R,λ,d) === R
    @test_throws DimensionMismatch I.backend_response(I.CPU(),I.MeasuredResponse(),R,λ,d[1:1])
    R[1,1] = T(0.1)
    next = I.backend_response(I.CPU(),I.MeasuredResponse(),R,λ,d)
    @test I.convolve_response!(y,next,x) ≈ R*x
    # The editable design keeps one type: compact on contiguous rows, sparse otherwise.
    R = sparse(T[0.25 0.75 0 0 0; 0 0.4 0.6 0 0])
    instrument = I.MeasuredResponse()
    compact = @inferred I.design_response(I.CPU(),instrument,R,λ,d)
    @test compact.operator isa InstrumentOperator.CompactVariableKernelInstrument
    @test I.convolve_response!(y,compact,x) ≈ R*x
    R[1,1] = T(0.125)
    R[1,4] = T(0.125)
    fallback = @inferred I.design_response(I.CPU(),instrument,R,λ,d)
    @test typeof(fallback) === typeof(compact)
    @test fallback.operator === R
    @test I.convolve_response!(y,fallback,x) == R*x
end

@testset "Measured ILS: compact kernel on contiguous detector intervals, sparse otherwise" begin
    check_measured_ils(Float64)
    extended_tests(() -> check_measured_ils(Float32))
    # A duplicate plus a hole has the same first/last indices and count as
    # a contiguous row. Keep its original sparse multiplication semantics.
    R = SparseMatrixCSC(1,4,[1,2,4,4,5],[1,1,1,1],[0.1,0.2,0.3,0.4])
    @test I.backend_response(I.CPU(),I.MeasuredResponse(),R,collect(1.0:4.0),[2.0]) === R
end

@testset "Bounded lifetime of native worker results" begin
    run_ordered = Base.get_extension(I,:IMAPDOASInstrumentOperatorExt).deliver_in_order
    weak = WeakRef[]
    arrivals = Int[]
    start_job(i) = Threads.@spawn fill(i,1024)
    n = max(64,4 * (Threads.nthreads(:default)+3))
    run_ordered(start_job,1:n,3) do data
        push!(weak,WeakRef(data))
        push!(arrivals,first(data))
        if length(arrivals) == n
            GC.gc(true)
            # Each scheduler thread may still reference its most recently run task.
            @test count(w -> !isnothing(w.value),weak) <= 2 * (Threads.nthreads(:default)+3)
        end
    end
    @test arrivals == 1:n

    finished = Threads.Atomic{Int}(0)
    function slow(i)
        Threads.@spawn begin
            sleep(i == 1 ? 0.001 : 0.02)
            Threads.atomic_add!(finished,1)
            return i
        end
    end
    @test_throws "writer failed" run_ordered(_ -> error("writer failed"),slow,1:8,3)
    @test finished[] == 3
end

# A native run of `recipe_files` with the bounded shift and O₂ scale, or with
# the walking shift and water (`walking`, Float32).
function write_run(dir, l1, met, frames, fps; atmosphere=nothing, workers=nothing, walking=false)
    recipe_files(dir)
    walking ? walking_water_recipe!(dir) : shift_oxygen_recipe!(dir)
    config = Dict("run_version"=>1, "recipe"=>"science.toml", "output"=>"out.nc",
        "product"=>Dict("spectra"=>"all"), "oco"=>Dict("l1b"=>l1, "met"=>met, "frames"=>frames,"footprints"=>fps,
                    "grid_step_nm"=>0.002,"pixel_ranges"=>Dict("a"=>[780,833])))
    walking && (config["precision"] = "Float32")
    isnothing(atmosphere) || (config["oco"]["atmosphere"] = atmosphere)
    isnothing(workers) || (config["oco"]["workers"] = workers)
    path = joinpath(dir,"run.toml")
    open(io -> TOML.print(io,config),path,"w")
    return read_run(path)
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

function check_scene(scene,h,m,metids)
    fp,t = scene.footprint, scene.frame
    id = h["SoundingGeometry/sounding_id"][fp,t]
    @test scene.sounding_id == id
    quality = h["SoundingGeometry/sounding_qual_flag"][fp,t]
    @test scene.quality_flag == quality
    if !iszero(quality)
        @test scene.status == :l1_quality
        @test isempty(scene.groups)
        return
    end
    @test scene.status == :ready
    metfp,mt = Tuple(only(findall(==(id),metids)))
    grouped = haskey(m,"Meteorology")
    metkey(k) = grouped ? k : replace(k,'/'=>'_')
    pressure = m[metkey("Meteorology/vector_pressure_levels_met")][:,metfp,mt]
    q = m[metkey("Meteorology/specific_humidity_profile_met")][:,metfp,mt]
    psurf = m[metkey("FootprintMeteorology/footprint_surface_pressure_met")][1,metfp,mt]
    w = only(only(scene.groups))
    @test w.pressure_hpa ≈ pressure ./ 100
    @test w.vmr["O2"] ≈ fill(0.2095,length(pressure))
    edges = vcat(max(0.,1.5*pressure[1]-pressure[2]/2), (pressure[2:end] .+ pressure[1:end-1])./2, psurf)
    expected_dry = independent_dry_columns(edges,m[metkey("Meteorology/temperature_profile_met")][:,metfp,mt],q,
        h["SoundingGeometry/sounding_latitude"][fp,t],h["SoundingGeometry/sounding_altitude"][fp,t])
    @test w.dry_air_column_molec_cm2 ≈ expected_dry rtol=5e-5
    p = 780:833
    @test w.pixel == p
    coef = Float64.(h["InstrumentHeader/dispersion_coef_samp"][:,fp,1])
    wave = [1000*sum(coef[j]*pixel^(j-1) for j in eachindex(coef)) for pixel in p]
    @test w.detector_offset_nm .+ w.center_nm ≈ wave atol=2e-11
    raw = h["SoundingMeasurements/radiance_o2"][p,fp,t]
    radiance_scale = h["SoundingMeasurements/rad_continuum_o2"][fp,t]
    @test w.radiance_scale == radiance_scale
    flags = h["InstrumentHeader/bad_sample_list"][p,fp,1]
    @test w.flag == flags
    saturation_field = "InstrumentHeader/measureable_signal_max_observed"
    saturation = haskey(h,saturation_field) ? h[saturation_field][1] : Inf
    good = (flags .== 0) .& isfinite.(raw) .& (0 .< raw .< saturation)
    @test vec(isfinite.(w.noise)) == good
    @test w.y[good,1] ≈ raw[good] ./ radiance_scale rtol=2e-7
    maxms = Float64(h["Metadata/MaxMS"][1])
    snr = Float64.(h["InstrumentHeader/snr_coef"][:,p,fp,1])
    sigma = maxms/100 .* sqrt.(abs.(raw[good]) .* (100/maxms) .* snr[1,good].^2 .+ snr[2,good].^2)
    @test w.noise[good,1] ≈ sigma ./ radiance_scale rtol=2e-7
    sc = Float64(h["SoundingGeometry/sounding_relative_velocity"][fp,t])
    sun = Float64(h["SoundingGeometry/sounding_solar_relative_velocity"][fp,t])
    @test only(w.incident_airmass) ≈ inv(cosd(Float64(h["SoundingGeometry/sounding_solar_zenith"][fp,t])))
    @test only(w.viewing_airmass) ≈ inv(cosd(Float64(h["SoundingGeometry/sounding_zenith"][fp,t])))
    @test only(w.telluric_doppler_factor) ≈ 1 - sc/299792458
    @test only(w.solar_to_instrument_doppler_factor) ≈ (1 - sc/299792458)*(1 + sun/299792458)
    # Compare an ILS zeroth and first moment against quadrature on the measured
    # native knots. The interpolated operator integrates on a distinct 0.002 nm grid.
    @test w.response * ones(length(w.λ)) ≈ ones(length(p)) atol=1e-9
    moment = w.response * w.λ .+ w.center_nm
    for j in (1, length(p)÷2, length(p))
        δ = Float64.(h["InstrumentHeader/ils_delta_lambda"][:,p[j],fp,1]) .* 1000
        v = Float64.(h["InstrumentHeader/ils_relative_response"][:,p[j],fp,1])
        Δ = diff(δ)
        area = sum(Δ .* (v[1:end-1] .+ v[2:end]) ./ 2)
        firstmoment = sum(Δ .* (δ[1:end-1].*(2v[1:end-1].+v[2:end]) .+ δ[2:end].*(v[1:end-1].+2v[2:end])))/6
        @test moment[j] ≈ wave[j] + firstmoment/area atol=0.0003
    end
end

function compare_heritage(scenes)
    fixture = joinpath(@__DIR__,"..","examples","oco2","golden_scene.h5")
    h5open(fixture) do golden
        for scene in filter(s -> s.footprint == 4, scenes)
            node = golden[@sprintf("soundings/%06d",scene.frame)]
            @test read(attributes(node)["sounding_id"]) == scene.sounding_id
            g = node["windows/w770"]
            w = only(only(scene.groups))
            @test w.pixel == 780:833
            observed = read(g["radiance"])
            noise = read(g["noise_sigma"])
            wave = read(g["detector_nm"])
            e_radiance = maximum(abs,vec(w.y) .- observed)
            e_noise = maximum(abs,vec(w.noise) .- noise)
            e_nm = maximum(abs,(w.center_nm .+ w.detector_offset_nm) .- wave)
            e_telluric = abs(only(w.telluric_doppler_factor) - read(g["telluric_doppler_factor"]))
            e_solar = abs(only(w.solar_to_instrument_doppler_factor)/only(w.telluric_doppler_factor) - read(g["solar_doppler_factor"]))
            @test e_radiance < 1e-12
            @test e_noise < 1e-10
            @test e_nm < 5e-12
            @test max(e_telluric,e_solar) < 3e-16
            @info "Native vs mechanistic heritage, 54 O₂ channels" frame=scene.frame e_radiance e_noise e_nm e_telluric e_solar
        end
    end
end

# `typed`: inference and JET checks of the prepared scenes and the batch.
# A walking run checks the serial walk against the product and the typed model;
# the independent read of `check_scene` checks the Float64 fields of the other runs.
function replay(directory,l1,met,frames,footprints; heritage=false, walk=false, typed=false)
    run = write_run(directory,l1,met,frames,footprints; workers=walk ? 2 : nothing, walking=walk)
    scenes = prepare(run)
    @test length(scenes) == length(frames)*length(footprints)
    @test [(s.frame,s.footprint) for s in scenes] == [(t,fp) for t in sort(frames) for fp in sort(footprints)]
    serial = walk ? I.retrieve_batch(run.recipe,scenes) : nothing
    if typed
        # The offline granule includes a hard L1 rejection at frame 2, footprint 8.
        inferred = Base.infer_return_type(prepare,Tuple{typeof(run)})
        @test inferred !== Union{} && inferred <: Vector{<:I.SpectralScene}
        @test Set(Base.uniontypes(eltype(scenes))) == Set(typeof.(scenes))
        fits = @inferred I.retrieve_batch(run.recipe,scenes)
        JET.@test_opt target_modules=(I,) skip_noncompileable_calls=false I.retrieve_batch(run.recipe,scenes)
        @test all(isconcretetype,Base.uniontypes(eltype(fits)))
        @test findall(isempty,fits) == findall(s -> s.status !== :ready,scenes)
    end
    if walk
        @test count(results -> !isempty(results) && only(only(results).fits).used_previous,serial) >= 2
    else
        h5open(l1) do h
            h5open(met) do m
                metids = if haskey(m,"SoundingGeometry/sounding_id")
                    read(m["SoundingGeometry/sounding_id"])
                else
                    # Read YYMMDDHH and MMSScc as a canonical decimal ID independently.
                    map(read(m["SoundingGeometry_sounding_id_Date"]),read(m["SoundingGeometry_sounding_id_Time"])) do date,time
                        parse(Int64, @sprintf("20%08d%06d",date,time))
                    end
                end
                for scene in scenes
                    check_scene(scene,h,m,metids)
                end
            end
        end
    end
    heritage && compare_heritage(scenes)
    if walk
        # Reuse the selected native observations and compare this typed run to the serial TOML fits.
        r = run.recipe
        model = I.RetrievalModel((r.windows...,r.states...);spectroscopy=r.spectroscopy,solar=r.solar,algorithm=r.algorithm)
        run = I.Run(model;scene=run.scene,output=run.output,precision=run.precision,product=run.product)
    end
    product = product_rows(run_retrieval(run))
    attrs = product.attributes
    # Products keep the names of local files, not their directories.
    @test attrs["l1b"] == basename(l1)
    @test attrs["met"] == basename(met)
    @test attrs["instrument_operator_version"] == string(pkgversion(InstrumentOperator))
    operator_hash = Base.get_extension(I, :IMAPDOASInstrumentOperatorExt).INSTRUMENT_OPERATOR_SOURCE_SHA256
    @test attrs["instrument_operator_source_sha256"] == operator_hash
    settings = TOML.parse(attrs["oco_settings_toml"])
    @test settings["pixel_ranges"]["a"] == [780,833]
    (;column,pixels,fits) = product
    @test length(fits) == length(scenes)
    for (i,s) in pairs(scenes)
        @test column("sounding_id")[i] == s.sounding_id
        @test I.SCENE_STATUS_MEANINGS[column("status")[i]+1] == string(s.status)
        fit = fits[i]
        if s.status != :ready
            @test isnothing(fit)
            continue
        end
        @test column("frame")[i] == s.frame
        @test column("footprint")[i] == s.footprint
        w = only(only(s.groups))
        @test pixels("detector_pixel",i) == w.pixel
        @test pixels("detector_flag",i) == w.flag
        @test Bool.(fit.spectra.mask) == vec(isfinite.(w.noise))
        @test all(isfinite,fit.state)
        if walk
            expected = only(only(serial[i]).fits)
            @test fit.state ≈ expected.state
            @test Bool(column("a__previous_frame_prior")[i]) == expected.used_previous
        end
    end
end

@testset "Native ILS responses: cached, dense and sparse HDF5" begin
    matrix = [0.25 0.75; 0.6 0.4]
    cached = Dict("response"=>I.NormalizedILS(matrix))
    a = I.response(cached,2,2,Float64)
    b = I.response(cached,2,2,Float32)
    a[1,1] = 0.
    @test matrix[1,1] == 0.25 && b == Float32.(matrix)
    @test_throws DimensionMismatch I.response(cached,1,2,Float64)
    @test_throws ArgumentError I.NormalizedILS(2matrix)
    mktempdir() do dir
        h5open(joinpath(dir,"ils.h5"),"w") do file
            A = [0.25 0.75; 0.6 0.4]
            R = sparse(A)
            file["sparse/response/colptr"] = R.colptr
            file["sparse/response/rowval"] = R.rowval
            file["sparse/response/nzval"] = R.nzval
            file["dense/response"] = A
            file["bad/response"] = vec(A)
            count_open() = API.h5f_get_obj_count(file,API.H5F_OBJ_LOCAL | API.H5F_OBJ_ALL)
            for T in comparison_precisions(), key in ("dense","sparse","bad")
                parent = file[key]
                try
                    before = count_open()
                    if key == "bad"
                        @test_throws DimensionMismatch I.response(parent,2,2,T)
                    else
                        matrix = I.response(parent,2,2,T)
                        @test matrix == T.(A)
                        @test matrix isa (key == "dense" ? Matrix{T} : SparseMatrixCSC{T,Int})
                    end
                    @test count_open() <= before
                finally
                    close(parent)
                end
            end
        end
    end
end

function check_streaming(job,::Type{T}) where T
    window(s) = only(only(s.groups))
    run = I.Run(job.recipe,job.recipe_path,job.scene,job.output,I.CPU(),T)
    baseline = prepare(run)
    cached = I.SpectralScene[]
    prepared_count = Ref(0)
    function measure(f,stage)
        stage === :prepare_instrument_operator && (prepared_count[] += 1)
        return f()
    end
    I.visit_scenes(s -> push!(cached,s),run,run.scene;cache_instrument_response=true,measure)
    @test prepared_count[] == 2
    @test getfield.(cached,:sounding_id) == getfield.(baseline,:sounding_id)
    a,b,c,d = window.(cached)
    @test a.response === c.response && b.response === d.response && a.response !== b.response
    @test a.response.matrix !== b.response.matrix && a.response.operator !== b.response.operator
    @test a.detector_nm != b.detector_nm
    @test a.telluric_offset_nm != c.telluric_offset_nm && a.absorption_wavelength_nm !== c.absorption_wavelength_nm && a.coefficients !== c.coefficients
    @test !isfinite(c.noise[findfirst(==(808),c.pixel),1])
    @test eltype(a.response.operator.weights) === T
    for (normal,streamed) in zip(window.(baseline),window.(cached))
        @test streamed.response.matrix == normal.response
        @test isequal(streamed.noise,normal.noise)
        @test eltype(streamed.response.matrix) === T
        @test I.backend_response(I.CPU(),streamed) === streamed.response.operator
        @test I.design_response(I.CPU(),streamed) === streamed.response.operator
        R = I.backend_response(I.CPU(),normal)
        spectra = hcat(ones(T,length(normal.λ)),normal.λ,T.(sin.(normal.λ)))
        reference = zeros(T,length(normal.detector_offset_nm),size(spectra,2))
        actual = similar(reference)
        I.convolve_response!(reference,R,spectra)
        I.convolve_response!(actual,streamed.response.operator,spectra)
        @test isequal(reference,actual)
    end
    @test isequal(I.retrieve_batch(run.recipe,cached),I.retrieve_batch(run.recipe,baseline))
    editable,_,other,_ = window.(baseline)
    @test editable.response !== other.response
    original = first(nonzeros(editable.response))
    nonzeros(editable.response)[1] = original + T(0.25)
    @test first(nonzeros(other.response)) === original
    @test first(nonzeros(a.response.matrix)) === original
    op = I.design_response(I.CPU(),editable)
    y = zeros(T,length(editable.detector_offset_nm),1)
    x = ones(T,length(editable.λ),1)
    @test I.convolve_response!(y,op,x) ≈ editable.response*x
end

@testset "Streaming retrieval reuses the exact footprint response" begin
    mktempdir() do dir
        l1,met = joinpath(dir,"obs.h5"),joinpath(dir,"met.nc4")
        ids = offline_l1(l1)
        offline_met(met,ids;reduced=true)
        job = write_run(dir,l1,met,[1,2],[1,2];workers=2)
        check_streaming(job,Float64)
        extended_tests(() -> check_streaming(job,Float32))
    end
end

"""
A product of the native runs: its global attributes, its columns, the detector
samples of window `a` by row and the fits of group `a` (`nothing` where a row
has none).
"""
function product_rows(path)
    p = I.ColumnarProduct(RIO.CDF5(),path)
    column(name) = I.stored(p,name)
    pixels(name,i) = I.window_pixels(p,"a",name,1,i)
    return (; p.attributes, column, pixels, fits=read_fit(RIO.CDF5(),path,eachindex(column("sounding_id")),"a"))
end

@testset "Chunked native retrieval keeps acquisition order and per-sounding fits" begin
    mktempdir() do dir
        l1,met = joinpath(dir,"obs.h5"),joinpath(dir,"met.nc4")
        ids = offline_l1(l1;frames=3)
        offline_met(met,ids;reduced=true)
        # The bounded independent shift and O₂ scale make each sounding a nonlinear fit.
        job = write_run(dir,l1,met,[1,2,3],collect(1:8);workers=2)
        @test job.sounding_batch_size == I.CPU_SOUNDING_BATCH_SIZE
        stages = Dict{Symbol,Int}()
        guard = ReentrantLock()
        measure(f,stage) = (lock(() -> stages[stage] = get(stages,stage,0) + 1,guard); f())
        paths = map((1,2)) do batch
            run = I.with_fields(job;output=joinpath(dir,"batch$batch.nc"),sounding_batch_size=batch)
            run_retrieval(run;measure)
        end
        # Each footprint fits frames 1–2 together once both are prepared and
        # frame 3 at the end. Footprint 8 rejects frame 2 at L1.
        @test stages[:batch_solve] == 16
        single, batched = product_rows.(paths)
        @test single.attributes["sounding_batch_size"] == 1
        @test batched.attributes["sounding_batch_size"] == 2
        converged = 0
        @test length(single.fits) == 24 == length(batched.fits)
        for (i,(fa,fb)) in enumerate(zip(single.fits,batched.fits))
            for key in ("sounding_id","frame","footprint","status")
                @test single.column(key)[i] == batched.column(key)[i]
            end
            isnothing(fa) && (@test isnothing(fb); continue)
            @test fb.status == fa.status
            converged += fa.status == "converged"
            @test isequal(fa.spectra.mask,fb.spectra.mask)
            @test single.pixels("detector_pixel",i) == batched.pixels("detector_pixel",i)
            for key in (:names,:iterations,:nonlinear_prior_mean,:nonlinear_initial)
                @test isequal(getproperty(fa,key),getproperty(fb,key))
            end
            @test fb.state ≈ fa.state rtol=1e-9
            # The product stores the covariance in Float32.
            @test fb.covariance ≈ fa.covariance rtol=eps(Float32)
        end
        @test converged >= 20
        # A walking prior keeps acquisition order whatever batch size is requested.
        walking = write_run(dir,l1,met,[1,2,3],collect(1:8);workers=2,walking=true)
        empty!(stages)
        walked = map((1,2)) do batch
            run = I.with_fields(walking;output=joinpath(dir,"walk$batch.nc"),sounding_batch_size=batch)
            run_retrieval(run;measure)
        end
        @test !haskey(stages,:batch_solve)
        single, requested = product_rows.(walked)
        @test requested.attributes["sounding_batch_size"] == 1
        @test single.column("sounding_id") == requested.column("sounding_id")
        used = 0
        for (i,(a,b)) in enumerate(zip(single.fits,requested.fits))
            isnothing(a) && (@test isnothing(b); continue)
            for key in (:state,:covariance,:iterations)
                @test isequal(getproperty(a,key),getproperty(b,key))
            end
            @test isequal(a.spectra.mask,b.spectra.mask)
            previous = single.column("a__previous_frame_prior")[i]
            @test previous == requested.column("a__previous_frame_prior")[i]
            used += previous
        end
        @test used > 0
    end
end

const NativeExtension = Base.get_extension(I,:IMAPDOASInstrumentOperatorExt)

# Defers its layer sums on the host, so that preparation fills the ABSCO
# corner and wavenumber scratch as a device run does.
struct HostDeferredLayerSums <: I.AbstractLayerOptics end
I.defers_layer_sums(::HostDeferredLayerSums,backend,precision,::I.NonScattering,states,nspectra) = nspectra == 1
I.batched_layer_provider(::HostDeferredLayerSums,::I.AA.AbscoLUT) = true

"""Whether two prepared values have the same types and bits throughout."""
function same_bits(a,b)
    typeof(a) === typeof(b) || return false
    isbits(a) && return a === b
    n = fieldcount(typeof(a))
    return iszero(n) ? isequal(a,b) : all(i -> same_bits(getfield(a,i),getfield(b,i)),1:n)
end
same_bits(a::AbstractArray,b::AbstractArray) =
    typeof(a) === typeof(b) && size(a) == size(b) && all(i -> same_bits(a[i],b[i]),eachindex(a,b))
same_bits(a::AbstractDict,b::AbstractDict) =
    typeof(a) === typeof(b) && keys(a) == keys(b) && all(k -> same_bits(a[k],b[k]),keys(a))

@testset "A reused preparation scratch leaves every prepared scene unchanged" begin
    mktempdir() do dir
        l1,met = joinpath(dir,"obs.h5"),joinpath(dir,"met.nc4")
        offline_met(met,offline_l1(l1;frames=2);reduced=true)
        job = write_run(dir,l1,met,[1,2],collect(1:4))
        # The ABSCO table defers the layer sums; the Toon solar source computes its grid.
        synthetic_oxygen_absco(joinpath(dir,"oxygen.absco"))
        shift_oxygen_recipe!(dir; spectroscopy=Dict("O2"=>Dict("source"=>"absco","file"=>"oxygen.absco")))
        run = read_run(joinpath(dir,"run.toml"))
        recipe = run.recipe
        sources = I.prepare_sources(recipe,recipe.spectroscopy,I.CPU();native=true,layer_optics=HostDeferredLayerSums())
        @test sources.scratch === nothing
        inputs = NativeExtension.with_oco(run.scene) do orbit
            cache = NativeExtension.native_detector_cache(Float64,Val(false))
            metadata = map(w -> NativeExtension.native_window_metadata(recipe,run.scene,w;typed_gas_maps=true),recipe.windows)
            [(fp,frame,NativeExtension.native_windows(recipe,run.scene,orbit,NativeExtension.native_coordinates(orbit,fp,frame),
                                                     cache,metadata))
             for frame in 1:2 for fp in 1:4]
        end
        scene((fp,frame,windows),prepared) =
            I.read_sounding_windows(windows,recipe,Float64,frame,fp,prepared;sounding_id=0,is_fire=false,quality_flag=0)
        fresh = [scene(input,sources) for input in inputs]
        @test all(s -> only(only(s.groups)).fixed isa I.DeferredLayerSums,fresh)
        # One scratch, soundings in reverse order, then overwritten: no scene keeps a scratch vector.
        reused = (; sources...,scratch=I.PreparationScratch())
        reprepared = reverse([scene(input,reused) for input in reverse(inputs)])
        fill!(reused.scratch.wavenumbers_cm1,NaN)
        fill!(reused.scratch.solar_grid_nm,NaN)
        @test all(same_bits.(fresh,reprepared))
        # The scenes of one footprint share one centered fine grid, also their flat SIF shape's grid, and one unit shape
        # (inputs run frame by frame over footprints 1-4: scenes 1 and 5 are footprint 1, scene 2 is footprint 2).
        window(s) = only(only(s.groups))
        a, b = window(reprepared[1]), window(reprepared[5])
        @test a.λ === b.λ === a.emission_wavelength_nm && a.emission_shape === b.emission_shape && window(reprepared[2]).λ !== a.λ
        # A shared grid belongs to one fine grid, window center and precision.
        grids, fine = I.SharedGrids(), [757.0,758.0]
        @test I.centered_fine_grid(I.FootprintGrid(),grids,fine,757.5,Float32) == [-0.5f0,0.5f0] &&
              I.centered_fine_grid(I.FootprintGrid(),grids,fine,757.0,Float32) == [0.0f0,1.0f0] &&
              I.centered_fine_grid(I.FootprintGrid(),grids,fine,757.0,Float64) isa Vector{Float64}
        # Each worker owns its scratch, and workers prepare soundings concurrently.
        slots = NativeExtension.preparation_slots(sources,2)
        @test allunique(objectid(slot.scratch) for slot in slots)
        tasks = [Threads.@spawn([scene(input,slot) for input in inputs[k:2:end]]) for (k,slot) in enumerate(slots)]
        concurrent = similar(fresh)
        concurrent[1:2:end], concurrent[2:2:end] = fetch.(tasks)
        @test all(same_bits.(fresh,concurrent))
    end
end

function fixture_native_window(recipe,input,window,detector,band,atmosphere,geometry,metadata,::Type{T}) where T
    NativeExtension.native_window_input(recipe,input,window,detector,band,atmosphere,geometry,metadata;precision=T)
end

const NATIVE_FILL_PIXEL = 820

function check_native_optics(job,::Type{T}) where T
    extension = NativeExtension
    run = I.Run(job.recipe,job.recipe_path,job.scene,job.output,I.CPU(),T)
    extension.with_oco(run.scene) do orbit
        atmosphere = run.scene.atmosphere
        JET.@test_opt target_modules=(I,extension) skip_noncompileable_calls=false extension.native_band(orbit,1,1,1)
        JET.@test_opt target_modules=(I,extension) skip_noncompileable_calls=false extension.native_profile(orbit,1,1;atmosphere)
        obs = extension.native_coordinates(orbit,1,1)
        cache = extension.native_detector_cache(T,Val(false))
        window = only(run.recipe.windows)
        metadata = extension.native_window_metadata(run.recipe,run.scene,window;typed_gas_maps=true)
        raw = only(extension.native_windows(run.recipe,run.scene,orbit,obs,cache,(metadata,);precision=T))
        @test eltype(I.response_input(raw).matrix) === T
        @test !I.has_sample(raw,:spike_eof_score)
        # Every name the reader supplies is one a scene window may hold.
        @test isnothing(I.check_scene_datasets(raw,window,run.recipe))

        detector = cache[(1,window.id)]
        band = extension.native_band(orbit,detector.number,1,1)
        # The L1B fill is no measurement under any quality policy: a signed radiance near zero would pass for a dark channel.
        @test band.radiance[NATIVE_FILL_PIXEL] == I.OCO_L1B_FILL && band.noise[NATIVE_FILL_PIXEL] == Inf
        band_type = extension.NativeBand{eltype(band.flags)}
        profile = extension.native_profile(orbit,1,1;band=detector.number,atmosphere)
        atm = extension.normalize_native_atmosphere(extension.native_atmosphere(atmosphere,profile,obs))
        # A sounding without a location has no local gravity: it is rejected, not computed at a default.
        for lost in ((;latitude=NaN),(;altitude=NaN),(;altitude=-9999.))
            rejected = try extension.native_atmosphere(atmosphere,profile,merge(obs,lost)) catch err; err end
            @test rejected isa I.InvalidSounding && rejected.reason === :invalid_geometry
        end
        geometry = extension.native_geometry(obs,run.scene.geometry)
        score = collect(eachindex(band.radiance)) ./ 1000
        missing_spike = convert(band_type,band)
        present_spike = convert(band_type,merge(band,(;spike=score)))
        args = (run.recipe,run.scene,window,detector,missing_spike,atm,geometry,metadata,T)
        JET.test_opt(fixture_native_window,Tuple{map(Core.Typeof,args)...};
            target_modules=(I,extension),skip_noncompileable_calls=false)
        absent = fixture_native_window(args...)
        present = fixture_native_window(run.recipe,run.scene,window,detector,present_spike,atm,geometry,metadata,T)
        @test typeof(absent) === typeof(raw) === typeof(present)
        @test !I.has_sample(absent,:spike_eof_score)
        @test I.sample(present,:spike_eof_score) == score[detector.pixels]
    end
    optical_depth = Ref{Any}(nothing)
    function capture(f,stage)
        stage === :layer_spectroscopy && (optical_depth[] = f)
        return f()
    end
    I.visit_scenes(identity,run,run.scene;measure=capture,cache_instrument_response=true)
    evaluate = optical_depth[]
    @test evaluate !== nothing
    @test (@inferred evaluate()) isa Matrix{T}
    JET.@test_opt target_modules=(I,) skip_noncompileable_calls=false evaluate()
end

@testset "Concrete native optics inputs" begin
    mktempdir() do dir
        l1,met = joinpath(dir,"obs.h5"),joinpath(dir,"met.nc4")
        ids = offline_l1(l1)
        offline_met(met,ids;reduced=true)
        h5open(f -> f["SoundingMeasurements/radiance_o2"][NATIVE_FILL_PIXEL,1,1] = I.OCO_L1B_FILL,l1,"r+")
        job = write_run(dir,l1,met,[1],[1];workers=1)
        check_native_optics(job,Float64)
        extended_tests(() -> check_native_optics(job,Float32))
    end
end

@testset "Archived OCO slant paths and solar zenith gate" begin
    geometry = I.ArchivedOCOAirMass()
    @test I.slant_air_mass(geometry,60.) ≈ 1.9942928525292494
    @test I.slant_air_mass(geometry,80.) ≈ 5.5860358798512
    @test I.slant_air_mass(I.PlaneParallelAirMass(),60.) ≈ 2.0
    @test !I.within_solar_range(geometry,0.) && !I.within_solar_range(geometry,85.)
    @test I.within_solar_range(geometry,prevfloat(85.))
    mktempdir() do dir
        l1,met = joinpath(dir,"obs.h5"),joinpath(dir,"met.nc4")
        ids = offline_l1(l1)
        offline_met(met,ids;reduced=true)
        job = write_run(dir,l1,met,[1],[1,2])
        path = joinpath(dir,"run.toml")
        table = TOML.parsefile(path)
        table["oco"]["geometry"] = "oco_v42_4"
        open(io -> TOML.print(io,table),path,"w")
        h5open(l1,"r+") do f
            solar = f["SoundingGeometry/sounding_solar_zenith"]
            solar[1,1],solar[2,1] = 80.,85.
            close(solar)
        end
        original = prepare(job)
        archive = prepare(read_run(path))
        @test all(s -> s.status == :ready,original)
        @test only(only(archive[1].groups)).incident_airmass == [I.slant_air_mass(geometry,80.)]
        @test archive[2].status === :solar_zenith_limit
    end
end

@testset "Early O₂ spatial-flag exception" begin
    ext = Base.get_extension(I,:IMAPDOASInstrumentOperatorExt)
    good(flag,pixel,band,quality) = ext.native_pixel_eligible(false,flag,pixel,band,quality)
    @test good(0,101,2,I.StrictDetectorQuality())
    @test !good(2,100,1,I.StrictDetectorQuality())
    @test good(2,100,1,I.EarlyO2SpatialQuality())
    @test !good(2,101,1,I.EarlyO2SpatialQuality())
    @test !good(2,100,2,I.EarlyO2SpatialQuality())
    @test !good(1,100,1,I.EarlyO2SpatialQuality())
    @test !good(3,100,1,I.EarlyO2SpatialQuality())
    # The archived preprocessor keeps the same early O₂ exception.
    @test good(2,100,1,I.ArchivedOCODetectorQuality())
    @test !good(2,101,1,I.ArchivedOCODetectorQuality())
    @test !good(2,100,2,I.ArchivedOCODetectorQuality())
    @test !good(1,100,1,I.ArchivedOCODetectorQuality())
    # A pixel the run excludes stays out, whatever its flag and the policy.
    @test !ext.native_pixel_eligible(true,0,46,1,I.StrictDetectorQuality())
    @test !ext.native_pixel_eligible(true,2,46,1,I.EarlyO2SpatialQuality())
    # An unknown policy names the run key and lists the accepted labels.
    r = I.RetrievalModel((I.Window(:gas;range_nm=(1600.,1601.),continuum_degree=0),))
    unknown = Dict("l1b"=>"unused-l1b.h5","met"=>"unused-met.h5","detector_quality"=>"lenient","grid_step_nm"=>0.1)
    @test_throws ArgumentError("invalid oco.detector_quality = \"lenient\"; expected one of early_o2_spatial, oco_v42_4, strict") I.oco_input(unknown,@__DIR__,r)
end

@testset "Signed calibrated gas radiance survives the archived detector mask" begin
    ext = Base.get_extension(I,:IMAPDOASInstrumentOperatorExt)
    w = I.Window(:gas;range_nm=(1600.,1601.),continuum_degree=0)
    r = I.RetrievalModel((w,))
    λ = [1600.,1600.5,1601.]
    detector = (;number=2,pixels=1:3,excluded=falses(3),detector_nm=λ,wavelength=λ,fixed_detector_pixels=true,response=ones(3,3)/3)
    band = (;radiance_scale=1.,radiance=[-0.01,0.,0.02],noise=[0.03,0.03,0.03],flags=[0,1,0],spike=nothing)
    atm = (;p=[700.],t=[275.],edges=[100.,1000.],dry=[1e24],water_kg_m2=1.)
    path = (;incident=1.,viewing=1.,solar=1.,telluric=1.)
    function masked(policy)
        input = I.oco_input(Dict("l1b"=>"unused-l1b.h5","met"=>"unused-met.h5",
                                 "detector_quality"=>string(policy),"grid_step_nm"=>0.1), @__DIR__, r)
        return ext.native_window(r,input,w,detector,band,atm,path)
    end
    @test masked(:oco_v42_4)["noise_sigma"] == [0.03,Inf,0.03]
    @test masked(:strict)["noise_sigma"] == [Inf,Inf,0.03]
end

@testset "Native typed fields preserve dictionary access and Doppler factors" begin
    ext = Base.get_extension(I,:IMAPDOASInstrumentOperatorExt)
    fields = (; telluric_doppler_factor=0.999997,solar_doppler_factor=1.000023,spike_eof_score=nothing)
    raw = ext.NativeWindowInput(fields,Dict("O2"=>[0.2095]),Dict("O2"=>[0.02]),
        Dict("O2"=>"specified"),Dict("prior_mean/shift"=>0.13))
    baseline = Dict{String,Any}(raw)
    @test get(raw,"telluric_doppler_factor",nothing) === fields.telluric_doppler_factor
    @test get(raw,"prior_vmr/O2",nothing) == [0.2095]
    @test get(() -> error("unexpected fallback"),raw,"broadener_vmr/O2") == [0.02]
    @test get(() -> :absent,raw,"spike_eof_score") === :absent
    @test !haskey(raw,"spike_eof_score")
    @test I.prepared_doppler_factors(raw,1) == I.prepared_doppler_factors(baseline,1)
end

@testset "Band-specific L1B radiance quality bits" begin
    ext = Base.get_extension(I,:IMAPDOASInstrumentOperatorExt)
    allbits = reduce(|,ext.RADIANCE_QUALITY_BITS)
    @test iszero(ext.documented_radiance_bits(""))
    @test ext.documented_radiance_bits("34: sco2 rad wrapped, 37: anything") == UInt64(1)<<34
    @test !ext.native_quality_ok([1],UInt64(1)<<34,UInt64(0))
    for band in 1:3, bit in (15+band,28+band,31+band)
        flag = UInt64(1)<<bit
        @test !ext.native_quality_ok([band],flag,allbits)
        @test ext.native_quality_ok(setdiff(1:3,[band]),flag,allbits)
        @test !ext.native_quality_ok(1:3,flag,allbits)
    end
    @test !ext.native_quality_ok([1],(UInt64(1)<<34)|1,allbits)
    @test !ext.native_quality_ok([1],UInt64(1)<<58,allbits)
    @test !ext.native_quality_ok([1],UInt64(1)<<19,allbits)
    @test ext.native_quality_ok([1],UInt64(1)<<34,allbits)
end

@testset "Signed SpikeEOF protection preserves hard masks and missing diagnostics" begin
    lo,hi = 769.,771.
    base = Dict("recipe_version"=>1,"windows"=>Dict("a"=>Dict{String,Any}("range_nm"=>[lo,hi])))
    raw = [-9.,6.,7.,9.,12.,15.,8.,NaN]
    d = collect(range(lo,hi;length=length(raw)))
    nominal = fill(0.002,length(d))
    effective = copy(nominal)
    effective[3:7] .*= 1e6
    effective[5] = Inf
    g = Dict{String,Any}("detector_nm"=>d,"wavelength_nm"=>d,"detector_pixel"=>collect(811:818),
        "detector_flag"=>[0,0,0,0,0,0,2,0],"response"=>[Float64(j==k) for j in eachindex(d),k in eachindex(d)],
        "radiance"=>[1.,1.,1.,1.,1.,NaN,1.,1.],"noise_sigma"=>effective,
        "noise_sigma_nominal"=>nominal,"detector_usable"=>[1,1,1,1,0,1,1,1],"solar"=>ones(length(d)),
        "spike_eof_score"=>raw)
    build(fp=4,frame=1;is_fire=false) = only(only(I.prepare(I.Recipe(base),Dict("a"=>g);footprint=fp,frame,is_fire).groups))
    @test vec(build().noise) == effective
    policy = Dict("protected_pixels"=>[813,815,816,817], "footprints"=>Dict("2"=>[814]))
    base["windows"]["a"]["spike_eof"] = policy
    a = build()
    @test vec(a.noise) == [0.002,0.002,0.002,2000.,Inf,Inf,2000.,0.002]
    @test vec(a.spike.triggered) == [false,false,true,true,true,true,true,false]
    @test vec(a.spike.inflated) == [false,false,false,true,false,false,true,false]
    @test a.spike.protected == [false,false,true,false,true,true,true,false]
    @test build(4,2).spike.protected == a.spike.protected
    @test build(2).spike.protected == [false,false,false,true,false,false,false,false]
    @test build(2).noise[3:4] == [2000.,0.002]
    policy["fire_only"] = true
    @test !any(build().spike.protected)
    @test build().noise[3] == effective[3]
    @test build(;is_fire=true).noise == a.noise
    delete!(policy,"fire_only")
    delete!(g,"noise_sigma_nominal")
    @test_throws "requires noise_sigma_nominal and detector_usable" build()
    delete!(g,"spike_eof_score")
    @test !build().spike.available && all(isnan,build().spike.score)
    @test vec(build().noise) == effective
    policy["protected_pixels"] = [813,819]
    @test_throws "outside its selected detector IDs" build()
end

@testset "Prepared fixed-map coverage at shift and Doppler extrema" begin
    recipe = I.Recipe(Dict("recipe_version"=>1,
        "windows"=>Dict("a"=>Dict("range_nm"=>[759.99,760.01],"states"=>["shift"],"fixed_gases"=>["O2"])),
        "states"=>Dict("shift"=>Dict("kind"=>"shift","mean"=>0,"sigma"=>5,"lower"=>-15,"upper"=>25))))
    fine = [759.90,759.97,760.04,760.11]
    d = [759.98,760.0,760.02]
    shift = (-0.015,0.025)
    tel, sol = 1.000013,0.999966
    # Four nodes span the shifted, Doppler-scaled fine grid exactly. The gas and
    # solar interpolation stencils also read `left` nodes below and `right - 1` above them.
    left, right = I.stencil_reach(recipe.spectral_interpolant)
    nodes = 4
    n = left + nodes + right - 1
    support(factor) = range((first(fine)+shift[1])/factor,(last(fine)+shift[2])/factor;length=nodes)
    padded(span) = collect(range(first(span)-left*step(span);step=step(span),length=n))
    gasgrid, sungrid = padded(support(tel)),padded(support(tel*sol))
    g = Dict{String,Any}("wavelength_nm"=>fine,"detector_nm"=>d,"detector_pixel"=>[38,39,40],
        "fixed_detector_pixels"=>UInt8(1), "response"=>[0.2 0.8 0 0; 0 0.5 0.5 0; 0 0 0.8 0.2],
        "radiance"=>[0.2,0.6,0.3],"noise_sigma"=>[0.01,Inf,0.01],"pressure_hpa"=>[700.],
        "optical_depth/O2"=>reshape(collect(range(0.1;step=0.01,length=n)),:,1),"solar"=>collect(range(0.8;step=0.02,length=n)),
        "absorption_wavelength_nm"=>gasgrid,"solar_wavelength_nm"=>sungrid,
        "telluric_doppler_factor"=>tel,"solar_doppler_factor"=>sol,"incident_airmass"=>1.0,"viewing_airmass"=>1.0)
    build() = only(only(I.prepare(recipe,Dict("a"=>g)).groups))
    @test build().pixel == [38,39,40]
    for (key,grid,name,ends) in (("absorption_wavelength_nm",gasgrid,"gas",(left+1,left+nodes)),
                                 ("solar_wavelength_nm",sungrid,"solar",(left+1,left+nodes)))
        for (i,amount) in ((first(ends),0.001),(last(ends),-0.001))
            truncated = copy(grid)
            truncated[i] += amount
            g[key] = truncated
            @test_throws "fixed detector $name grid" build()
        end
        g[key] = grid
    end
    g["detector_pixel"] = [38,38,40]
    @test_throws "strictly increasing" build()
    delete!(g,"detector_pixel")
    @test_throws "requires detector_pixel" build()
    g["detector_pixel"] = [38,39,40]
    g["solar_wavelength_nm"] = fine
    g["solar"] = ones(length(fine))
    g["absorption_wavelength_nm"] = fine
    g["optical_depth/O2"] = zeros(length(fine),1)
    @test build().pixel == [38,39,40]
    delete!(g,"fixed_detector_pixels")
    @test build().pixel == [39]
end

@testset "Archived native pressure integration" begin
    mktempdir() do dir
        l1,met = joinpath(dir,"obs.h5"),joinpath(dir,"met.nc4")
        ids = offline_l1(l1)
        offline_met(met,ids;reduced=true,surface_bands=3)
        h5open(met,"r+") do h
            h["Meteorology_vector_pressure_levels_met"][1:2,:,:] = repeat(reshape([1.5,2.635],2,1,1),1,size(ids)...)
        end
        write_run(dir,l1,met,[1],[1,7];atmosphere="oco_v42_4")
        recipe_files(dir)  # the fixed-O₂ recipe, with the water subcolumns below
        science = joinpath(dir,"science.toml")
        recipe = TOML.parsefile(science)
        recipe["spectroscopy"]["H2O"] = Dict("source"=>"hitran","file"=>"water.par","edition"=>"HITRAN2024")
        write(joinpath(dir,"water.par")," 1" * read(joinpath(dir,"oxygen.par"),String)[3:end])
        recipe["profiles"] = Dict("water"=>Dict("species"=>"H2O","oco_pressure_fractions"=>[[0.,0.8],[0.8,1.]],
                                                 "prior"=>Dict("kind"=>"profile_gaussian","mean"=>[1.,1.],
                                                               "covariance"=>[[0.01,0.],[0.,0.01]])))
        recipe["windows"]["a"]["states"] = ["water"]
        open(io -> TOML.print(io,recipe),science,"w")
        run = read_run(joinpath(dir,"run.toml"))
        scenes = prepare(run)
        h5open(l1) do h
            h5open(met) do m
                for scene in scenes
                    @test scene.status === :ready
                    w = only(only(scene.groups))
                    fp, frame = scene.footprint, scene.frame
                    latitude = deg2rad(h["SoundingGeometry/sounding_latitude"][fp,frame])
                    altitude = h["SoundingGeometry/sounding_altitude"][fp,frame]
                    reverse_frame = size(ids,2) + 1 - frame
                    p = m["Meteorology_vector_pressure_levels_met"][:,fp,reverse_frame]
                    t = m["Meteorology_temperature_profile_met"][:,fp,reverse_frame]
                    q = m["Meteorology_specific_humidity_profile_met"][:,fp,reverse_frame]
                    surface = sum(m["FootprintMeteorology_footprint_surface_pressure_met"][:,fp,reverse_frame]) / 3
                    half_levels = [0.01,2p[1],2(p[2]-p[1]),surface]
                    wet_mole_fraction = 1.6068 .* q
                    radius = 6378137 / (1.006803 - 0.006706sin(latitude)^2)
                    normal_gravity = 9.780327 * (1 + 0.0053024sin(latitude)^2 - 0.0000058sin(2latitude)^2)
                    expected_dry, expected_water = zeros(3), zeros(3)
                    for i in 3:-1:1
                        dz = 287.04t[i]*(1+0.608q[i]) * log(half_levels[i+1]/half_levels[i]) *
                             ((radius+altitude)/radius)^2 / normal_gravity
                        moles = dz * p[i] / (8.314472t[i])
                        expected_dry[i] = moles * 6.0221415e19 * (1-wet_mole_fraction[i])
                        expected_water[i] = moles * 6.0221415e19 * wet_mole_fraction[i]
                        altitude += dz
                    end
                    @test w.pressure_hpa == p ./ 100
                    @test w.dry_air_column_molec_cm2 ≈ expected_dry rtol=2e-15
                    @test w.dry_air_column_molec_cm2[2] < 0
                    @test w.vmr["H2O"] ≈ expected_water ./ expected_dry rtol=2e-15
                    @test w.archived_layers["water_layer1"] == [true,true,false]
                    @test w.archived_layers["water_layer2"] == [false,false,true]
                    @test only(w.incident_airmass) ≈ secd(h["SoundingGeometry/sounding_solar_zenith"][fp,frame])
                end
            end
        end
        # The fit of the archived water subcolumns, and its provenance in the product.
        attrs = product_rows(run_retrieval(run)).attributes
        @test attrs["oco_atmosphere"] == "oco_v42_4"
        @test TOML.parse(attrs["oco_settings_toml"])["atmosphere"] == "oco_v42_4"
        source = TOML.parse(attrs["native_fixed_inputs_toml"])["gas_vmr"]["H2O"]
        @test startswith(source["origin"],"oco_atmosphere:oco_v42_4:")
        @test source["setting"]["wet_mole_fraction_per_specific_humidity"] == 1.6068
    end
end

@testset "Exact native detector pixels and spectral support" begin
    mktempdir() do dir
        l1,met = joinpath(dir,"obs.h5"),joinpath(dir,"met.nc4")
        ids = offline_l1(l1)
        h5open(l1,"r+") do h
            h["SoundingGeometry/sounding_qual_flag"][1,1] = UInt64(1)<<34
            attributes(h["SoundingGeometry/sounding_qual_flag"])["Description"] = "34: sco2 rad wrapped"
            raw = zeros(Int8,size(h["SoundingMeasurements/radiance_o2"]))
            raw[789:790,:,:] .= 8
            raw[800,:,:] .= 20
            h["SpikeEOF/spike_eof_weighted_residual_o2"] = raw
        end
        offline_met(met,ids;reduced=false)
        write_run(dir,l1,met,[1],[1,2])
        run_path,science = joinpath(dir,"run.toml"),joinpath(dir,"science.toml")
        config,recipe = TOML.parsefile(run_path),TOML.parsefile(science)
        config["fire"] = Dict("sounding_ids"=>[ids[1,1]])
        window = recipe["windows"]["a"]
        window["range_nm"] = [769.75,770.20]
        window["spike_eof"] = Dict("protected_pixels"=>[789,800])
        # Asymmetric shift bounds set the spectral support below.
        merge!(recipe["states"]["shift"],Dict("sigma"=>5,"lower"=>-20,"upper"=>12))
        writetoml(path,data) = open(io -> TOML.print(io,data),path,"w")
        writetoml(science,recipe)
        filtered = prepare(read_run(run_path))
        mapfile = joinpath(dir,"pixels.toml")
        entry = Dict("range_nm"=>window["range_nm"], "pixels"=>[780,833], "footprints"=>Dict("2"=>[781,832]))
        selection = Dict("windows"=>Dict("a"=>entry))
        writetoml(mapfile,selection)
        config["oco"]["detector_pixel_map"] = basename(mapfile)
        writetoml(run_path,config)
        @test_throws "both pixel_ranges" read_run(run_path)
        delete!(config["oco"],"pixel_ranges")
        for invalid in (0, -1, true, 1.5)
            config["oco"]["workers"] = invalid
            writetoml(run_path,config)
            @test_throws "oco.workers" read_run(run_path)
        end
        config["oco"]["workers"] = 2
        config["oco"]["window_grid_step_nm"] = Dict("a"=>-0.001)
        writetoml(run_path,config)
        @test_throws "positive and finite" read_run(run_path)
        config["oco"]["window_grid_step_nm"]["a"] = 0.001
        # Run files and Run(model; scene) share one window-name check (P2-b).
        config["oco"]["window_grid_step_nm"]["b"] = 0.001
        writetoml(run_path,config)
        @test_throws "window_grid_step_nm names a window outside this model: b" read_run(run_path)
        delete!(config["oco"]["window_grid_step_nm"],"b")
        config["oco"]["excluded_detector_pixels"] = Dict("o2"=>Dict("2"=>[1017]))
        writetoml(run_path,config)
        @test_throws "band o2, footprint 2 must be distinct one-based pixels from 1 to 1016" read_run(run_path)
        config["oco"]["excluded_detector_pixels"]["o2"]["2"] = [805]
        writetoml(run_path,config)
        run = read_run(run_path)
        run.scene.window_grid_step_nm["b"] = 0.001
        @test_throws "window_grid_step_nm names a window outside this model: b" I.Run(run.recipe;scene=run.scene,output=run.output)
        delete!(run.scene.window_grid_step_nm,"b")
        run.scene.pixel_ranges["b"] = 1:2
        @test_throws "pixel_ranges names a window outside this model: b" I.Run(run.recipe;scene=run.scene,output=run.output)
        delete!(run.scene.pixel_ranges,"b")
        # A misspelled gas ("02" for O2) would leave the default mole fraction in use.
        run.scene.gas_vmr["02"] = 0.2
        @test_throws "oco.gas_vmr names 02, which this model does not use" I.Run(run.recipe;scene=run.scene,output=run.output)
        delete!(run.scene.gas_vmr,"02")
        scenes = prepare(run)
        # A recipe prepares native input without a run file, with the options and defaults of a run.
        @test all(same_bits.(prepare(run.recipe,run.scene;run.fire_sounding_ids),scenes))
        @test scenes[1].status == :ready && scenes[1].quality_flag == UInt64(1)<<34
        @test [s.is_fire for s in scenes] == [true,false]
        @test only(only(scenes[1].groups)).window.emission isa I.NoEmission
        @test only(only(scenes[2].groups)).window.emission isa I.ApparentSIF
        for (j,scene) in enumerate(scenes)
            w = only(only(scene.groups))
            nominal = only(only(filtered[j].groups)).pixel
            expected = j == 1 ? (780:833) : (781:832)
            @test maximum(diff(w.λ)) ≈ 0.001 rtol=0.002
            @test maximum(diff(w.absorption_wavelength_nm)) <= 0.001 + 1e-10
            @test w.pixel == expected
            @test first(w.pixel) < first(nominal) && last(w.pixel) > last(nominal)
            @test w.center_nm == sum(window["range_nm"])/2
            @test !isfinite(w.noise[findfirst(==(800),w.pixel),1])
            # The run excludes pixel 805 of footprint 2 only.
            @test isfinite(w.noise[findfirst(==(805),w.pixel),1]) == (scene.footprint == 1)
            idx = findfirst(==(789),w.pixel)
            @test w.spike.available && w.spike.score[idx,1] == 8
            @test w.noise[idx,1] == w.spike.nominal[idx,1]
            @test w.noise[idx+1,1] ≈ 1e6*w.spike.nominal[idx+1,1]
            lo,hi = extrema(w.λ .+ w.center_nm)
            @test (first(w.detector_offset_nm)+w.center_nm) - lo >= 0.070
            @test hi - (last(w.detector_offset_nm)+w.center_nm) >= 0.070
            # The gas grid spans the telluric support plus the stencil reach,
            # in nodes of its own uniform spacing.
            spacing = (last(w.absorption_wavelength_nm)-first(w.absorption_wavelength_nm))/(length(w.absorption_wavelength_nm)-1)
            reach = I.solar_padding_nodes(w.interpolant)*spacing
            @test first(w.absorption_wavelength_nm)+w.center_nm ≈ (lo-0.020)/only(w.telluric_doppler_factor) - reach atol=1e-10
            @test last(w.absorption_wavelength_nm)+w.center_nm ≈ (hi+0.012)/only(w.telluric_doppler_factor) + reach atol=1e-10
            # The solar grid adds the reach of the interpolation stencil, in
            # node spacings of the fine grid at the solar Doppler factor.
            padding = I.solar_padding_nodes(w.interpolant)*minimum(diff(w.λ))/only(w.solar_to_instrument_doppler_factor)
            @test first(w.solar_wavelength_nm)+w.center_nm ≈ (lo-0.020)/only(w.solar_to_instrument_doppler_factor) - padding atol=1e-10
            @test last(w.solar_wavelength_nm)+w.center_nm ≈ (hi+0.012)/only(w.solar_to_instrument_doppler_factor) + padding atol=1e-10
        end
        # The product checks need no fire fit; native_sequence_checkpoint.jl fits native fire soundings.
        out = product_rows(run_retrieval(I.with_fields(run;fire_sounding_ids=Int64[])))
        pixels(name) = out.pixels(name,1)
        @test out.column("quality_flag")[1] == UInt64(1)<<34
        @test pixels("detector_pixel") == collect(780:833)
        @test out.column("a__spike_eof_triggered_count")[1] == 3
        @test out.column("a__spike_eof_protected_triggered_count")[1] == 2
        @test out.column("a__spike_eof_protected_nominal_count")[1] == 1
        @test pixels("spike_eof_score")[10:11] == [8.,8.]
        @test pixels("spike_eof_protected")[10:11] == [1,0]
        @test pixels("spike_eof_inflated")[10:11] == [0,1]
        @test pixels("noise_sigma")[10] == pixels("noise_sigma_nominal")[10]
        @test out.attributes["oco_requested_workers"] == 2
        @test out.attributes["detector_pixel_map_sha256"] == run.scene.detector_pixel_map_sha256
        settings = TOML.parse(out.attributes["oco_settings_toml"])
        @test settings["detector_pixel_map"]["windows"]["a"]["footprints"]["2"] == [781,832]
        @test settings["window_grid_step_nm"]["a"] == 0.001
        @test settings["excluded_detector_pixels"] == Dict("o2"=>Dict("2"=>[805]))
        config["output"] = basename(mapfile)
        writetoml(run_path,config)
        @test_throws "overlaps an input" run_retrieval(read_run(run_path))
        config["oco"]["detector_pixel_map"] = selection
        writetoml(run_path,config)
        @test read_run(run_path).scene.detector_pixels == run.scene.detector_pixels
        # `validate` refuses what `run_retrieval` refuses: spectra need a fixed number of detector pixels.
        config["output"] = "validated.nc"
        delete!(config["oco"],"detector_pixel_map")
        writetoml(run_path,config)
        @test_throws "declared pixel capacity for window a" I.validate(read_run(run_path))
        config["oco"]["detector_pixel_map"] = basename(mapfile)
        writetoml(run_path,config)
        entry["range_nm"] = [758.,759.]
        writetoml(mapfile,selection)
        @test_throws "does not match" read_run(run_path)
        delete!(entry,"range_nm")
        entry["pixels"] = [1016,1020]
        writetoml(mapfile,selection)
        @test_throws "outside OCO band" prepare(read_run(run_path))
        entry["pixels"] = [50,75]
        writetoml(mapfile,selection)
        @test_throws "do not overlap" prepare(read_run(run_path))
        delete!(entry,"pixels")
        writetoml(mapfile,selection)
        @test_throws "lacks a pixel range" read_run(run_path)
    end
end

@testset "File-bound sounding IDs, reduced dates and quality bits" begin
    ext = Base.get_extension(I,:IMAPDOASInstrumentOperatorExt)
    date = Int32[25071511 25071511; 0 25071511]
    time = Int32[111101 111102; 105000 1_000_000]
    data = Dict{String,Any}("date"=>date,"time"=>time)
    expected = Int64[2025071511111101 2025071511111102;0 0]
    @test (@inferred ext.native_met_ids(data)) == expected
    @test (@inferred ext.native_met_ids(Dict{String,Any}("id"=>expected))) == expected
    flags = [UInt64(1) << 50 UInt64(0)]
    @test (@inferred ext.sounding_grid(UInt64,flags)) == flags
    @test_throws InexactError ext.sounding_grid(UInt64,Int[-1 0])
    @test_throws InexactError ext.sounding_grid(Int64,Float64[0.5 1.0])
    @test_throws MethodError ext.sounding_grid(Int64,Union{Int32,Missing}[123 missing])
end

@testset "Native OCO TOML ingest and sounding-identified output" begin
    mktempdir() do d
        l1 = joinpath(d,"obs.h5")
        ids = offline_l1(l1)
        for (kind,reduced) in (("grouped",false),("reduced",true))
            subdir = mkdir(joinpath(d,kind))
            met = joinpath(subdir,"met.nc4")
            offline_met(met,ids;reduced)
            replay(subdir,l1,met,[1,2],reduced ? collect(1:8) : [1,3,8];typed=reduced)
            if reduced
                # Four threads would overlap a footprint across frames without the worker limit.
                replay(mkdir(joinpath(d,"walking")),l1,met,[1,2],[1,3,8];walk=true)
            end
        end
        for (invalid,message) in ((:duplicate,"duplicate Met sounding ID"),(:absent,"absent from Met"))
            subdir = mkdir(joinpath(d,string(invalid)))
            met = joinpath(subdir,"met.nc4")
            offline_met(met,ids;reduced=true,invalid)
            @test_throws message prepare(write_run(subdir,l1,met,[1,2],[1]))
            if invalid == :absent
                # Only frame 2 / footprint 1 is absent. Frame 1 still replays.
                retained = only(prepare(write_run(subdir,l1,met,[1],[1])))
                @test retained.sounding_id == ids[1,1]
                @test retained.status == :ready
            end
        end
    end
    if haskey(ENV,"IMAP_OCO_L1B") || haskey(ENV,"IMAP_OCO_MET")
        @testset "OCO-2 58704a frames 5305 and 5306" begin
            mktempdir() do dir
                replay(dir,ENV["IMAP_OCO_L1B"],ENV["IMAP_OCO_MET"],[5305,5306],collect(1:8); heritage=true)
            end
        end
    else
        # The granule is not distributed: the replay is reported as skipped, not silently left out.
        @testset "OCO-2 58704a frames 5305 and 5306" begin
            @test_skip haskey(ENV,"IMAP_OCO_L1B") && haskey(ENV,"IMAP_OCO_MET")
        end
    end
end
end # module
