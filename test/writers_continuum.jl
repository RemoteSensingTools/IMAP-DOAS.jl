# The continuum model read from a columnar product equals the one the HDF5
# product of the same run gives, for each polynomial family and fit space,
# with the detector-polynomial coordinate taken from the stored spectra. Where
# the columnar product cannot rebuild a model (no spectra for a detector
# polynomial, a scene SIF shape, an unknown interpolation scheme) the reader
# says why.

using Test, IMAPDOAS, HDF5, LinearAlgebra
import NCDatasets                       # netCDF-4 through RetrievalIO's NCDatasets extension
const RetrievalIO = IMAPDOAS.RetrievalIO
isdefined(@__MODULE__, :compare_with_hdf5) || include(joinpath(@__DIR__, "columnar_equivalence.jl"))

const CONTINUUM_FRAMES = 1:6
const CONTINUUM_RANGE_NM = (769.96, 770.26)
const CONTINUUM_STEP_NM = 0.002
# Recipe SIF shape of window c: linear in wavelength, one at the window reference.
const CONTINUUM_SHAPE_NM = collect(769.7:0.1:770.5)
const CONTINUUM_SHAPE_SLOPE = 0.2
# Uncertainties come from the Float32 covariance of the columnar product.
const CONTINUUM_SIGMA_RTOL = 1e-5
# Wavelengths at which the two models are compared: across the window, as fractions of its width.
const CONTINUUM_PROBE_FRACTIONS = (0.1, 0.5, 0.9)

center_nm() = sum(CONTINUUM_RANGE_NM) / 2
recipe_shape() = [1 - CONTINUUM_SHAPE_SLOPE * (λ - center_nm()) for λ in CONTINUUM_SHAPE_NM]

"""Three windows over the same range, each its own fit group: a Legendre radiance window with
apparent SIF (`a`), a log-radiance window with relative SIF (`b`) and a detector polynomial with
a recipe SIF shape (`c`)."""
function continuum_science(dir)
    path = joinpath(dir, "science.toml")
    write(path, """
        recipe_version = 1
        [windows.a]
        range_nm = [$(CONTINUUM_RANGE_NM[1]), $(CONTINUUM_RANGE_NM[2])]
        emission = "apparent"
        polynomial = { basis = "legendre", degree = 2 }
        [windows.b]
        range_nm = [$(CONTINUUM_RANGE_NM[1]), $(CONTINUUM_RANGE_NM[2])]
        emission = "apparent"
        continuum = "post_ils"
        fit_space = "log_radiance"
        polynomial = { basis = "legendre", degree = 2 }
        states = ["f"]
        [windows.c]
        range_nm = [$(CONTINUUM_RANGE_NM[1]), $(CONTINUUM_RANGE_NM[2])]
        reference_nm = $(center_nm())
        emission = "apparent"
        continuum = "post_ils"
        polynomial = { basis = "detector", degree = 2 }
        sif_shape = { kind = "tabulated", wavelength_nm = $(CONTINUUM_SHAPE_NM), values = $(recipe_shape()) }
        [states.f]
        kind = "relative_sif"
        unit = "1"
        """)
    return path
end

"""Windows `p` (Legendre) and `q` (detector polynomial) linked by a shared shift: one fit group `p+q`."""
function mixed_science(dir)
    path = joinpath(dir, "mixed.toml")
    range = "[$(CONTINUUM_RANGE_NM[1]), $(CONTINUUM_RANGE_NM[2])]"
    write(path, """
        recipe_version = 1
        [windows.p]
        range_nm = $range
        emission = "apparent"
        states = ["s"]
        [windows.q]
        range_nm = $range
        emission = "apparent"
        continuum = "post_ils"
        polynomial = { basis = "detector", degree = 1 }
        states = ["s"]
        [states.s]
        kind = "shift"
        unit = "pm"
        mean = 0.0
        sigma = 1.0
        lower = -5.0
        upper = 5.0
        """)
    return path
end

"""Scene file of the three windows; with `scene_shape`, window `a` takes a tabulated SIF shape from the scene."""
function continuum_scene(dir; scene_shape=false, name="scene.h5", windows=("a", "b", "c"))
    path = joinpath(dir, name)
    λ = collect(CONTINUUM_RANGE_NM[1]:CONTINUUM_STEP_NM:CONTINUUM_RANGE_NM[2])
    solar = @. 1 - 0.4 * exp(-((λ - 770.05) / 0.02)^2)
    h5open(path, "w") do f
        for frame in CONTINUUM_FRAMES
            node = create_group(f, "soundings/$frame")
            attributes(node)["sounding_id"] = 2000 + frame
            attributes(node)["frame"] = frame
            attributes(node)["footprint"] = 1
            for w in windows
                obs = create_group(node, "windows/$w")
                obs["wavelength_nm"] = λ
                obs["detector_nm"] = λ
                obs["response"] = Matrix{Float64}(LinearAlgebra.I, length(λ), length(λ))
                obs["solar"] = solar
                obs["radiance"] = (0.8 + 0.01frame) .* solar .+ 0.01 .+ 0.002 .* (λ .- center_nm())
                obs["noise_sigma"] = fill(0.001, length(λ))
                if scene_shape && w == "a"
                    obs["sif_shape"] = @. 1 + 0.5 * (λ - center_nm())
                    obs["sif_reference_nm"] = center_nm()
                end
            end
        end
    end
    return path
end

"""The two models are the same continuum: types, coefficients, coordinate, scale and levels."""
function same_continuum(h, c)
    @test typeof(h.basis) == typeof(c.basis) && typeof(h.space) == typeof(c.space)
    @test typeof(h.fluorescence) == typeof(c.fluorescence)
    @test isequal(h.coefficients, c.coefficients)
    @test isapprox(h.covariance, c.covariance; rtol=CONTINUUM_SIGMA_RTOL, nans=true)
    @test h.radiance_scale == c.radiance_scale && h.range_nm == c.range_nm
    @test same_coordinate(h.coordinate, c.coordinate)
    for x in CONTINUUM_PROBE_FRACTIONS
        λ = h.range_nm[1] + x * (h.range_nm[2] - h.range_nm[1])
        for terms in (ContinuumOnly(), WithFluorescence())
            @test isequal(fitted_continuum(h, λ, terms), fitted_continuum(c, λ, terms))
            @test isapprox(fitted_continuum_sigma(h, λ, terms), fitted_continuum_sigma(c, λ, terms);
                           rtol=CONTINUUM_SIGMA_RTOL, nans=true)
        end
    end
end
same_coordinate(a::IMAPDOAS.WavelengthCoordinate, b::IMAPDOAS.WavelengthCoordinate) = a == b
same_coordinate(a::IMAPDOAS.DetectorCoordinate, b::IMAPDOAS.DetectorCoordinate) =
    a.detector_nm == b.detector_nm && a.detector_id == b.detector_id && a.reference_id == b.reference_id
same_coordinate(a, b) = false

hdf5_group(f, row, window) = f["soundings/$row/$window/1"]

"""Run into HDF5 and a columnar product; every HDF5 value declared and equal."""
function continuum_products(recipe, scene, dir, name, output)
    h5 = run_retrieval(Run(recipe; scene, output=joinpath(dir, name * ".h5")))
    run = Run(recipe; scene, output=joinpath(dir, name * "." * extension(output.format)), product=output)
    path = run_retrieval(run)
    check = compare_with_hdf5(IMAPDOAS.describe_product(run, output), h5, ColumnarReader(output.format, path))
    @test isempty(check.undeclared) && isempty(check.mismatches) && check.compared > 0
    isempty(check.mismatches) || foreach(println, first(check.mismatches, 10))
    isempty(check.undeclared) || println("undeclared: ", sort!(collect(check.undeclared)))
    return h5, path
end
extension(::RetrievalIO.ZarrStore) = "zarr"
extension(::RetrievalIO.ProductFormat) = "nc"

"""Rows of `path` whose spectra are stored (all rows when the main table holds them)."""
function rows_with_spectra(format, path)
    a = RetrievalIO.read_attributes(format, path)
    haskey(a, "spectra_file") || return a["spectra_policy"] == "none" ? Int[] : collect(CONTINUUM_FRAMES)
    return Int.(RetrievalIO.read_variable(format, joinpath(dirname(path), a["spectra_file"]), IMAPDOAS.SPECTRA_ROW_INDEX_VARIABLE)) .+ 1
end

"""A scheme defined outside IMAPDOAS: linear interpolation under another name."""
struct HeldLinear <: IMAPDOAS.SpectralInterpolant end
IMAPDOAS.prepare_interpolant(::HeldLinear, grid, lengths, values) =
    IMAPDOAS.prepare_interpolant(IMAPDOAS.LinearInterpolant(), grid, lengths, values)
IMAPDOAS.interpolant_value(::HeldLinear, grid, prepared, k, f, b) =
    IMAPDOAS.interpolant_value(IMAPDOAS.LinearInterpolant(), grid, prepared, k, f, b)

"""A columnar product whose run recorded `scheme` as its spectral interpolation."""
function product_recording(run, scheme)
    scenes = prepare(run)
    prior_sources = Dict{String,UInt32}()
    ids = Int64[]
    IMAPDOAS.with_product(run.product, run) do f
        IMAPDOAS.record_product_metadata!(f, run)
        IMAPDOAS.product_attributes(f)["spectral_interpolation"] = IMAPDOAS.interpolation_name(scheme)
        for scene in scenes
            push!(ids, scene.sounding_id)
            IMAPDOAS.write_sounding!(f, length(ids), scene, retrieve(run.recipe, scene); prior_sources, recipe=run.recipe)
        end
        IMAPDOAS.finish_product!(f, run.recipe, ids, prior_sources, nothing)
    end
end

@testset "Continuum model from columnar products" begin
    mktempdir() do dir
        recipe = read_recipe(continuum_science(dir))
        scene = continuum_scene(dir)
        outputs = ("all" => ColumnarOutput(RetrievalIO.CDF5(), AllSpectra()),
                   "sampled" => ColumnarOutput(RetrievalIO.ZarrStore(), SampledSpectra(3, 1e9, 1)),
                   "none" => ColumnarOutput(RetrievalIO.NetCDF4(), NoSpectra(); covariance=FullCovariance()))
        @testset "$name spectra" for (name, output) in outputs
            h5, path = continuum_products(recipe, scene, dir, name, output)
            kept = rows_with_spectra(output.format, path)
            name == "sampled" && @test !isempty(kept) && length(kept) < length(CONTINUUM_FRAMES)
            h5open(h5) do f
                for row in CONTINUUM_FRAMES, window in ("a", "b")
                    same_continuum(continuum_model(hdf5_group(f, row, window), window),
                                   continuum_model(output.format, path, row, window))
                end
                @test continuum_model(output.format, path, 1, "b").fluorescence isa IMAPDOAS.RelativeFluorescence
                @test continuum_model(output.format, path, 1, "a").fluorescence.shape isa IMAPDOAS.FlatFluorescenceShape
                # The detector polynomial needs the row's stored spectra.
                for row in CONTINUUM_FRAMES
                    if row in kept
                        model = continuum_model(output.format, path, row, "c")
                        same_continuum(continuum_model(hdf5_group(f, row, "c"), "c"), model)
                        @test model.fluorescence.shape isa IMAPDOAS.TabulatedFluorescenceShape
                    else
                        @test_throws "detector samples" continuum_model(output.format, path, row, "c")
                    end
                end
            end
            # Several rows in one call give the models of one row at a time.
            many = continuum_model(output.format, path, collect(CONTINUUM_FRAMES), "a")
            @test all(isequal(m.coefficients, continuum_model(output.format, path, r, "a").coefficients)
                      for (r, m) in zip(CONTINUUM_FRAMES, many))
            @test_throws "no continuum window" continuum_model(output.format, path, 1, "z")
        end

        @testset "a mixed group: one table read, typed row assembly" begin
            mixed = read_recipe(mixed_science(dir))
            pq = continuum_scene(dir; name="pq-scene.h5", windows=("p", "q"))
            o = ColumnarOutput(RetrievalIO.ZarrStore(), SampledSpectra(3, 1e9, 1))
            h5, path = continuum_products(mixed, pq, dir, "mixed", o)
            kept = rows_with_spectra(o.format, path)
            models = continuum_model(o.format, path, kept, "q")
            h5open(h5) do f
                for (row, m) in zip(kept, models)
                    same_continuum(continuum_model(f["soundings/$row/p+q/1"], "q"), m)
                end
            end
            # The spectra table is opened once and its variables are read once.
            p = IMAPDOAS.ColumnarProduct(o.format, path)
            s1, _ = IMAPDOAS.spectra_row(p, "p+q", first(kept))
            s2, _ = IMAPDOAS.spectra_row(p, "p+q", last(kept))
            @test s1 === s2
            # The Legendre window of the group leaves fill in the detector-coordinate columns.
            reference = RetrievalIO.read_variable(o.format, path, "p+q__continuum_detector_reference_id")
            @test all(isnan, reference[1, :]) && all(isfinite, reference[2, :])
            run = Run(mixed; scene=pq, output=joinpath(dir, "mixed-all.nc"), product=ColumnarOutput(RetrievalIO.CDF5(), AllSpectra()))
            check_row_assembly(run, run.product, delivered_soundings(run))
        end

        @testset "catalog of scene-file products" begin
            entries = [catalog_entry(o.format, joinpath(dir, "$name.$(extension(o.format))")) for (name, o) in outputs]
            path = write_catalog(RetrievalIO.ZarrStore(), joinpath(dir, "catalog.zarr"), entries)
            back(name) = RetrievalIO.read_variable(RetrievalIO.ZarrStore(), path, name)
            @test back("rows") == fill(length(CONTINUUM_FRAMES), 3) && all(isnan, back("time_start"))
            @test all(==(RetrievalIO.default_fill(Int64)), back("orbit"))
            # A Zarr store's hash covers its files: it changes with any of them.
            sampled = joinpath(dir, "sampled.zarr")
            @test back("product_sha256")[2] == IMAPDOAS.content_sha256(RetrievalIO.ZarrStore(), sampled)
            @test back("product_file") == ["all.nc", "sampled.zarr", "none.nc"] && all(>(0), back("rows_fitted"))
            @test !isempty(back("spectra_file")[2]) && isempty(back("spectra_file")[3])
            touch(joinpath(sampled, "extra"))
            @test IMAPDOAS.content_sha256(RetrievalIO.ZarrStore(), sampled) != back("product_sha256")[2]
            rm(joinpath(sampled, "extra"))
        end

        @testset "a scene SIF shape is flagged, not stored" begin
            shaped = continuum_scene(dir; scene_shape=true, name="shaped-scene.h5")
            o = ColumnarOutput(RetrievalIO.CDF5(), AllSpectra())
            h5, path = continuum_products(recipe, shaped, dir, "shaped", o)
            h5open(h5) do f
                @test haskey(hdf5_group(f, 1, "a"), "continuum_sif_shape/a")
                @test continuum_model(hdf5_group(f, 1, "a"), "a").fluorescence.shape isa IMAPDOAS.TabulatedFluorescenceShape
            end
            @test all(==(IMAPDOAS.SCENE_SIF_SHAPE_TABULATED), RetrievalIO.read_variable(o.format, path, "a__continuum_scene_sif_shape"))
            @test_throws "scene's tabulated SIF shape" continuum_model(o.format, path, 1, "a")
        end

        @testset "the recorded interpolation scheme" begin
            o = ColumnarOutput(RetrievalIO.CDF5(), AllSpectra())
            path = product_recording(Run(recipe; scene, output=joinpath(dir, "external.nc"), product=o), HeldLinear())
            @test_throws "HeldLinear" continuum_model(o.format, path, 1, "c")
            @test_throws "does not match" continuum_model(o.format, path, 1, "c"; spectral_interpolant=IMAPDOAS.LinearInterpolant())
            model = continuum_model(o.format, path, 1, "c"; spectral_interpolant=HeldLinear())
            @test model.fluorescence.shape.interpolant isa HeldLinear
            λ = center_nm() + 0.07
            @test IMAPDOAS.shape_value(model.fluorescence.shape, λ) ≈ 1 - CONTINUUM_SHAPE_SLOPE * (λ - center_nm())
            # Windows without a tabulated shape need no scheme.
            @test continuum_model(o.format, path, 1, "b").fluorescence isa IMAPDOAS.RelativeFluorescence
        end

        @testset "without the continuum content" begin
            o = ColumnarOutput(RetrievalIO.CDF5(), AllSpectra(); omit=(IMAPDOAS.ContinuumContent(),))
            path = run_retrieval(Run(recipe; scene, output=joinpath(dir, "lean.nc"), product=o))
            @test_throws "continuum content" continuum_model(o.format, path, 1, "a")
        end
    end
end
