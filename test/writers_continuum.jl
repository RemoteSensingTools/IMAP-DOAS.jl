# The continuum model read from a columnar product equals the one the fit in
# memory gives, for each polynomial family, fit space and spectra policy, with
# the detector-polynomial coordinate taken from the stored spectra. Where the
# product cannot rebuild a model (no spectra for a detector polynomial, a scene
# SIF shape, an unknown interpolation scheme, no continuum content) the reader
# says why.

using Test, IMAPDOAS, HDF5, LinearAlgebra
import NCDatasets                       # netCDF-4 through RetrievalIO's NCDatasets extension
const RetrievalIO = IMAPDOAS.RetrievalIO
isdefined(Main, :ProductChecks) || Base.include(Main, joinpath(@__DIR__, "product_checks.jl"))
using Main.ProductChecks

const CONTINUUM_FRAMES = 1:6
const CONTINUUM_RANGE_NM = (769.96, 770.26)
const CONTINUUM_STEP_NM = 0.002
# Recipe SIF shape of window c: linear in wavelength, one at the window reference.
const CONTINUUM_SHAPE_NM = collect(769.7:0.1:770.5)
const CONTINUUM_SHAPE_SLOPE = 0.2
# Uncertainties come from the Float32 covariance of the columnar product.
const CONTINUUM_SIGMA_RTOL = 1e-5
# Wavelength at which the two models are compared, as a fraction of the window width:
# off centre, so that odd polynomial terms count.
const CONTINUUM_PROBE_FRACTION = 0.9
# The fit group of windows a and c, linked by a shared shift.
const MIXED_GROUP = "a+c"

center_nm() = sum(CONTINUUM_RANGE_NM) / 2
recipe_shape() = [1 - CONTINUUM_SHAPE_SLOPE * (λ - center_nm()) for λ in CONTINUUM_SHAPE_NM]

"""
Three windows over the same range: a Legendre radiance window with apparent SIF
(`a`) and a detector polynomial with a recipe SIF shape (`c`), one fit group
linked by a shared shift, and a log-radiance window with relative SIF (`b`)
fitted alone. Without `b`, the recipe is the mixed group alone.
"""
function continuum_science(dir; log_window=true)
    path = joinpath(dir, log_window ? "science.toml" : "mixed.toml")
    b = log_window ? """
        [windows.b]
        range_nm = [$(CONTINUUM_RANGE_NM[1]), $(CONTINUUM_RANGE_NM[2])]
        emission = "apparent"
        continuum = "post_ils"
        fit_space = "log_radiance"
        polynomial = { basis = "legendre", degree = 2 }
        states = ["f"]
        [states.f]
        kind = "relative_sif"
        unit = "1"
        """ : ""
    write(path, """
        recipe_version = 1
        [windows.a]
        range_nm = [$(CONTINUUM_RANGE_NM[1]), $(CONTINUUM_RANGE_NM[2])]
        emission = "apparent"
        polynomial = { basis = "legendre", degree = 2 }
        states = ["s"]
        [windows.c]
        range_nm = [$(CONTINUUM_RANGE_NM[1]), $(CONTINUUM_RANGE_NM[2])]
        reference_nm = $(center_nm())
        emission = "apparent"
        continuum = "post_ils"
        polynomial = { basis = "detector", degree = 2 }
        sif_shape = { kind = "tabulated", wavelength_nm = $(CONTINUUM_SHAPE_NM), values = $(recipe_shape()) }
        states = ["s"]
        [states.s]
        kind = "shift"
        unit = "pm"
        mean = 0.0
        sigma = 1.0
        lower = -5.0
        upper = 5.0
        """ * b)
    return path
end

"""Scene file of the three windows; with `scene_shape`, window `a` takes a tabulated SIF shape from the scene."""
function continuum_scene(dir; scene_shape=false, name="scene.h5")
    path = joinpath(dir, name)
    λ = collect(CONTINUUM_RANGE_NM[1]:CONTINUUM_STEP_NM:CONTINUUM_RANGE_NM[2])
    solar = @. 1 - 0.4 * exp(-((λ - 770.05) / 0.02)^2)
    h5open(path, "w") do f
        for frame in CONTINUUM_FRAMES
            node = create_group(f, "soundings/$frame")
            attributes(node)["sounding_id"] = 2000 + frame
            attributes(node)["frame"] = frame
            attributes(node)["footprint"] = 1
            for w in ("a", "b", "c")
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

"""The two models (in memory, from a product) are the same continuum: types, coefficients, coordinate, scale and levels."""
function same_continuum(h, c)
    @test typeof(h.basis) == typeof(c.basis) && typeof(h.space) == typeof(c.space)
    @test typeof(h.fluorescence) == typeof(c.fluorescence)
    @test isequal(h.coefficients, c.coefficients)
    @test isapprox(h.covariance, c.covariance; rtol=CONTINUUM_SIGMA_RTOL, nans=true)
    @test h.radiance_scale == c.radiance_scale && h.range_nm == c.range_nm
    @test same_coordinate(h.coordinate, c.coordinate)
    λ = h.range_nm[1] + CONTINUUM_PROBE_FRACTION * (h.range_nm[2] - h.range_nm[1])
    for terms in (ContinuumOnly(), WithFluorescence())
        @test isequal(fitted_continuum(h, λ, terms), fitted_continuum(c, λ, terms))
        @test isapprox(fitted_continuum_sigma(h, λ, terms), fitted_continuum_sigma(c, λ, terms);
                       rtol=CONTINUUM_SIGMA_RTOL, nans=true)
    end
end
same_coordinate(a::IMAPDOAS.WavelengthCoordinate, b::IMAPDOAS.WavelengthCoordinate) = a == b
same_coordinate(a::IMAPDOAS.DetectorCoordinate, b::IMAPDOAS.DetectorCoordinate) =
    a.detector_nm == b.detector_nm && a.detector_id == b.detector_id && a.reference_id == b.reference_id
same_coordinate(a, b) = false

"""
The product of `recipe` on `scene` written with `product`, checked against
the fits the run delivers, and the in-memory continuum model of a window in a
row (`memory_model(row, window)`).
"""
function product_and_models(recipe, scene, stem, product)
    run = Run(recipe; scene, output=stem * "." * product_extension(product.format), product)
    path = run_retrieval(run)
    delivered = delivered_soundings(run)
    check_product_fits(run, path; soundings=delivered)
    function memory_model(row, window)
        scene, results = delivered[row]
        k = only(k for (k, r) in enumerate(results) if window in r.windows && !isempty(r.fits))
        return continuum_model(first(results[k].fits), only(w for w in scene.groups[k] if w.window.id == window))
    end
    return (; run, path, memory_model)
end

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

"""A product format that writes a part of its file and fails."""
struct FullDisk <: RetrievalIO.ProductFormat end
RetrievalIO.create(::FullDisk, path::AbstractString, schema::RetrievalIO.ProductSchema, nrows::Integer) =
    (write(path, "half a file"); error("disk full"))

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
        # One product per spectra policy, each in another format: lists read back as one text
        # (CDF-5) or as lists (Zarr, netCDF-4), and a Zarr store is hashed as a directory.
        outputs = ("all" => ColumnarOutput(RetrievalIO.CDF5(), AllSpectra()),
                   "sampled" => ColumnarOutput(RetrievalIO.ZarrStore(RetrievalIO.Zstd(1, RetrievalIO.ByteShuffle())),
                                               SampledSpectra(3, 1e9, 1)),
                   "none" => ColumnarOutput(RetrievalIO.NetCDF4(RetrievalIO.Deflate(1, RetrievalIO.ByteShuffle())), NoSpectra();
                                            covariance=FullCovariance()))
        products = Dict(name => product_and_models(recipe, scene, joinpath(dir, name), o) for (name, o) in outputs)

        @testset "$name spectra" for (name, output) in outputs
            (; path, memory_model) = products[name]
            kept = rows_with_spectra(output.format, path)
            withheld = setdiff(CONTINUUM_FRAMES, kept)
            @test (name == "all" ? isempty(withheld) : name == "none" ? isempty(kept) : !isempty(kept) && !isempty(withheld))
            # Every row: each row reads its own coefficients and covariance.
            for row in CONTINUUM_FRAMES, window in ("a", "b")
                same_continuum(memory_model(row, window), continuum_model(output.format, path, row, window))
            end
            # The detector polynomial needs the row's stored spectra.
            for row in kept
                same_continuum(memory_model(row, "c"), continuum_model(output.format, path, row, "c"))
            end
            for row in withheld
                @test_throws "detector samples" continuum_model(output.format, path, row, "c")
            end
        end

        @testset "SIF terms, several rows in one call, an unknown window" begin
            (; path) = products["all"]
            format = RetrievalIO.CDF5()
            @test continuum_model(format, path, 1, "b").fluorescence isa IMAPDOAS.RelativeFluorescence
            @test continuum_model(format, path, 1, "a").fluorescence.shape isa IMAPDOAS.FlatFluorescenceShape
            @test continuum_model(format, path, 1, "c").fluorescence.shape isa IMAPDOAS.TabulatedFluorescenceShape
            # Several rows in one call give the models of one row at a time.
            many = continuum_model(format, path, collect(CONTINUUM_FRAMES), "a")
            @test all(isequal(m.coefficients, continuum_model(format, path, r, "a").coefficients)
                      for (r, m) in zip(CONTINUUM_FRAMES, many))
            @test_throws "no continuum window" continuum_model(format, path, 1, "z")
        end

        @testset "a mixed group: one table read, typed row assembly" begin
            (; path, run, memory_model) = products["sampled"]
            format = run.product.format
            kept = rows_with_spectra(format, path)
            for (row, m) in zip(kept, continuum_model(format, path, kept, "c"))
                same_continuum(memory_model(row, "c"), m)
            end
            # The spectra table is opened once and its variables are read once.
            p = IMAPDOAS.ColumnarProduct(format, path)
            s1, _ = IMAPDOAS.spectra_row(p, MIXED_GROUP, first(kept))
            s2, _ = IMAPDOAS.spectra_row(p, MIXED_GROUP, last(kept))
            @test first(kept) != last(kept) && s1 === s2
            # The Legendre window of the group leaves fill in the detector-coordinate columns.
            reference = RetrievalIO.read_variable(format, path, MIXED_GROUP * "__continuum_detector_reference_id")
            @test all(isnan, reference[1, :]) && all(isfinite, reference[2, :])
            # Row assembly of a product of the mixed group alone: the group's types share its fits'
            # compilation with the three-window recipe.
            mixed = Run(read_recipe(continuum_science(dir; log_window=false)); scene, output=joinpath(dir, "mixed.nc"),
                        product=ColumnarOutput(RetrievalIO.CDF5(), AllSpectra()))
            check_row_assembly(mixed, mixed.product, [(s, retrieve(mixed.recipe, s)) for s in prepare(mixed)])
        end

        @testset "catalog of scene-file products" begin
            entries = [catalog_entry(o.format, products[name].path) for (name, o) in outputs]
            path = write_catalog(RetrievalIO.ZarrStore(), joinpath(dir, "catalog.zarr"), entries)
            back(name) = RetrievalIO.read_variable(RetrievalIO.ZarrStore(), path, name)
            @test back("rows") == fill(length(CONTINUUM_FRAMES), 3) && all(isnan, back("time_start"))
            @test all(==(RetrievalIO.default_fill(Int64)), back("orbit"))
            # A Zarr store's hash covers its files: it changes with any of them.
            sampled = products["sampled"].path
            @test back("product_sha256")[2] == IMAPDOAS.content_sha256(RetrievalIO.ZarrStore(), sampled)
            @test back("product_file") == ["all.nc", "sampled.zarr", "none.nc"] && all(>(0), back("rows_fitted"))
            @test !isempty(back("spectra_file")[2]) && isempty(back("spectra_file")[3])
            touch(joinpath(sampled, "extra"))
            @test IMAPDOAS.content_sha256(RetrievalIO.ZarrStore(), sampled) != back("product_sha256")[2]
            rm(joinpath(sampled, "extra"))
            # Pinned bug: a catalog that failed half-way stayed at its path and blocked the next try.
            retried = joinpath(dir, "retried.nc")
            @test_throws "disk full" write_catalog(FullDisk(), retried, entries)
            @test !ispath(retried)
            @test isfile(write_catalog(RetrievalIO.CDF5(), retried, entries))
        end

        @testset "a scene SIF shape is flagged, not stored" begin
            shaped = continuum_scene(dir; scene_shape=true, name="shaped-scene.h5")
            (; path, memory_model) = product_and_models(recipe, shaped, joinpath(dir, "shaped"), ColumnarOutput(RetrievalIO.CDF5(), AllSpectra()))
            @test memory_model(1, "a").fluorescence.shape isa IMAPDOAS.TabulatedFluorescenceShape
            flags = RetrievalIO.read_variable(RetrievalIO.CDF5(), path, MIXED_GROUP * "__continuum_scene_sif_shape")
            @test all(==(IMAPDOAS.SCENE_SIF_SHAPE_TABULATED), flags[1, :]) && all(==(IMAPDOAS.SCENE_SIF_SHAPE_NONE), flags[2, :])
            @test_throws "scene's tabulated SIF shape" continuum_model(RetrievalIO.CDF5(), path, 1, "a")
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
