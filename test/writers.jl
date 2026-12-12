# Columnar products: declared from the run before the first sounding, they
# must hold every value of the HDF5 sounding product of the same run at the
# position its names give, keep fill where a row lacks content, fail QA on
# values their declaration cannot hold, and have headers that depend only on
# the recipe and product options.

using Test, IMAPDOAS, HDF5, LinearAlgebra
import NCDatasets                       # netCDF-4 through RetrievalIO's NCDatasets extension
const IM = IMAPDOAS
const RetrievalIO = IMAPDOAS.RetrievalIO
include(joinpath(@__DIR__, "columnar_equivalence.jl"))

const WRITER_FRAMES = 1:7
const WIDE_FRAME = 4            # sampled on a coarser detector grid: fewer pixels

function writer_scene(dir; frames=WRITER_FRAMES, offset=0.0, name="observations.h5", window="red", radiance_scale_photons=nothing)
    science = joinpath(dir, window == "red" ? "science.toml" : "science-$window.toml")
    write(science, """
        recipe_version=1
        [windows."$window"]
        range_nm=[769.96,770.26]
        emission="apparent"
        """)
    scene = joinpath(dir, name)
    h5open(scene, "w") do f
        for frame in frames
            step = frame == WIDE_FRAME ? 0.003 : 0.002
            λ = collect(769.96:step:770.26)
            solar = @. 1 - 0.4 * exp(-((λ - 770.05) / 0.02)^2)
            node = create_group(f, "soundings/$frame")
            attributes(node)["sounding_id"] = 1000 + frame
            attributes(node)["frame"] = frame
            attributes(node)["footprint"] = 1
            obs = create_group(node, "windows/$window")
            obs["wavelength_nm"] = λ
            obs["detector_nm"] = λ
            obs["response"] = Matrix{Float64}(LinearAlgebra.I, length(λ), length(λ))
            obs["solar"] = solar
            obs["radiance"] = (0.8 + 0.01frame + offset) .* solar .+ 0.01
            obs["noise_sigma"] = fill(0.001, length(λ))
            isnothing(radiance_scale_photons) || (obs["radiance_scale_photons"] = radiance_scale_photons)
        end
    end
    return science, scene
end

# Drive the product interface the way `write_retrieval` does, with the fits
# passed through `transform` (to inject what a declaration must reject).
function write_transformed(run, transform)
    scenes = prepare(run)
    prior_sources = Dict{String,UInt32}()
    ids = Int64[]
    IM.with_product(run.product, run) do f
        IM.record_product_metadata!(f, run)
        for scene in scenes
            result = [merge(g, (; fits=[transform(fit) for fit in g.fits])) for g in retrieve(run.recipe, scene)]
            push!(ids, scene.sounding_id)
            IM.write_sounding!(f, length(ids), scene, result; prior_sources, recipe=run.recipe)
        end
        IM.finish_product!(f, run.recipe, ids, prior_sources, nothing)
    end
end

"""Every HDF5 value is declared and equal, for the main table (and the spectra table when sampled)."""
function check_equivalence(run, h5, path)
    d = IM.describe_product(run, run.product)
    check = compare_with_hdf5(d, h5, ColumnarReader(run.product.format, path))
    @test isempty(check.undeclared)
    @test isempty(check.mismatches)
    isempty(check.mismatches) || foreach(println, first(check.mismatches, 10))
    isempty(check.undeclared) || println("undeclared: ", check.undeclared)
    return check
end

# A fit with its states in another order than the recipe's: arrays on state
# axes permuted consistently, everything else unchanged.
struct PermutedFit{F}
    fit::F
    order::Vector{Int}
end
function Base.getproperty(x::PermutedFit, s::Symbol)
    f, o = getfield(x, :fit), getfield(x, :order)
    s in (:names, :units, :kinds, :state_window, :product_state, :state, :prior_mean, :prior_sigma, :posterior_sigma) &&
        return getproperty(f, s)[o]
    s in (:covariance, :averaging_kernel) && return getproperty(f, s)[o, o]
    s === :columns && return Dict(k => merge(v, (; averaging_kernel=v.averaging_kernel[o])) for (k, v) in f.columns)
    return getproperty(f, s)
end
Base.hasproperty(x::PermutedFit, s::Symbol) = hasproperty(getfield(x, :fit), s)
Base.get(x::PermutedFit, s::Symbol, default) = hasproperty(x, s) ? getproperty(x, s) : default
Base.propertynames(x::PermutedFit) = propertynames(getfield(x, :fit))

"""A fit whose state includes a name the recipe never declared."""
struct UnknownStateFit{F}
    fit::F
end
Base.getproperty(x::UnknownStateFit, s::Symbol) = s === :names ?
    vcat(getfield(x, :fit).names[1:end-1], "red.undeclared") : getproperty(getfield(x, :fit), s)
Base.hasproperty(x::UnknownStateFit, s::Symbol) = hasproperty(getfield(x, :fit), s)
Base.get(x::UnknownStateFit, s::Symbol, default) = hasproperty(x, s) ? getproperty(x, s) : default

@testset "Columnar products" begin
    mktempdir() do dir
        science, scene = writer_scene(dir)
        recipe = read_recipe(science)
        job(output, product=SoundingGroupsHDF5(); scene=scene) = Run(recipe; scene, output=joinpath(dir, output), product)
        legacy = run_retrieval(job("legacy.h5"))
        formats = (RetrievalIO.CDF5() => "all.nc", RetrievalIO.ZarrStore(RetrievalIO.Zstd(1, RetrievalIO.ByteShuffle())) => "all.zarr",
                   RetrievalIO.NetCDF4(RetrievalIO.Deflate(1, RetrievalIO.ByteShuffle())) => "all4.nc")

        @testset "declared before the first sounding" begin
            o = ColumnarOutput(RetrievalIO.CDF5(), AllSpectra())
            d = IM.describe_product(job("x.nc", o), o)
            g = only(d.groups)
            @test g.name == "red" && g.states == ["red.P0", "red.sif"] && g.windows == ["red"]
            # Pixel capacity: the longest detector grid any sounding of the scene file has.
            @test g.pixel_capacity == [length(769.96:0.002:770.26)]
            @test !isempty(d.schema_sha256)
            # Names use the separator; no dots between components.
            @test all(v -> !occursin(".1.", v.name), d.main.schema.variables)
            @test "red__states" in [s.name for s in d.main.schema.statics]
        end

        @testset "$(nameof(typeof(format))) holds every HDF5 value" for (format, name) in formats
            o = ColumnarOutput(format, AllSpectra(); batch_rows=3, writer_tasks=2, omit=())
            run = job(name, o)
            path = run_retrieval(run)
            check = check_equivalence(run, legacy, path)
            @test check.compared > 100
            @test all(==(1), RetrievalIO.read_variable(format, path, RetrievalIO.ROW_WRITTEN_VARIABLE))
            counts = RetrievalIO.read_variable(format, path, "red__window_channel_count")
            @test counts[1, WIDE_FRAME] < counts[1, 1]
            A = read_averaging_kernel(format, path, "red")
            S = read_covariance(format, path, "red")
            h5open(legacy) do f
                @test A[:, :, 2] ≈ read(f["soundings/2/red/1/averaging_kernel"]) rtol=1e-6
                @test S[:, :, 2] ≈ read(f["soundings/2/red/1/covariance"]) rtol=1e-6
            end
        end

        @testset "no spectra by default; sampled spectra by acceptance and by chi2" begin
            o = ColumnarOutput(RetrievalIO.CDF5())
            run = job("none.nc", o)
            path = run_retrieval(run)
            check_equivalence(run, legacy, path)
            @test !ispath(joinpath(dir, "none.spectra.nc"))
            @test !any(v -> v.name == "red__radiance", RetrievalIO.read_schema(RetrievalIO.CDF5(), path)[1].variables)
            # Every fit above the chi2 threshold: all are candidates, the cap keeps two plus the systematic frames.
            sampled = ColumnarOutput(RetrievalIO.CDF5(), SampledSpectra(3, 2.0, 2); batch_rows=2)
            run = job("sampled.nc", sampled)
            path = write_transformed(run, fit -> merge(fit, (; chi2=oftype(fit.chi2, 10))))
            spectra = joinpath(dir, "sampled.spectra.nc")
            rows = RetrievalIO.read_variable(RetrievalIO.CDF5(), spectra, IM.SPECTRA_ROW_INDEX_VARIABLE)
            reasons = RetrievalIO.read_variable(RetrievalIO.CDF5(), spectra, IM.SPECTRA_SELECTION_VARIABLE)
            systematic = [f for f in WRITER_FRAMES if mod(f, 3) == 0]
            @test count(r -> r & IM.SPECTRA_SELECTION_BITS.systematic != 0, reasons) == length(systematic)
            @test count(r -> r & IM.SPECTRA_SELECTION_BITS.systematic == 0, reasons) == 2
            @test all(r -> r & IM.SPECTRA_SELECTION_BITS.chi2 != 0, reasons)
            @test issorted(rows)
            # The capped subsample is the two smallest hashes among the non-systematic frames.
            others = [f for f in WRITER_FRAMES if !(f in systematic)]
            kept = sort(others; by=f -> (IM.spectra_selection_hash(1000 + f), f))[1:2]
            @test sort(rows .+ 1) == sort(vcat(systematic, kept))
            d = IM.describe_product(run, sampled)
            index = Dict(Int(r) + 1 => k for (k, r) in enumerate(rows))
            check = compare_with_hdf5(d, legacy, ColumnarReader(RetrievalIO.CDF5(), spectra); table=d.spectra,
                                      rows=sort(collect(keys(index))), rowmap=i -> index[i])
            @test isempty(check.mismatches) && check.compared > 10
            # By acceptance: rejected fits are candidates.
            strict = ColumnarOutput(RetrievalIO.CDF5(), SampledSpectra(1000, 1e9, 1000))
            path = write_transformed(job("rejected.nc", strict), fit -> merge(fit, (; accepted=fit.chi2 > 0 && isodd(round(Int, 1e6 * fit.chi2)))))
            reasons = RetrievalIO.read_variable(RetrievalIO.CDF5(), joinpath(dir, "rejected.spectra.nc"), IM.SPECTRA_SELECTION_VARIABLE)
            @test !isempty(reasons) && all(r -> r == IM.SPECTRA_SELECTION_BITS.not_accepted, reasons)
            # Scenes without an L1B frame (frame 0) are sampled by a hash of (row, footprint): about 1/N of the
            # rows, and every footprint of interleaved footprints (rows k, k+8, …) is sampled.
            every8 = SampledSpectra(8, 2.0, 2)
            picked(row) = IM.selection_reason(every8, (; frame=0, footprint=0, l1b=nothing), (), row) == IM.SPECTRA_SELECTION_BITS.systematic
            slots = 1:80_000
            @test isapprox(count(picked, slots) / length(slots), 1 / 8; rtol=0.05)
            @test all(k -> count(picked, k:8:last(slots)) > 0, 1:8)
        end

        @testset "states are placed by name, never by length" begin
            o = ColumnarOutput(RetrievalIO.CDF5(), AllSpectra())
            plain = run_retrieval(job("plain.nc", o))
            permuted = write_transformed(job("permuted.nc", o), fit -> PermutedFit(fit, [2, 1]))
            for v in RetrievalIO.read_schema(RetrievalIO.CDF5(), plain)[1].variables
                @test isequal(RetrievalIO.read_variable(RetrievalIO.CDF5(), plain, v.name),
                              RetrievalIO.read_variable(RetrievalIO.CDF5(), permuted, v.name))
            end
            # A window vector as long as the state stays in window order.
            g = IM.GroupDescription("g", ["a", "b"], fill("radiance", 2), fill("legendre", 2), [0, 0], fill(770.0, 2), fill(NaN, 2), ["x", "y"],
                                    fill("1", 2), fill("k", 2), ["a", "b"], String[], String[], Int[], String[], IM.AbstractColumn[])
            v = (; state=[2, 1])
            row = zeros(Float32, 2)
            @test IM.place!(row, IM.OnWindows(), IM.Plain(), [1.0, 2.0], v, g) && row == [1, 2]
            @test IM.place!(row, IM.OnStates(), IM.Plain(), [1.0, 2.0], v, g) && row == [2, 1]
        end

        @testset "values the declaration cannot hold fail QA" begin
            for record in (IM.CountViolations(), IM.ViolationSoundings())
                o = ColumnarOutput(RetrievalIO.CDF5(); violations=record)
                name = "violating-$(nameof(typeof(record))).nc"
                @test_throws IM.ProductSchemaViolation write_transformed(job(name, o), UnknownStateFit)
                path = joinpath(dir, name)
                header = RetrievalIO.read_classic_header(path)
                @test header.attributes["schema_violation_count"] > 0
                @test startswith(header.attributes["product_qa"], "failed")
                @test occursin("red__state", header.attributes["schema_violations"])
                @test header.attributes["schema_violation_rows"] > 0
                # Debugging records the rows and sounding IDs (capped), not the soundings.
                @test haskey(header.attributes, "schema_violation_sounding_id") == (record isa IM.ViolationSoundings)
                @test !isfile(joinpath(dir, first(splitext(name)) * ".violations.h5"))
                @test all(isnan, RetrievalIO.read_variable(RetrievalIO.CDF5(), path, "red__state"))
            end
            @test_throws ArgumentError IM.describe_product(job("x.nc", ColumnarOutput(RetrievalIO.CDF5())),
                ColumnarOutput(RetrievalIO.CDF5(); pixel_capacity=Dict("blue" => 3)))
            @test_throws ArgumentError IM.product_output(Dict{String,Any}("format" => "netcdf", "omit" => ["state"]))
            @test IM.product_output(Dict{String,Any}("format" => "netcdf", "omit" => ["prior_trace"])).omit == (IM.PriorTraceContent(),)
        end

        @testset "odd names" begin
            # Dots and '+' in recipe IDs are kept; the separator is rejected.
            @test IM.check_id("o2.a+b", "window ID") == "o2.a+b"
            @test_throws ArgumentError IM.check_id("o2__a", "window ID")
            science, dotted = writer_scene(dir; name="dotted.h5", window="red.v2")
            run = Run(read_recipe(science); scene=dotted, output=joinpath(dir, "dotted.nc"),
                      product=ColumnarOutput(RetrievalIO.CDF5(), AllSpectra()))
            h5 = run_retrieval(Run(read_recipe(science); scene=dotted, output=joinpath(dir, "dotted-legacy.h5")))
            path = run_retrieval(run)
            check_equivalence(run, h5, path)
            @test "red.v2__state" in [v.name for v in RetrievalIO.read_schema(RetrievalIO.CDF5(), path)[1].variables]
        end

        @testset "headers depend only on the recipe and product options" begin
            o = ColumnarOutput(RetrievalIO.CDF5(), AllSpectra())
            _, other = writer_scene(dir; offset=0.05, name="other.h5")
            a = run_retrieval(job("a.nc", o))
            b = run_retrieval(job("b.nc", o; scene=other))
            ha, hb = RetrievalIO.read_classic_header(a), RetrievalIO.read_classic_header(b)
            @test ha.attributes["schema_sha256"] == hb.attributes["schema_sha256"]
            @test RetrievalIO.schema_fingerprint(first(RetrievalIO.read_schema(RetrievalIO.CDF5(), a))) ==
                  RetrievalIO.schema_fingerprint(first(RetrievalIO.read_schema(RetrievalIO.CDF5(), b))) ==
                  ha.attributes["schema_sha256"]
            # Byte-identical headers apart from the run attributes: same schema, same row count.
            d = IM.describe_product(job("a.nc", o), o)
            for n in (0, length(WRITER_FRAMES))
                p1, p2 = joinpath(dir, "h1-$n.nc"), joinpath(dir, "h2-$n.nc")
                for p in (p1, p2)
                    w = RetrievalIO.create(RetrievalIO.CDF5(), p, d.main.schema, n)
                    RetrievalIO.finalize!(w)
                end
                @test read(p1) == read(p2)
            end
            # An orbit without fitted soundings (every scene rejected) and an empty orbit declare the same schema.
            fingerprints = map((("empty.nc", 0), ("rejected-scenes.nc", 2))) do (name, n)
                run = job(name, o)
                sink = IM.ColumnarSink(o, IM.describe_product(run, o), joinpath(dir, name), joinpath(dir, name), n)
                IM.record_product_metadata!(sink, run)
                for i in 1:n
                    rejected = SpectralScene((), i, 1, Int64(5000 + i), UInt64(1), :l1_quality, false)
                    IM.write_sounding!(sink, i, rejected, (); prior_sources=Dict{String,UInt32}(), recipe=run.recipe)
                end
                IM.finish_product!(sink, run.recipe, Int64[], Dict{String,UInt32}(), nothing)
                path = joinpath(dir, name)
                n > 0 && @test RetrievalIO.read_variable(RetrievalIO.CDF5(), path, "status") == fill(UInt8(2), n)
                RetrievalIO.schema_fingerprint(first(RetrievalIO.read_schema(RetrievalIO.CDF5(), path)))
            end
            @test allequal(vcat(collect(fingerprints), ha.attributes["schema_sha256"]))
        end

        @testset "row assembly: typed and allocation-free" begin
            o = ColumnarOutput(RetrievalIO.CDF5(), AllSpectra(); omit=())
            run = job("assembly.nc", o)
            check_row_assembly(run, o, [(scene, retrieve(run.recipe, scene)) for scene in prepare(run)])
        end

        @testset "independent of the number of writer tasks" begin
            # 7 rows in batches of 2 (a partial last batch), sampled spectra: byte-identical apart from date_created's digits.
            # Same file name in two directories: the main and spectra tables name each other.
            masked(path) = replace(read(path, String), r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ" => "DATE")
            paths = map((1, 3)) do tasks
                o = ColumnarOutput(RetrievalIO.CDF5(), SampledSpectra(3, 2.0, 2); batch_rows=2, writer_tasks=tasks, omit=())
                write_transformed(job(joinpath("tasks$tasks", "tasks.nc"), o), fit -> merge(fit, (; chi2=oftype(fit.chi2, 10))))
            end
            @test masked(paths[1]) == masked(paths[2])
            @test masked(IM.spectra_table_path(paths[1])) == masked(IM.spectra_table_path(paths[2]))
            # A declared group without a fit in a row is not a violation (it keeps fill, fit_present = 0).
            d = IM.describe_product(job("x.nc", ColumnarOutput(RetrievalIO.CDF5())), ColumnarOutput(RetrievalIO.CDF5()))
            x = IM.Violations()
            @test IM.match_group(d, ["red"], 0, x, 1) == 0 && IM.violation_count(x) == 0
            @test IM.match_group(d, ["red"], 2, x, 1) == 1 && IM.violation_count(x) == 1
        end

        @testset "SIF energy conversion tables follow the declared radiance units" begin
            # h c / λ in mW m-2 sr-1 nm-1 per photons s-1 m-2 sr-1 um-1, and SIF from a product's amplitude.
            @test IM.photon_to_mw_m2_sr_nm(757.0) == 2.6241028496022833e-19
            @test IM.photon_to_mw_m2_sr_nm(771.0) == 2.5764537706211787e-19
            a, s, λ = 0.0123, 3.1e19, 771.0
            @test IM.sif_mw_m2_sr_nm(a, s, λ) == a * s * IM.photon_to_mw_m2_sr_nm(λ)
            # The bundled scene gives no radiance_scale_photons: its units are undeclared, so no conversion table.
            o = ColumnarOutput(RetrievalIO.CDF5(), NoSpectra())
            undeclared = only(IM.describe_product(job("units.nc", o), o).groups)
            @test all(isnan, undeclared.sif_to_mw_m2_sr_nm)
            statics = [s.name for s in IM.describe_product(job("units.nc", o), o).main.schema.statics]
            @test "red__sif_reference_nm" in statics && !("red__sif_to_mw_m2_sr_nm_per_photon_radiance" in statics)
            # A scene that gives the scale in every sounding declares photon radiance.
            photon_dir = mkpath(joinpath(dir, "photon"))
            _, photon_scene = writer_scene(photon_dir; radiance_scale_photons=2.5e19)
            photon = job("photon.nc", o; scene=photon_scene)
            g = only(IM.describe_product(photon, o).groups)
            @test g.sif_to_mw_m2_sr_nm == IM.photon_to_mw_m2_sr_nm.(g.sif_reference_nm)
            path = run_retrieval(photon)
            reference = RetrievalIO.read_variable(RetrievalIO.CDF5(), path, "red__sif_reference_nm")
            @test reference == g.sif_reference_nm
            @test RetrievalIO.read_variable(RetrievalIO.CDF5(), path, "red__sif_to_mw_m2_sr_nm_per_photon_radiance") ==
                  IM.photon_to_mw_m2_sr_nm.(reference)
        end

        @testset "self-description" begin
            path = joinpath(dir, "all.nc")
            schema, _ = RetrievalIO.read_schema(RetrievalIO.CDF5(), path)
            for v in schema.variables
                v.name == RetrievalIO.ROW_WRITTEN_VARIABLE && continue
                @test haskey(v.attributes, "units") && haskey(v.attributes, "long_name")
            end
            header = RetrievalIO.read_classic_header(path)
            for key in ("Conventions", "title", "product_version", "schema_version", "schema_sha256", "date_created",
                        "index_convention", "matrix_convention")
                @test haskey(header.attributes, key)
            end
            status = only(filter(v -> v.name == "red__status", schema.variables))
            @test status.eltype == UInt8 && occursin("converged", status.attributes["flag_meanings"])
            @test only(filter(v -> v.name == "sounding_id", schema.variables)).marking == RetrievalIO.UnmarkedFill()
            @test only(filter(v -> v.name == RetrievalIO.ROW_WRITTEN_VARIABLE, schema.variables)).marking == RetrievalIO.UnmarkedFill()
            @test occursin("A[i,j] = d x_hat_i / d x_j",
                           only(filter(v -> v.name == "red__averaging_kernel", schema.variables)).attributes["comment"])
            @test_throws ArgumentError IM.check_id("a__b", "window ID")
        end
    end
end
