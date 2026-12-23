# Columnar products: declared from the run before the first sounding, they
# must hold every fit the run delivers at the position its names give, keep
# fill where a row lacks content, fail QA on values their declaration cannot
# hold, and have headers that depend only on the recipe and product options.
# Recipes beyond one plain window (a fire-only K I line with a detection
# screen, column ratios with cloud decisions) declare every value too. A run of
# prepared scenes fitted in chunks delivers the fits of one-by-one fitting, in
# order. An output path is written by one run at a time, holds a complete file or
# none, and is never replaced; the command line says whether a fit was accepted.

using Test, IMAPDOAS, HDF5, LinearAlgebra
const IM = IMAPDOAS
const RetrievalIO = IMAPDOAS.RetrievalIO
isdefined(Main, :ProductChecks) || Base.include(Main, joinpath(@__DIR__, "product_checks.jl"))
using Main.ProductChecks
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

const WRITER_FRAMES = 1:7
const WIDE_FRAME = 4            # sampled on a coarser detector grid: fewer pixels
# Chunked and one-by-one fits of a sounding, in posterior σ: a stacked solve sums in another order.
const CHUNKED_FIT_TOL = 1e-8

function writer_scene(dir; frames=WRITER_FRAMES, offset=0.0, name="observations.h5", window="red", radiance_scale_photons=nothing,
                      noise=0.001, observations=1)
    science = joinpath(dir, window == "red" ? "science.toml" : "science-$window.toml")
    write(science, """
        recipe_version=1
        [windows."$window"]
        range_nm=[769.96,770.26]
        reference_nm=771.0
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
            obs["radiance"] = repeat((0.8 + 0.01frame + offset) .* solar .+ 0.01, 1, observations)
            obs["noise_sigma"] = fill(noise, length(λ), observations)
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

# A fit with its states in another order than the recipe's: arrays on state
# axes permuted consistently, everything else unchanged. Plain NamedTuples, so
# no new fit type and no new method of a Base function.
const STATE_VECTORS = (:names, :units, :kinds, :state_window, :product_state, :state, :prior_mean, :prior_sigma,
                       :posterior_sigma)
const STATE_MATRICES = (:covariance, :averaging_kernel)
function permuted_fit(fit, o)
    vectors = (s => getproperty(fit, s)[o] for s in STATE_VECTORS if hasproperty(fit, s))
    matrices = (s => getproperty(fit, s)[o, o] for s in STATE_MATRICES if hasproperty(fit, s))
    columns = hasproperty(fit, :columns) ?
        (; columns=typeof(fit.columns)(k => merge(v, (; averaging_kernel=v.averaging_kernel[o])) for (k, v) in fit.columns)) : (;)
    return merge(fit, (; vectors..., matrices...), columns)
end

"""A fit whose state includes a name the recipe never declared."""
unknown_state_fit(fit) = merge(fit, (; names=vcat(fit.names[1:end-1], "red.undeclared")))

"""A CDF-5 product of `recipe` on `scene` that holds the fits the run delivers and passes QA."""
function scenario_product(recipe, scene, stem; spectra=AllSpectra())
    run = Run(recipe; scene, output=stem * ".nc", product=ColumnarOutput(RetrievalIO.CDF5(), spectra; batch_rows=2))
    path = run_retrieval(run)
    check_product_fits(run, path)
    check_units(run)
    header = RetrievalIO.read_classic_header(path)
    @test header.attributes["schema_violation_count"] == 0
    @test header.attributes["product_qa"] == "passed"
    return (; run, path)
end

"""Scene file of single-spectrum soundings: `spectra[i]` is a Dict of window ID => observation Dict."""
function scene_file(path, spectra; ids=100 .* eachindex(spectra), fire=falses(length(spectra)))
    h5open(path, "w") do f
        for (i, windows) in enumerate(spectra)
            node = create_group(f, "soundings/$i")
            attributes(node)["sounding_id"] = ids[i]
            attributes(node)["is_fire"] = UInt8(fire[i])
            for (w, obs) in windows
                g = create_group(node, "windows/$w")
                foreach(((k, v),) -> g[k] = v, obs)
            end
        end
    end
    return path
end

@testset "Columnar products" begin
    mktempdir() do dir
        science, scene = writer_scene(dir)
        recipe = read_recipe(science)
        job(output, product=ColumnarOutput(RetrievalIO.CDF5()); scene=scene) = Run(recipe; scene, output=joinpath(dir, output), product)
        delivered = delivered_soundings(job("delivered.nc"))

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

        @testset "every delivered fit, in batches written by two tasks" begin
            o = ColumnarOutput(RetrievalIO.CDF5(), AllSpectra(); batch_rows=3, writer_tasks=2, omit=())
            run = job("all.nc", o)
            path = run_retrieval(run)
            @test check_product_fits(run, path; soundings=delivered) == length(WRITER_FRAMES)
            @test all(==(1), RetrievalIO.read_variable(o.format, path, RetrievalIO.ROW_WRITTEN_VARIABLE))
            counts = RetrievalIO.read_variable(o.format, path, "red__window_channel_count")
            @test counts[1, WIDE_FRAME] < counts[1, 1]
            A = read_averaging_kernel(o.format, path, "red")
            S = read_covariance(o.format, path, "red")
            fit = only(only(delivered[2][2]).fits)
            @test A[:, :, 2] ≈ fit.averaging_kernel rtol=1e-6
            @test S[:, :, 2] ≈ fit.covariance rtol=1e-6
        end

        @testset "no spectra by default; sampled spectra by acceptance and by chi2" begin
            o = ColumnarOutput(RetrievalIO.CDF5())
            run = job("none.nc", o)
            path = run_retrieval(run)
            check_product_fits(run, path; soundings=delivered)
            @test !ispath(joinpath(dir, "none.spectra.nc"))
            @test !any(v -> v.name == "red__radiance", RetrievalIO.read_schema(RetrievalIO.CDF5(), path)[1].variables)
            # Every fit above the chi2 threshold: all are candidates, the cap keeps two plus the systematic frames.
            sampled = ColumnarOutput(RetrievalIO.CDF5(), SampledSpectra(3, 2.0, 2); batch_rows=2)
            run = job("sampled.nc", sampled)
            high_chi2(fit) = merge(fit, (; chi2=oftype(fit.chi2, 10)))
            path = write_transformed(run, high_chi2)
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
            # The spectra table holds the spectra of the rows it names, read back with each row's fit.
            transformed = [(scene, [merge(g, (; fits=high_chi2.(g.fits))) for g in results], products)
                           for (scene, results, products) in delivered]
            check_product_fits(run, path; soundings=transformed)
            @test count(row -> !isnothing(read_fit(sampled.format, path, row, "red").spectra), WRITER_FRAMES) == length(rows)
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
            permuted = write_transformed(job("permuted.nc", o), fit -> permuted_fit(fit, [2, 1]))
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
                @test_throws IM.ProductSchemaViolation write_transformed(job(name, o), unknown_state_fit)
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

        @testset "several observations in one sounding are an error before the first fit" begin
            _, columns = writer_scene(dir; name="columns.h5", observations=2)
            @test_throws "holds 2 observations" run_retrieval(job("columns.nc"; scene=columns))
            @test !ispath(joinpath(dir, "columns.nc"))
        end

        @testset "an output path holds one complete file or none" begin
            path = joinpath(dir, "one-writer.nc")
            hidden() = filter(startswith(".one-writer.nc"), readdir(dir))
            # A second run stops before its work while the first one writes, and does not touch its files.
            IM.write_output(path) do partial
                write(partial, "first")
                @test_throws "another run is writing" IM.write_output(p -> write(p, "second"), path)
                @test_throws "another run is writing" IM.check_output(path)
            end
            @test read(path, String) == "first" && isempty(hidden())
            @test_throws "already exists" IM.write_output(p -> write(p, "second"), path)
            # `validate` asks before a run: here for a directory that is a file.
            @test_throws "not a directory with write permission" IM.check_output(joinpath(path, "product.nc"))
            rm(path)
            @test isnothing(IM.check_output(path)) && isempty(hidden())
            # Shells append a slash to the name of a directory such as a Zarr store.
            @test IM.output_path(joinpath(dir, "store.zarr/")) == joinpath(dir, "store.zarr")
            # A file that appears during a run is not replaced.
            @test_throws "exists" IM.write_output(path) do partial
                write(partial, "second")
                write(path, "first")
            end
            @test read(path, String) == "first" && isempty(hidden())
            rm(path)
            # A killed run leaves its files behind; once its lock file is old, they do not stop a new run.
            write(joinpath(dir, ".one-writer.nc.partial-1-1"), "killed")
            lock = IM.output_lock_path(path)
            write(lock, "$(getpid()) $(gethostname())")
            @test_throws "another run is writing" IM.write_output(p -> write(p, "new"), path)
            run(`touch -t 202001010000 $lock`)
            @test_logs (:warn, r"stale") IM.write_output(p -> write(p, "new"), path)
            @test read(path, String) == "new" && hidden() == [".one-writer.nc.partial-1-1"]
        end

        @testset "exit status of a run" begin
            # Pinned bug: a run in which every fit failed ended like any other run.
            _, masked = writer_scene(dir; name="masked.h5", noise=NaN)
            for (name, file, status) in (("fitted", scene, 0), ("unfitted", masked, IM.NO_ACCEPTED_FIT_STATUS))
                toml = joinpath(dir, "$name.toml")
                write(toml, "run_version=1\nrecipe=\"$(basename(science))\"\nscene=\"$(basename(file))\"\noutput=\"$name.nc\"\n")
                @test redirect_stdio(() -> main(["run", toml]); stdout=devnull, stderr=devnull) == status
                @test isfile(joinpath(dir, "$name.nc"))
            end
        end

        @testset "odd names" begin
            # Dots and '+' in recipe IDs are kept; the separator is rejected.
            @test IM.check_id("o2.a+b", "window ID") == "o2.a+b"
            @test_throws ArgumentError IM.check_id("o2__a", "window ID")
            science, dotted = writer_scene(dir; name="dotted.h5", window="red.v2")
            run = Run(read_recipe(science); scene=dotted, output=joinpath(dir, "dotted.nc"),
                      product=ColumnarOutput(RetrievalIO.CDF5(), AllSpectra()))
            path = run_retrieval(run)
            check_product_fits(run, path)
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

        @testset "prepared scenes fitted in chunks" begin
            # Two soundings per chunk: the run streams the prepared scenes through stacked fits.
            # Frame 4 has its own detector sampling, so one chunk holds two stacks.
            run = job("chunks.nc", ColumnarOutput(RetrievalIO.CDF5()))
            @test run.sounding_batch_size == 1
            single = delivered_soundings(run)
            chunked = delivered_soundings(IM.with_fields(run; sounding_batch_size=2))
            @test [scene.sounding_id for (scene, _) in chunked] == [scene.sounding_id for (scene, _) in single] ==
                  1000 .+ collect(WRITER_FRAMES)
            compare_stacked(getindex.(chunked, 2), getindex.(single, 2); tol=CHUNKED_FIT_TOL)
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
            # A scene that gives the scale in every sounding declares photon radiance. The energy of a photon
            # is that at the reference wavelength (771 nm here), not at the window center (770.11 nm).
            photon_dir = mkpath(joinpath(dir, "photon"))
            _, photon_scene = writer_scene(photon_dir; radiance_scale_photons=2.5e19)
            photon = job("photon.nc", o; scene=photon_scene)
            g = only(IM.describe_product(photon, o).groups)
            @test g.sif_reference_nm == [771.0] && g.sif_to_mw_m2_sr_nm == IM.photon_to_mw_m2_sr_nm.(g.sif_reference_nm)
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
        end
    end
end

@testset "Columnar products of screened K I and column-ratio recipes" begin
    mktempdir() do dir
        @testset "fire splits and the potassium detection screen" begin
            # A fire-only K I line with detection: fire soundings and screen candidates fit the line
            # without SIF, the others SIF without the line. One group holds both variants.
            table, inputs = width_observation()
            line = table["windows"]["red"]["potassium"]
            line["detection"] = Dict("min_snr" => 3.0, "lorentz_hwhm_pm" => [7.5, 15.0, 30.0])
            line["fire_only"] = true
            line["plane"] = "surface"           # the line's emission through the surface path
            table["windows"]["red"]["emission"] = "apparent"
            red = inputs["red"]
            background = merge(red, Dict("radiance" => red["response"] * (0.8 .* red["solar"])))
            spectra = [Dict("red" => red), Dict("red" => background), Dict("red" => red), Dict("red" => background)]
            scene = scene_file(joinpath(dir, "potassium-scene.h5"), spectra; fire=[false, false, true, true])
            r = scenario_product(Recipe(table), scene, joinpath(dir, "potassium"))
            read_column(name) = RetrievalIO.read_variable(RetrievalIO.CDF5(), r.path, name)
            g = only(IM.describe_product(r.run, r.run.product).groups)
            @test issubset(["red.P0", "red.sif", "red.potassium_area", "width"], g.states)
            fitted = read_column("red__state_fitted")
            @test fitted[findfirst(==("red.potassium_area"), g.states), :] == [1, 0, 1, 1]
            @test fitted[findfirst(==("red.sif"), g.states), :] == [0, 1, 0, 0]
            @test read_column("red__fit_present") == [1, 1, 1, 1]
            @test read_column("is_fire") == [0, 0, 1, 1]
            @test read_column("potassium_candidate") == [1, 0, 1, 0]
        end

        @testset "column ratios and cloud decisions" begin
            run = read_run(joinpath(@__DIR__, "..", "examples", "spectroscopy", "run.toml"))
            config = IMAPDOAS.TOML.parse(run.recipe.snapshot.text)
            config["column_ratios"] = Dict("reference" => Dict("species" => "CO2", "numerator" => "co2", "reference" => true))
            recipe = Recipe(config; directory=dirname(run.recipe_path))
            r = scenario_product(recipe, run.scene, joinpath(dir, "ratios"); spectra=NoSpectra())
            value = RetrievalIO.read_variable(RetrievalIO.CDF5(), r.path, "column_ratios__reference__value")
            @test only(value) ≈ 1.04 atol = 1e-6         # as the noise-free fit of the same scene in model.jl
        end
    end
end
