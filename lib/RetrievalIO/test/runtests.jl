using Test
include(joinpath(@__DIR__, "helpers.jl"))

const FORMATS = [("cdf5", CDF5(), ".nc"), ("netcdf4", NetCDF4(), ".nc"),
                 ("netcdf4-deflate", NetCDF4(Deflate(1, ByteShuffle())), ".nc"),
                 ("zarr", ZarrStore(), ".zarr"), ("zarr-zstd", ZarrStore(Zstd(1, ByteShuffle())), ".zarr"),
                 ("zarr-lz4", ZarrStore(LZ4(1, BitShuffle()); chunk_target_bytes=1 << 16), ".zarr")]

@testset "RetrievalIO" begin
    mktempdir() do dir
        @testset "$label read-back" for (label, format, ext) in FORMATS
            path = write_product(format, joinpath(dir, label * ext))
            for name in ("sounding_id", "latitude", "xgas", "profile", "averaging_kernel", "radiance_a",
                         "radiance_b", "pixel_count_b", "quality", "state_value")
                @test same(read_variable(format, path, name), expected(name))
            end
            @test read_variable(format, path, "status") == expected("status")
            flag = read_variable(format, path, ROW_WRITTEN_VARIABLE)
            @test all(flag[SKIPPED] .== 0) && count(==(1), flag) == NSOUNDINGS - length(SKIPPED)
        end

        @testset "independent readers" begin
            nc = joinpath(dir, "cdf5.nc")
            @test read(nc, 4) == UInt8['C', 'D', 'F', 0x05]
            NCDatasets.NCDataset(nc) do ds
                                @test size(ds["averaging_kernel"]) == (NLEVELS, NLEVELS, NSOUNDINGS)
                @test ds["profile"].var[:, 5] == row_values(5).profile
                @test ismissing(ds["xgas"][first(SKIPPED)])         # fill is masked by CF decoding
                @test ds["pressure"][:] == collect(range(1000.0, 50.0; length=NLEVELS))
                @test ds.attrib["rows_written"] == NSOUNDINGS - length(SKIPPED)
                @test ds.attrib["sources"] == "a.h5\nb.h5"           # classic: string lists as lines
                @test ds["radiance_b"].attrib["_FillValue"] |> isnan
            end
            z = Zarr.zopen(joinpath(dir, "zarr-zstd.zarr"); consolidated=true)
            @test z["radiance_a"][:, 9] == row_values(9).radiance_a
            @test z["averaging_kernel"][:, :, 10] == row_values(10).averaging_kernel
            @test z.attrs["sources"] == ["a.h5", "b.h5"]
            @test isnan(z["xgas"][first(SKIPPED)])
            @test z["pressure"][:] == collect(range(1000.0, 50.0; length=NLEVELS))   # statics in Zarr
            @test read_variable(ZarrStore(), joinpath(dir, "zarr.zarr"), "pressure") == collect(range(1000.0, 50.0; length=NLEVELS))
        end

        @testset "CDF-5 header matches netCDF-C" begin
            s = profile_schema()
            ours = joinpath(dir, "header-ours.nc")
            finalize!(create(CDF5(), ours, s, NSOUNDINGS))
            library = joinpath(dir, "header-library.nc")
            RetrievalIO.create_classic_header(library, s, NSOUNDINGS)
            @test filesize(ours) == filesize(library)
            # Identical header, reserve and offsets; only the static data
            # (written by `create`) differ from the library's empty file.
            data = minimum(v.start for v in RetrievalIO.read_classic_header(library).variables)
            @test read(ours)[1:data] == read(library)[1:data]
            @test [v.start for v in RetrievalIO.read_classic_header(ours).variables] ==
                  [v.start for v in RetrievalIO.read_classic_header(library).variables]
            ncdump = Sys.which("ncdump")
            isnothing(ncdump) || @test success(`$ncdump -h $(joinpath(dir, "cdf5.nc"))`)
            isnothing(ncdump) || @test occursin("rows_written = 967", read(`$ncdump -h $(joinpath(dir, "cdf5.nc"))`, String))
        end

        @testset "deterministic bytes" begin
            a = write_product(CDF5(), joinpath(dir, "det-a.nc"); seed=2, tasks=1)
            b = write_product(CDF5(), joinpath(dir, "det-b.nc"); seed=3, tasks=8)
            @test read(a) == read(b)
            za = write_product(ZarrStore(Zstd(1, ByteShuffle())), joinpath(dir, "det-a.zarr"); seed=2, tasks=1)
            zb = write_product(ZarrStore(Zstd(1, ByteShuffle())), joinpath(dir, "det-b.zarr"); seed=5, tasks=8)
            files(p) = sort!([relpath(joinpath(r, f), p) for (r, _, fs) in walkdir(p) for f in fs])
            @test files(za) == files(zb)
            @test all(read(joinpath(za, f)) == read(joinpath(zb, f)) for f in files(za))
        end

        @testset "rows written once" begin
            s = profile_schema()
            w = create(CDF5(), joinpath(dir, "twice.nc"), s, 10)
            write_rows!(w, make_batch(s, [1, 2]))
            @test_throws ArgumentError write_rows!(w, make_batch(s, [2, 3]))
            finalize!(w)
        end

        @testset "killed mid-write: CDF-5 readable and resumable, Zarr flags imply data" begin
            # A separate process writes rows 1:300 (and Zarr rows of a few
            # chunks), says so, and is killed with SIGKILL before finalize!.
            nc, zr = joinpath(dir, "killed.nc"), joinpath(dir, "killed.zarr")
            script = """
            include($(repr(joinpath(@__DIR__, "helpers.jl"))))
            s = profile_schema()
            w = RetrievalIO.create(CDF5(), $(repr(nc)), s, NSOUNDINGS)
            RetrievalIO.write_rows!(w, make_batch(s, collect(1:300)))
            z = RetrievalIO.create(ZarrStore(; chunk_target_bytes=1 << 12, chunk_max_rows=128), $(repr(zr)), s, NSOUNDINGS)
            RetrievalIO.write_rows!(z, make_batch(s, collect(1:300)))
            RetrievalIO.write_rows!(z, make_batch(s, collect(513:540)))
            println("ready"); flush(stdout)
            sleep(600)
            """
            # These tests run under `Pkg.test` (locally and in CI), which builds a
            # temporary environment from test/Project.toml. The child runs in that
            # active environment, not in test/Project.toml, which has no manifest
            # in a fresh clone. A child that dies closes its output, so `readline`
            # returns at once; one that never reports is killed after CHILD_START_SECONDS.
            child = open(`$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`; read=true)
            watchdog = Timer(_ -> kill(child, Base.SIGKILL), CHILD_START_SECONDS)
            reply = readline(child)
            close(watchdog)
            kill(child, Base.SIGKILL)
            wait(child)
            reply == "ready" || error("the writer process did not start (it printed $(repr(reply)))")
            NCDatasets.NCDataset(nc) do ds
                @test ds["row_written"].var[300] == 1 && ds["row_written"].var[301] == 0
                @test ds["profile"].var[:, 300] == row_values(300).profile
            end
            r = reopen(CDF5(), nc)
            @test rows_written(r) == 300
            write_rows!(r, make_batch(profile_schema(), collect(301:NSOUNDINGS)))
            write_attributes!(r, Dict("resumed" => "yes"))     # header rewrite after reopen
            finalize!(r)
            @test read_variable(CDF5(), nc, "radiance_a")[:, NSOUNDINGS] == row_values(NSOUNDINGS).radiance_a
            @test read_variable(CDF5(), nc, "pressure") == collect(range(1000.0, 50.0; length=NLEVELS))
            @test read_variable(CDF5(), nc, "state_name") == read_variable(CDF5(), joinpath(dir, "cdf5.nc"), "state_name")
            @test RetrievalIO.read_classic_header(nc).attributes["resumed"] == "yes"
            # Zarr: every row flagged written has its data on disk.
            flag = read_variable(ZarrStore(), zr, ROW_WRITTEN_VARIABLE)
            ids = read_variable(ZarrStore(), zr, "sounding_id")
            profile = read_variable(ZarrStore(), zr, "profile")
            @test count(==(1), flag) > 0
            @test all(ids[r] == row_values(r).sounding_id && profile[:, r] == row_values(r).profile for r in findall(==(1), flag))
        end

        @testset "failed runs release their files" begin
            s = profile_schema()
            w = create(CDF5(), joinpath(dir, "abort.nc"), s, 10)
            bg = BackgroundWriter(w; tasks=2)
            put!(bg, make_batch(s, [1, 2]))
            RetrievalIO.abandon(bg)
            @test !isopen(w.io)
            # Pinned bug: `abandon` emptied the queue in a race with the writer tasks. It waited
            # forever for an item a task had just taken, or threw when a task had failed.
            @test all(_ -> abandoned_cleanly(0), 1:200)
            @test all(_ -> abandoned_cleanly(4), 1:200)
            # Filling a long missing run uses a bounded block.
            big = ProductSchema("sounding", [Dimension("pixel", 300_000)], [Variable("x", Float64, ["pixel"])])
            w = create(CDF5(), joinpath(dir, "fill.nc"), big, 50)
            @test (@allocated finalize!(w)) < 4 * RetrievalIO.FILL_BLOCK_BYTES     # not 50 rows x 2.4 MB
            @test all(isnan, read_variable(CDF5(), joinpath(dir, "fill.nc"), "x"))
        end

        @testset "a full disk is an error and keeps the old data" begin
            # Pinned bug: a large `write` that the disk could hold only in part went unnoticed, so
            # `recompress` replaced good chunks by truncated ones and returned normally.
            s = ProductSchema("sounding", [Dimension("pixel", 1000)], [Variable("x", Float32, ["pixel"])])
            x = rand(Xoshiro(1), Float32, 1000, 1000)                       # does not compress below the limit
            path = joinpath(dir, "full.zarr")
            w = create(ZarrStore(), path, s, size(x, 2))
            b = RowBatch(s, axes(x, 2))
            foreach(r -> set_row!(b, s, "x", r, x[:, r]), axes(x, 2))
            write_rows!(w, b)
            finalize!(w)
            files() = sort!([joinpath(root, f) for (root, _, names) in walkdir(dir) for f in names if occursin("full", root * f)])
            before = files()
            @test_throws "pwrite" with_file_size_limit(() -> recompress(path, LZ4(1, ByteShuffle())), FILE_SIZE_LIMIT_BYTES)
            @test files() == before
            @test read_variable(ZarrStore(), path, "x") == x
            # One chunk, and a CDF-5 header larger than the disk can hold.
            chunk = joinpath(path, "x", "0.0")
            @test_throws "pwrite" with_file_size_limit(() -> RetrievalIO.atomic_write(chunk, zeros(UInt8, 3 << 20)), FILE_SIZE_LIMIT_BYTES)
            @test files() == before && read_variable(ZarrStore(), path, "x") == x
            large = ProductSchema(s.row_dimension, s.dimensions, s.variables; attributes=Dict("recipe" => repeat("y", 2 << 20)))
            @test_throws "pwrite" with_file_size_limit(() -> create(CDF5(), joinpath(dir, "header.nc"), large, 1), FILE_SIZE_LIMIT_BYTES)
        end

        @testset "secondary table with its own row dimension" begin
            # A sampled-spectra table: own row dimension, index back to the main rows.
            sampled = collect(SAMPLE_EVERY:SAMPLE_EVERY:NSOUNDINGS)
            s = ProductSchema("sample", [Dimension("pixel_b", BAND_PIXELS.b)],
                              [Variable("sounding_row", Int64; attributes=Dict("long_name" => "row in the main product")),
                               Variable("radiance_b", Float32, ["pixel_b"])])
            for (format, ext) in ((CDF5(), ".nc"), (ZarrStore(), ".zarr"))
                w = create(format, joinpath(dir, "samples" * ext), s, length(sampled))
                b = RowBatch(s, eachindex(sampled))
                for (j, r) in enumerate(sampled)
                    set_row!(b, s, "sounding_row", j, Int64(r))
                    set_row!(b, s, "radiance_b", j, row_values(r).radiance_b)
                end
                write_rows!(w, b)
                path = finalize!(w)
                @test read_variable(format, path, "sounding_row") == sampled
                @test read_variable(format, path, "radiance_b")[1:BAND_PIXELS.b-7, 1] == row_values(sampled[1]).radiance_b
            end
        end

        @testset "compression post-pass" begin
            path = write_product(ZarrStore(), joinpath(dir, "post.zarr"))
            recompress(path, Zstd(1, ByteShuffle()); tasks=4)
            @test !any(startswith("post.zarr."), readdir(dir))       # the old store and the temporary one are gone
            @test same(read_variable(ZarrStore(), path, "averaging_kernel"), expected("averaging_kernel"))
            @test Zarr.zopen(path; consolidated=true)["radiance_a"][:, 3] == row_values(3).radiance_a
        end

        @testset "schema errors" begin
            s = profile_schema()
            b = RowBatch(s, [1])
            @test_throws DimensionMismatch set_row!(b, s, "radiance_a", 1, rand(Float32, BAND_PIXELS.a + 1))
            @test_throws ArgumentError set_row!(b, s, "radiance_a", 1, rand(Float64, 3))
            @test_throws ArgumentError ProductSchema("sounding", [], [Variable("x", Float32, ["nope"])])
            @test_throws ArgumentError create(NetCDF4(LZ4(1, NoShuffle())), joinpath(dir, "lz4.nc"), s, 4)
            @test_throws ArgumentError check_format(NetCDF4(Deflate(1, BitShuffle())))
            @test_throws ArgumentError check_format(NetCDF4(Deflate(1, NoShuffle()), Contiguous()))
            @test check_format(ZarrStore(LZ4(1, BitShuffle()))) isa ZarrStore
            @test_throws ArgumentError ProductSchema("sounding", [Dimension("text8", 8)], [])
            @test_throws ArgumentError ProductSchema("sounding", [], [Variable("x", Float32; attributes=Dict("_FillValue" => 0f0))])
            @test_throws DimensionMismatch write_rows!(create(CDF5(), joinpath(dir, "bad.nc"), s, 4),
                                                       RowBatch([1], [UInt8[] for _ in s.variables]))
            # Very large rows: fewer rows per Zarr chunk instead of 256 x row size.
            big = ProductSchema("sounding", [Dimension("pixel", 300_000)], [Variable("x", Float64, ["pixel"])])
            @test RetrievalIO.chunk_rows(ZarrStore(), big, big.variables[1], 1000) == 2       # power of two
            @test RetrievalIO.chunk_rows(ZarrStore(), s, s.variables[1], NSOUNDINGS) == NSOUNDINGS
        end

        @testset "names" begin
            ok(name) = ProductSchema("sounding", [Dimension("1d", 2)], [Variable(name, Float64, ["1d"])])
            for name in ("o2+wco2.1.state", "2abc", "café", "_x", "a b", "o2a__P0")
                @test ok(name) isa ProductSchema
            end
            nfd = "café"
            for name in (nfd, "", "a/b", ".x", "../escaped", "trailing ", "a\tb", "a\x7fb", "-x")
                @test_throws ArgumentError ok(name)
            end
            @test_throws ArgumentError ProductSchema("sounding", [Dimension("a/b", 2)], [])
            @test_throws ArgumentError ProductSchema("sounding ", [], [])
            @test_throws ArgumentError ProductSchema("sounding", [], []; attributes=Dict("bad/name" => 1))
            @test_throws ArgumentError ProductSchema("sounding", [], [Variable("x", Float64; attributes=Dict("" => 1))])
            @test_throws ArgumentError ProductSchema("sounding", [], [Variable("x", Float64; attributes=Dict("_ARRAY_DIMENSIONS" => "x"))])
            @test_throws ArgumentError ProductSchema("sounding", [Dimension("k", 2)], [Variable("m", Float64, ["k", "k"])])
            @test_throws ArgumentError ProductSchema("sounding", [], [Variable("x", Float64)];
                                                     statics=[StaticVariable("x", fill(1.0), String[])])
            # The reviewer's Zarr path traversal is rejected before any file exists.
            escaped = joinpath(dir, "escaped")
            @test_throws ArgumentError create(ZarrStore(), joinpath(dir, "t.zarr"),
                                              ProductSchema("r", [], [Variable("../escaped", Float64)]), 3)
            @test !ispath(escaped) && !ispath(joinpath(dir, "t.zarr"))
        end

        @testset "text" begin
            s = ProductSchema("r", [], [Variable("t", FixedText{4})])
            b = RowBatch(s, [1])
            @test set_row!(b, s, "t", 1, "abcd") isa RowBatch
            @test_throws ArgumentError set_row!(b, s, "t", 1, "abcde")
            @test_throws ArgumentError set_row!(b, s, "t", 1, "a\0b")
            @test_throws ArgumentError FixedText{8}("x\0")
            @test_throws ArgumentError Variable("t", FixedText{0})
            @test_throws ArgumentError ProductSchema("r", [], []; attributes=Dict("a" => "x\0y"))
        end

        @testset "fill marking" begin
            nc = joinpath(dir, "cdf5.nc")
            NCDatasets.NCDataset(nc) do ds
                @test !haskey(ds["sounding_id"].attrib, "_FillValue")
                @test !haskey(ds["row_written"].attrib, "_FillValue")
                @test haskey(ds["xgas"].attrib, "_FillValue")
                @test ds["row_written"][first(SKIPPED)] == 0                 # not masked: 0 is a value
                @test ds["sounding_id"][first(SKIPPED)] == RetrievalIO.default_fill(Int64)
            end
            NCDatasets.NCDataset(joinpath(dir, "netcdf4.nc")) do ds
                @test !haskey(ds["sounding_id"].attrib, "_FillValue") && !haskey(ds["row_written"].attrib, "_FillValue")
            end
            z = joinpath(dir, "zarr-zstd.zarr")
            meta = RetrievalIO.read_json(joinpath(z, ".zmetadata"))["metadata"]
            @test meta["row_written/.zarray"]["fill_value"] === nothing
            @test meta["sounding_id/.zarray"]["fill_value"] === nothing
            @test meta["xgas/.zarray"]["fill_value"] == "NaN"
            zs = Zarr.zopen(z; consolidated=true)
            @test zs["row_written"][:] == read_variable(CDF5(), nc, ROW_WRITTEN_VARIABLE)
            # Every chunk of an unmarked variable exists, even when no row of it was delivered.
            s = ProductSchema("r", [], [Variable("id", Int64; marking=RetrievalIO.UnmarkedFill()), Variable("x", Float64)])
            p = joinpath(dir, "prefill.zarr")
            w = create(ZarrStore(; chunk_target_bytes=64), p, s, 40)
            b = RowBatch(s, [1]); set_row!(b, s, "id", 1, Int64(7)); set_row!(b, s, "x", 1, 1.5)
            write_rows!(w, b); finalize!(w)
            @test sort(readdir(joinpath(p, "id"))) == sort([".zarray", ".zattrs", string.(0:4)...])
            @test length(filter(!startswith("."), readdir(joinpath(p, "x")))) == 1
            @test read_variable(ZarrStore(), p, "id") == vcat(7, fill(RetrievalIO.default_fill(Int64), 39))
            for (format, path) in ((CDF5(), nc), (ZarrStore(), z))
                back, n = RetrievalIO.read_schema(format, path)
                @test n == NSOUNDINGS
                byname = Dict(v.name => v for v in back.variables)
                @test byname["sounding_id"].marking === RetrievalIO.UnmarkedFill()
                @test byname["xgas"].marking === RetrievalIO.MarkedFill()
                @test byname[ROW_WRITTEN_VARIABLE].fill == [0x00]
            end
            for (format, path) in ((CDF5(), nc), (ZarrStore(), z))
                @test RetrievalIO.read_attributes(format, path) == first(RetrievalIO.read_schema(format, path)).attributes
            end
            @test RetrievalIO.read_attributes(NetCDF4(), joinpath(dir, "netcdf4.nc"))["title"] == "synthetic profile retrieval"
            names = sort!(RetrievalIO.variable_names(CDF5(), nc))
            @test "pressure" in names && "xgas" in names && ROW_WRITTEN_VARIABLE in names
            @test sort!(RetrievalIO.variable_names(ZarrStore(), z)) == names
            @test sort!(RetrievalIO.variable_names(NetCDF4(), joinpath(dir, "netcdf4.nc"))) == names
        end

        @testset "schema fingerprint" begin
            s = profile_schema()
            f = RetrievalIO.schema_fingerprint(s)
            @test occursin(r"^[0-9a-f]{64}$", f)
            other = ProductSchema(s.row_dimension, s.dimensions, s.variables; statics=s.statics,
                                  attributes=Dict("title" => "another orbit", "date_created" => "today"))
            @test RetrievalIO.schema_fingerprint(other) == f                       # global attributes excluded
            changed = [v.name == "xgas" ? Variable("xgas", Float64; attributes=Dict("units" => "ppm")) : v for v in s.variables]
            @test RetrievalIO.schema_fingerprint(ProductSchema("sounding", s.dimensions, changed; statics=s.statics)) != f
            unmarked = [v.name == "xgas" ? Variable("xgas", Float64; attributes=v.attributes, marking=RetrievalIO.UnmarkedFill()) : v
                        for v in s.variables]
            @test RetrievalIO.schema_fingerprint(ProductSchema("sounding", s.dimensions, unmarked; statics=s.statics)) != f
            # Read back from files of different row counts: the same fingerprint.
            a = joinpath(dir, "fp-a.nc"); finalize!(create(CDF5(), a, s, 3))
            @test RetrievalIO.schema_fingerprint(first(RetrievalIO.read_schema(CDF5(), a))) == f
            @test RetrievalIO.schema_fingerprint(first(RetrievalIO.read_schema(CDF5(), joinpath(dir, "cdf5.nc")))) == f
            # JSON keeps no attribute element types (flag_values: UInt8 -> Int64), so a schema
            # read back from Zarr is not the written one; products store their fingerprint.
            @test first(RetrievalIO.read_schema(ZarrStore(), joinpath(dir, "zarr.zarr"))) isa ProductSchema
        end

        @testset "packed symmetric matrices" begin
            @test RetrievalIO.packed_length(6) == 21
            @test [RetrievalIO.packed_index(i, j) for i in 1:3 for j in 1:i] == 1:6
            @test_throws ArgumentError RetrievalIO.packed_index(1, 2)
            A = [1.0 2 4; 2 3 5; 4 5 6]
            v = RetrievalIO.pack_lower!(zeros(6), A)
            @test v == [1, 2, 3, 4, 5, 6]                     # (1,1),(2,1),(2,2),(3,1),(3,2),(3,3)
            @test RetrievalIO.unpack_lower(v) == A
            @test_throws DimensionMismatch RetrievalIO.unpack_lower(zeros(5))
            @test_throws DimensionMismatch RetrievalIO.pack_lower!(zeros(5), A)
            python = Sys.which("python3")
            if !isnothing(python) && success(`$python -c "import numpy"`)
                out = readchomp(`$python -c "import numpy as np; i, j = np.tril_indices(4); print(' '.join(f'{a+1},{b+1}' for a, b in zip(i, j)))"`)
                @test out == join(["$i,$j" for i in 1:4 for j in 1:i], " ")
            end
        end

        @testset "zero rows" begin
            s = profile_schema()
            for (label, format, ext) in FORMATS
                path = joinpath(dir, "empty-" * label * ext)
                w = create(format, path, s, 0)
                @test_throws BoundsError write_rows!(w, make_batch(s, [1]))
                write_attributes!(w, Dict("rows_written" => rows_written(w)))
                finalize!(w)
                @test size(read_variable(format, path, "averaging_kernel")) == (NLEVELS, NLEVELS, 0)
                @test isempty(read_variable(format, path, ROW_WRITTEN_VARIABLE))
                @test read_variable(format, path, "pressure") == collect(range(1000.0, 50.0; length=NLEVELS))
            end
            nc = joinpath(dir, "empty-cdf5.nc")
            @test RetrievalIO.read_schema(CDF5(), nc)[2] == 0
            NCDatasets.NCDataset(nc) do ds
                @test size(ds["averaging_kernel"]) == (NLEVELS, NLEVELS, 0) && ds.attrib["rows_written"] == 0
            end
            ncdump = Sys.which("ncdump")
            isnothing(ncdump) || @test success(`$ncdump -h $nc`)
            library = joinpath(dir, "empty-library.nc")
            RetrievalIO.create_classic_header(library, s, 0)
            ours = joinpath(dir, "empty-ours.nc"); finalize!(create(CDF5(), ours, s, 0))
            lh, oh = RetrievalIO.read_classic_header(library), RetrievalIO.read_classic_header(ours)
            @test [v.start for v in oh.variables] == [v.start for v in lh.variables]
            @test read(ours)[1:oh.header_bytes] == read(library)[1:lh.header_bytes]
            @test RetrievalIO.read_schema(ZarrStore(), joinpath(dir, "empty-zarr.zarr"))[2] == 0
        end

        @testset "header reserve" begin
            s = profile_schema()
            big = Dict("provenance_$i" => repeat("x", 1000) for i in 1:40)          # 40 kB of late attributes
            path = joinpath(dir, "reserve-small.nc")
            w = create(CDF5(; header_reserve_bytes=256), path, s, 50)
            write_rows!(w, make_batch(s, collect(1:50)))
            before = [v.start for v in RetrievalIO.read_classic_header(path).variables]
            write_attributes!(w, big)
            finalize!(w)                                               # rewritten with a larger header
            h = RetrievalIO.read_classic_header(path)
            @test all(h.attributes["provenance_$i"] == big["provenance_$i"] for i in 1:40)
            @test minimum(v.start for v in h.variables) > minimum(before)
            @test !any(startswith(f, "reserve-small.nc" * RetrievalIO.CDF5_REWRITE_SUFFIX) for f in readdir(dir))
            for name in ("profile", "radiance_b", "status", "sounding_id", ROW_WRITTEN_VARIABLE)
                @test isequal(read_variable(CDF5(), path, name), (x = read_variable(CDF5(), joinpath(dir, "cdf5.nc"), name); selectdim(x, ndims(x), 1:50)))
            end
            ncdump = Sys.which("ncdump")
            isnothing(ncdump) || @test success(`$ncdump $path`)
            NCDatasets.NCDataset(path) do ds
                @test ds["profile"].var[:, 50] == row_values(50).profile && ds.attrib["provenance_40"] == big["provenance_40"]
            end
            # Attributes known at creation size the reserve: late ones as large fit in place.
            known = ProductSchema(s.row_dimension, s.dimensions, s.variables; statics=s.statics,
                                  attributes=Dict("recipe" => repeat("y", 2 << 20)))
            @test RetrievalIO.header_reserve(CDF5(), known) > RetrievalIO.CDF5_HEADER_RESERVE_BYTES
            path = joinpath(dir, "reserve-known.nc")
            w = create(CDF5(), path, known, 5)
            start = [v.start for v in RetrievalIO.read_classic_header(path).variables]
            write_attributes!(w, Dict("late" => repeat("z", 2 << 20)))
            finalize!(w)
            @test [v.start for v in RetrievalIO.read_classic_header(path).variables] == start
            library = joinpath(dir, "reserve-library.nc")
            RetrievalIO.create_classic_header(library, known, 5)
            @test [v.start for v in RetrievalIO.read_classic_header(library).variables] == start
        end

        @testset "Zarr chunks nest in row_written chunks" begin
            # The reviewer's race: large rows, many tasks, random order, partial last chunk.
            s = ProductSchema("r", [Dimension("p", 750)], [Variable("x", Float32, ["p"]), Variable("k", Int64)])
            f = ZarrStore(Zstd(1, ByteShuffle()); chunk_target_bytes=3000 * 300, chunk_max_rows=1024)
            n = 5000
            p = joinpath(dir, "race.zarr")
            w = create(f, p, s, n)
            flag_rows = w.chunk_rows[RetrievalIO.row_flag_index(s)]
            @test flag_rows == 1024 && w.chunk_rows == [256, 1024, 1024]
            bg = BackgroundWriter(w; tasks=8)
            # Rows 1:2048 (two whole flag chunks) and 2000 others, in random order.
            delivered = shuffle(Xoshiro(3), vcat(1:2048, shuffle(Xoshiro(4), 2049:n)[1:2000]))
            for part in Iterators.partition(delivered, 37)
                b = RowBatch(s, part)
                for (j, r) in enumerate(part)
                    set_row!(b, s, "x", j, fill(Float32(r), 750 - r % 5))
                    set_row!(b, s, "k", j, Int64(r))
                end
                put!(bg, b)
            end
            close(bg)
            # Before finalize!: a row flagged written has its data on disk.
            flag = read_variable(f, p, ROW_WRITTEN_VARIABLE)
            k = read_variable(f, p, "k"); x = read_variable(f, p, "x")
            @test count(==(1), flag) >= 2048
            @test all(k[r] == r && x[1, r] == r for r in findall(==(1), flag))
            finalize!(w)
            k = read_variable(f, p, "k"); x = read_variable(f, p, "x")
            flag = read_variable(f, p, ROW_WRITTEN_VARIABLE)
            @test findall(==(1), flag) == sort(delivered)
            @test all(k[r] == r && x[1, r] == r && isnan(x[750, r]) == (r % 5 != 0) for r in delivered)
            @test Zarr.zopen(p; consolidated=true)["k"][:] == k
            @test_throws ArgumentError ZarrStore(; chunk_max_rows=1000)
        end

        @testset "bounded scratch" begin
            big = ProductSchema("sounding", [Dimension("pixel", 300_000)], [Variable("x", Float64, ["pixel"])])
            w = create(CDF5(), joinpath(dir, "scratch.nc"), big, 64)
            b = RowBatch(big, collect(1:64))                        # 64 rows × 2.4 MB
            write_rows!(w, RowBatch(big, Int[]))                     # compile
            @test (@allocated write_rows!(w, b)) < 2 * RetrievalIO.WRITE_SCRATCH_BYTES
            finalize!(w)
        end

        @testset "exports" begin
            for name in (:create, :Variable, :Dimension, :finalize!, :read_variable, :reopen, :schema)
                @test !Base.isexported(RetrievalIO, name)
                @test Base.ispublic(RetrievalIO, name)
            end
            @test Base.isexported(RetrievalIO, :ProductSchema)
        end

        python = Sys.which("python3")
        if !isnothing(python) && success(`$python -c "import xarray, netCDF4, zarr"`)
            @testset "Python readers" begin
                script = """
                import sys, numpy as np, xarray as xr, zarr
                nc = xr.open_dataset(sys.argv[1])
                z = xr.open_zarr(sys.argv[2])
                assert nc.averaging_kernel.dims == ("sounding", "level_2", "level")
                assert np.array_equal(nc.radiance_a.values, z.radiance_a.values, equal_nan=True)
                assert nc.status.values[0].decode() == "converged"
                assert int(nc.row_written.sum()) == int(z.row_written.sum())
                print(float(nc.xgas[4]))
                """
                # This host's Python netCDF4/h5py pair aborts at interpreter exit
                # (munmap_chunk); the checks above have run by then.
                out = readchomp(ignorestatus(`$python -c $script $(joinpath(dir, "cdf5.nc")) $(joinpath(dir, "zarr-zstd.zarr"))`))
                @test parse(Float64, out) == row_values(5).xgas
            end
        end
    end
end
