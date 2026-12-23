# Columnar products of native OCO runs: a walking-prior run writes the L1B
# fields, every delivered fit and its sequence checkpoint, and a run can
# continue from it. The run-level quick K I screen adds its columns without
# changing the fits.
using Test, IMAPDOAS, HDF5, TOML, InstrumentOperator, Dates
using Printf: @sprintf
const RetrievalIO = IMAPDOAS.RetrievalIO
const I = IMAPDOAS
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures
isdefined(Main, :ProductChecks) || Base.include(Main, joinpath(@__DIR__, "product_checks.jl"))
using Main.ProductChecks

const L1B_ORBIT = 58704
const L1B_TARGET_FRAME = 3               # a target-mode frame: its spectra are always kept
const L1B_FIRST_TIME = DateTime(2025, 7, 15, 11, 27, 19)
# (footprint, frame) of undecodable operation-mode entries: two in rows the runs write, one outside them.
const L1B_UNDECODABLE_MODES = ((8, 2), (1, 5), (4, 7))
const L1B_FILLED = (8, 1)                # (footprint, frame) of a written row whose longitude the L1B lacks

"""The L1B fields of the columnar product, added to the offline L1B; the longitude of `L1B_FILLED` is the L1B fill."""
function add_l1b_fields!(path)
    h5open(path, "r+") do h
        nf, nt = size(read(h["SoundingGeometry/sounding_id"]))
        grid(f) = [f(fp, t) for fp in 1:nf, t in 1:nt]
        g = "SoundingGeometry/sounding_"
        h[g * "longitude"] = grid((fp, t) -> (fp, t) == L1B_FILLED ? -999999f0 : Float32(100 + fp - 0.5t))
        h[g * "solar_azimuth"] = grid((fp, t) -> Float32(120 + fp + t))
        h[g * "azimuth"] = grid((fp, t) -> Float32(200 - fp + t))
        h[g * "land_fraction"] = grid((fp, t) -> Float32(12.5fp))
        h[g * "land_water_indicator"] = grid((fp, t) -> Int8(mod(fp + t, 4)))
        # Codes on a leading character axis, as some NetCDF conversions store them. The
        # undecodable entries take the granule mode, ND, which is also their frames' own mode here.
        code(fp, t) = (fp, t) in L1B_UNDECODABLE_MODES ? "N?" : t == L1B_TARGET_FRAME ? "TG" : "ND"
        h[g * "operation_mode"] = [k <= 2 ? string(code(fp, t)[k]) : " " for k in 1:4, fp in 1:nf, t in 1:nt]
        h["Metadata/OperationMode"] = reshape(["N", "D"], 2, 1)
        h[g * "time_tai93"] = grid((fp, t) -> 1.0e9 + 0.333t + 0.01fp)
        h[g * "time_string"] = grid((fp, t) -> Dates.format(L1B_FIRST_TIME + Millisecond(333t + 10fp), "yyyy-mm-ddTHH:MM:SS.sss") * "Z")
        # Band-1 vertices clockwise on even footprints: stored counterclockwise.
        corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        vertex(fp, k) = iseven(fp) ? corners[mod1(2 - k, 4)] : corners[k]
        h["FootprintGeometry/footprint_vertex_latitude"] =
            [Float32(-40 + 10fp + t + 0.01b + 0.1vertex(fp, k)[2]) for k in 1:4, b in 1:3, fp in 1:nf, t in 1:nt]
        h["FootprintGeometry/footprint_vertex_longitude"] =
            [Float32(100 + fp - 0.5t + 0.1vertex(fp, k)[1]) for k in 1:4, b in 1:3, fp in 1:nf, t in 1:nt]
        h["Metadata/StartOrbitNumber"] = Int32[L1B_ORBIT]
    end
end

"""Every L1B field of the product row equals the L1B at its footprint and frame."""
function check_l1b_fields(nc, l1)
    read_nc(name) = RetrievalIO.read_variable(RetrievalIO.CDF5(), nc, name)
    frames, fps = read_nc("frame"), read_nc("footprint")
    header = RetrievalIO.read_classic_header(nc)
    attrs(name) = RetrievalIO.classic_variable(header, name).attributes
    @test header.attributes["orbit"] == L1B_ORBIT && !haskey(header.attributes, "l1b_missing_datasets")
    @test attrs("a__state")["coordinates"] == "time latitude longitude"
    @test !haskey(attrs("latitude"), "coordinates") && attrs("latitude")["bounds"] == "latitude_bounds"
    @test attrs("quality_flag")["flag_masks"] isa Vector{UInt64} && attrs("land_water_indicator")["flag_values"] isa Vector{Int8}
    h5open(l1) do f
        l1b(name) = read(f["SoundingGeometry/sounding_$name"])
        for (column, name) in (("latitude", "latitude"), ("solar_zenith_angle", "solar_zenith"), ("solar_azimuth_angle", "solar_azimuth"),
                               ("sensor_zenith_angle", "zenith"), ("sensor_azimuth_angle", "azimuth"),
                               ("land_fraction", "land_fraction"), ("land_water_indicator", "land_water_indicator"),
                               ("time_tai93", "time_tai93"), ("surface_altitude", "altitude"))
            stored, source = read_nc(column), l1b(name)
            @test all(isequal(stored[r], oftype(stored[r], source[fps[r], frames[r]])) for r in eachindex(frames))
        end
        longitude = read_nc("longitude")
        @test L1B_FILLED in zip(fps, frames)
        @test all(r -> (fps[r], frames[r]) == L1B_FILLED ? isnan(longitude[r]) : longitude[r] == l1b("longitude")[fps[r], frames[r]],
                  eachindex(frames))
        time = read_nc("time")
        @test all(r -> time[r] == Dates.datetime2unix(L1B_FIRST_TIME + Millisecond(333frames[r] + 10fps[r])), eachindex(frames))
        modes = read_nc("operation_mode")
        @test all(r -> IMAPDOAS.OCO_OPERATION_MODES[modes[r]+1] == (frames[r] == L1B_TARGET_FRAME ? "TG" : "ND"), eachindex(frames))
        # Each row that carries the granule mode instead of its own is marked, and the global
        # count covers the whole input granule, including soundings the run did not write.
        substituted = read_nc("operation_mode_substituted")
        granule = IMAPDOAS.read_oco_l1b(l1).operation_mode_substituted
        @test substituted == [UInt8(granule[fps[r], frames[r]]) for r in eachindex(frames)]
        @test count(==(1), substituted) == 2
        @test header.attributes["l1b_operation_mode_substituted_soundings"] == count(granule) ==
              length(L1B_UNDECODABLE_MODES)
        # Bounds: the band-1 vertices, counterclockwise.
        lat, lon = read_nc("latitude_bounds"), read_nc("longitude_bounds")
        @test size(lat) == (4, length(frames))
        @test all(r -> IMAPDOAS.signed_area(lat[:, r], lon[:, r]) > 0, eachindex(frames))
        source = read(f["FootprintGeometry/footprint_vertex_latitude"])
        @test all(r -> sort(lat[:, r]) == sort(source[:, 1, fps[r], frames[r]]), eachindex(frames))
    end
end

@testset "L1B fields: gaps, shapes, orientation, time" begin
    mktempdir() do dir
        # An L1B without most geometry datasets: listed, read as fill; a dataset of another shape is an error.
        l1 = joinpath(dir, "sparse.h5")
        offline_l1(l1; frames=3)
        g = IMAPDOAS.read_oco_l1b(l1)
        @test g.size == (8, 3) && isnothing(g.longitude) && isnothing(g.orbit)
        @test "SoundingGeometry/sounding_longitude" in g.absent && !("SoundingGeometry/sounding_latitude" in g.absent)
        l = IMAPDOAS.l1b_location(g, (; footprint=2, frame=3))
        @test isnothing(IMAPDOAS.l1b_value(l, Val(:longitude))) && IMAPDOAS.l1b_value(l, Val(:latitude)) == Float32(-40 + 20 + 3)
        @test !IMAPDOAS.special_mode(l)
        h5open(f -> f["SoundingGeometry/sounding_azimuth"] = zeros(Float32, 8, 2), l1, "r+")
        @test_throws "sounding_azimuth has shape" IMAPDOAS.read_oco_l1b(l1)
    end
    # A clockwise footprint across the antimeridian is stored counterclockwise.
    lat = reshape(Float32[0, 1, 1, 0], 4, 1, 1)
    lon = reshape(Float32[179.9, 179.9, -179.9, -179.9], 4, 1, 1)
    @test IMAPDOAS.signed_area(lat[:, 1, 1], lon[:, 1, 1]) < 0
    IMAPDOAS.counterclockwise!(lat, lon)
    @test IMAPDOAS.signed_area(lat[:, 1, 1], lon[:, 1, 1]) > 0 && lat[1] == 0 && lon[1] == 179.9f0
    # A time within a leap second is the following second; a non-time is NaN.
    @test IMAPDOAS.unix_seconds("2016-12-31T23:59:60.500Z") == Dates.datetime2unix(DateTime(2017, 1, 1)) + 0.5
    @test isnan(IMAPDOAS.unix_seconds("not a time"))
    # An L1B without time strings (archive files) gets its UTC time from TAI93: a sounding of orbit 58704a against its
    # own string, and the leap second of 2016 as the string gives it, 23:59:59.5 to 00:00:00.5, one second repeated.
    from_tai93 = IMAPDOAS.sounding_unix_seconds(nothing, [1026730681.22824, NaN])
    @test from_tai93[1] ≈ IMAPDOAS.unix_seconds("2025-07-15T10:57:51.228Z") atol = 5e-4 rtol = 0
    @test isnan(from_tai93[2])
    leap_tai93 = 24 * 365.25 * 86400 + 9     # start of 23:59:60: 24 years of 1993-2016 and the nine leap seconds before it
    @test IMAPDOAS.tai93_to_unix_seconds.(leap_tai93 .+ (-0.5, 0.5, 1.5)) ==
          IMAPDOAS.unix_seconds.(("2016-12-31T23:59:59.500Z", "2016-12-31T23:59:60.500Z", "2017-01-01T00:00:00.500Z"))
    # Catalog longitudes: the ends of the largest gap, west > east across the antimeridian.
    @test IMAPDOAS.longitude_extent([170.0, 179.0, -178.0, -170.0]) == (170.0, -170.0)
    @test IMAPDOAS.longitude_extent([-10.0, 5.0, 20.0]) == (-10.0, 20.0)
    @test all(isnan, IMAPDOAS.longitude_extent(Float64[]))
end

@testset "walking run, columnar product" begin
    mktempdir() do dir
        l1, met = joinpath(dir, "l1b.h5"), joinpath(dir, "met.h5")
        ids = offline_l1(l1; frames=8)
        add_l1b_fields!(l1)
        offline_met(met, ids; reduced=true)
        recipe_files(dir)
        file = walking_water_recipe!(dir)
        function job(name, frames, fps; prior=nothing, product=nothing)
            native = Dict{String,Any}("l1b" => l1, "met" => met, "frames" => frames, "footprints" => fps, "workers" => 2,
                                      "grid_step_nm" => 0.002, "pixel_ranges" => Dict("a" => [780, 833]))
            isnothing(prior) || (native["continue_from"] = prior)
            config = Dict{String,Any}("run_version" => 1, "recipe" => "science.toml", "output" => name,
                                      "precision" => "Float32", "oco" => native)
            isnothing(product) || (config["product"] = product)
            path = joinpath(dir, name * ".toml")
            open(io -> TOML.print(io, config; sorted=true), path, "w")
            return read_run(path)
        end
        columnar = Dict("format" => "netcdf", "spectra" => "all", "batch_rows" => 2, "writer_tasks" => 2, "omit" => String[])
        frames = [1, 2, 3, 4, 5, 6, 8]
        run = job("whole.nc", frames, [1, 8]; product=columnar)
        nc = run_retrieval(run)
        header = RetrievalIO.read_classic_header(nc)
        checkpoint = header.attributes["sequence_checkpoint_toml"]
        @test bytes2hex(IMAPDOAS.sha256(checkpoint)) == header.attributes["sequence_checkpoint_sha256"]
        @test [fp["footprint"] for fp in TOML.parse(checkpoint)["footprints"]] == [1, 8]
        @test header.dims[1].length == 2 * length(frames)
        check_units(run)
        # Pixel capacity from the configured pixel ranges; every delivered fit in its row.
        d = I.describe_product(run, run.product)
        @test only(d.groups).pixel_capacity == [length(780:833)]
        delivered = delivered_soundings(run)
        @test check_product_fits(run, nc; soundings=delivered) > 0
        @test header.attributes["rows_written"] == header.dims[1].length
        check_l1b_fields(nc, l1)
        g = IMAPDOAS.read_l1b(run)
        @test IMAPDOAS.special_mode(IMAPDOAS.l1b_location(g, (; footprint=1, frame=L1B_TARGET_FRAME)))
        @test !IMAPDOAS.special_mode(IMAPDOAS.l1b_location(g, (; footprint=1, frame=1)))
        @test isnothing(IMAPDOAS.l1b_location(g, (; footprint=1, frame=0)))
        @test header.attributes["schema_violation_count"] == 0
        # Row assembly of native soundings (detector maps, SpikeEOF, effective-oxygen-free group): typed and allocation-free.
        check_row_assembly(run, run.product, delivered)
        # Continue from a columnar product.
        part1 = run_retrieval(job("part1.nc", [1], [1, 8]; product=columnar))
        part2 = run_retrieval(job("part2.nc", [2, 3], [1, 8]; prior=part1, product=columnar))
        @test RetrievalIO.read_classic_header(part2).attributes["sequence_continued_from"] == basename(part1)
        # A catalog of both products: orbit, time range, extremes, counts and file hashes.
        entries = [catalog_entry(RetrievalIO.CDF5(), p) for p in (nc, part2)]
        catalog = write_catalog(RetrievalIO.NetCDF4(), joinpath(dir, "catalog.nc"), entries)
        back(name) = RetrievalIO.read_variable(RetrievalIO.NetCDF4(), catalog, name)
        @test back("orbit") == [L1B_ORBIT, L1B_ORBIT] && back("product_file") == basename.([nc, part2])
        @test back("product_sha256")[1] == bytes2hex(open(IMAPDOAS.sha256, nc))
        time = RetrievalIO.read_variable(RetrievalIO.CDF5(), nc, "time")
        @test back("time_start")[1] == minimum(time) && back("time_end")[1] == maximum(time)
        @test back("latitude_min")[1] == minimum(RetrievalIO.read_variable(RetrievalIO.CDF5(), nc, "latitude_bounds"))
        @test back("rows")[1] == back("rows_written")[1] == length(time) && 0 < back("rows_accepted")[1] <= back("rows_fitted")[1]
        @test back("product_qa") == ["passed", "passed"] && back("schema_sha256")[1] == header.attributes["schema_sha256"]
        @test back("l1b_sha256")[1] == header.attributes["l1b_sha256"] && length(back("imapdoas_source_sha256")[1]) == 64
    end
end

@testset "Quick K I screen in native sounding products" begin
    mktempdir() do dir
        l1, met = joinpath.(dir, ("l1b.h5", "met.h5"))
        ids = offline_l1(l1; frames=2)
        offline_met(met, ids; reduced=true)
        # The recipe type of native_oco.jl's bounded fits, so no type is compiled for this test alone.
        recipe_files(dir)
        shift_oxygen_recipe!(dir)
        function job(name, screen, format; overrides=nothing)
            config = Dict{String,Any}("run_version" => 1, "recipe" => "science.toml", "output" => name,
                          "detect_potassium_emission" => screen,
                          "sounding_batch_size" => 2,
                          "product" => Dict("format" => format),
                          "oco" => Dict("l1b" => l1, "met" => met, "footprints" => [1,8],
                                        "frames" => [1,2], "grid_step_nm" => 0.003,
                                        "pixel_ranges" => Dict("a" => [780,833])))
            isnothing(overrides) || (config["potassium_quick"] = overrides)
            path = joinpath(dir, name*".toml")
            open(io -> TOML.print(io,config),path,"w")
            return read_run(path)
        end
        @test_throws "must be a boolean" job("bad.nc",1,"netcdf")
        enabled = job("screen.nc",true,"netcdf")
        @test enabled.emission_screen === PotassiumResidualScreen()
        @test job("control-type.nc",false,"netcdf").emission_screen === NoEmissionScreen()
        # A rebuilt run keeps its screen and every other field, and checks and
        # normalizes like the keyword constructor: a relative output becomes absolute.
        rebuilt = I.with_fields(enabled;output="rebuild.nc")
        @test rebuilt.emission_screen === enabled.emission_screen && rebuilt.output == abspath("rebuild.nc")
        @test isabspath(rebuilt.output)
        @test all(k -> k === :output || getfield(rebuilt,k) === getfield(enabled,k),fieldnames(typeof(enabled)))
        @test_throws ArgumentError I.with_fields(enabled;colour="red")
        @test_throws ArgumentError I.with_fields(enabled;sounding_batch_size=0)
        @test_throws "precision must be" I.with_fields(enabled;precision=Float16)
        @test_throws "fire.sounding_ids" I.with_fields(enabled;fire_sounding_ids=[0])
        @test I.with_fields(enabled;fire_sounding_ids=[7,3]).fire_sounding_ids == Set{Int64}([3,7])
        # Any collection of integers is converted; a single value, a duplicate or a Bool is not accepted.
        for ids in (Set{Int32}([7,3]),(7,3))
            @test I.with_fields(enabled;fire_sounding_ids=ids).fire_sounding_ids == Set{Int64}([3,7])
        end
        for bad in (7,[3,3],[true])
            @test_throws "fire.sounding_ids" I.with_fields(enabled;fire_sounding_ids=bad)
        end
        # The input's pixel_ranges name window "a"; a recipe without it is rejected.
        renamed = I.with_fields(enabled.recipe;windows=map(w -> I.with_fields(w;id="renamed"),enabled.recipe.windows))
        @test_throws "names a window outside this model" I.with_fields(enabled;recipe=renamed)
        # Run parameters override single defaults, and are validated when the run is read.
        tuned = job("tuned.nc",true,"netcdf";overrides=Dict("min_snr"=>6.5,"weak_min_snr"=>3.0))
        @test tuned.emission_screen.parameters.min_snr == 6.5 && tuned.emission_screen.parameters.weak_min_snr == 3.0
        @test tuned.emission_screen.parameters.half_window_nm == I.DEFAULT_POTASSIUM_SCREEN_PARAMETERS.half_window_nm
        @test_throws "run.potassium_quick" job("bad-key.nc",true,"netcdf";overrides=Dict("snr"=>6.5))
        @test_throws "run.potassium_quick.min_snr" job("bad-value.nc",true,"netcdf";overrides=Dict("min_snr"=>-1))
        @test_throws "requires detect_potassium_emission" job("orphan.nc",false,"netcdf";overrides=Dict("min_snr"=>6.5))

        off = run_retrieval(job("control.nc",false,"netcdf"))
        on = run_retrieval(enabled)
        screens = [products.potassium for (_, _, products) in delivered_soundings(enabled)]
        read_col(path,name) = RetrievalIO.read_variable(RetrievalIO.CDF5(),path,name)
        header = RetrievalIO.read_classic_header(on)
        @test header.attributes["schema_violation_count"] == 0
        @test header.attributes["potassium_quick_center_nm"] == 770.108
        @test header.attributes["potassium_quick_min_snr"] == 5.0
        @test header.attributes["potassium_quick_core_sensitivity_fraction"] == 0.25
        @test !haskey(RetrievalIO.read_classic_header(off).attributes,"potassium_quick_min_snr")
        @test read_col(on,"row_written") == ones(UInt8,4)
        @test read_col(on,"sounding_id") == vec(ids[[1,8],:])
        @test I.quick_potassium_flag(I.quick_potassium_insufficient()) === nothing
        for key in ("sounding_id","status","is_fire","a__state","a__covariance","a__sif_amplitude")
            @test isequal(read_col(on,key),read_col(off,key))
        end
        outcomes = read_col(on,"potassium_quick_status")
        flags = read_col(on,"detect_potassium_emission")
        @test outcomes[end] == 0 && flags[end] == typemax(UInt8)
        @test all(i -> outcomes[i] == 0 ? flags[i] == typemax(UInt8) : flags[i] == UInt8(outcomes[i]>=2), eachindex(flags))
        # The selected template width is in pm, a value of the bank in the run attribute.
        width_name = "potassium_quick_lorentz_hwhm_pm"
        widths = read_col(on,width_name)
        @test RetrievalIO.classic_variable(header,width_name).attributes["units"] == "pm"
        @test all(i -> outcomes[i] == 0 ? isnan(widths[i]) : widths[i] in Float32.(header.attributes[width_name]),
                  eachindex(widths))
        # Each row holds the screen of the sounding delivered to it.
        @test length(screens) == length(outcomes)
        @test all(k -> isequal(Float32(screens[k].lorentz_hwhm_pm),widths[k]),eachindex(widths))
        @test I.status_label(screens[end].status) == "insufficient_data" && isnothing(I.quick_potassium_flag(screens[end]))
    end
end
