# Size and write-time benchmark of the declared columnar product.
#
#   julia -t 8 --project=test benchmarks/writer/replay.jl CAPTURE_RUN.toml FULL_RUN.toml OUTDIR [ROWS]
#
# CAPTURE_RUN.toml is a native OCO run over a few hundred soundings; its
# soundings (scene and fitted results) are kept in memory. FULL_RUN.toml is
# the same run without `oco.frames`, so that its product has one row per slot
# of the whole orbit. The captured soundings are cycled to ROWS rows (default:
# every slot), each fit jittered by a relative 1e-4 normal perturbation of
# every floating-point value (all mantissa bits differ between repeats, as
# between real soundings), and written by each product variant through the
# writer's own interface. The capture is cached as CAPTURE_RUN.jls. One CSV line per variant: bytes on disk, bytes per
# sounding, seconds spent inside the writer, and the projections per orbit and
# per 10 years. Afterwards the CDF-5 product is converted with
# `nccopy -d1 -s` (netCDF-4, deflate 1 + shuffle) and measured the same way.
#
# Spectra in the scenes are not jittered: the spectra tables compress better
# than real ones would, so their sizes are lower bounds.

import InstrumentOperator          # native OCO L1B and Met (package extension)
include(joinpath(@__DIR__, "capture.jl"))
import IMAPDOAS.RetrievalIO as RIO

"""OCO-2 orbits per day (98.8 min period) for the 10-year projection."""
const ORBITS_PER_DAY = 14.57
const DAYS_PER_10_YEARS = 3652.5

#### Replay

function replay(run, product, captured::Capture, rows, rng)
    writing = 0.0
    output = run.output
    IM.with_product(product, run) do sink
        writing += @elapsed IM.record_product_metadata!(sink, run)
        n = length(captured.soundings)
        for i in 1:rows
            scene, fitted = jittered(rng, captured.soundings[mod1(i, n)])
            writing += @elapsed IM.write_sounding!(sink, i, scene, fitted; prior_sources=captured.prior_sources, recipe=run.recipe)
        end
        writing += @elapsed IM.finish_product!(sink, run.recipe, Int64[], captured.prior_sources, nothing)
    end
    return output, writing
end

disk_bytes(path) = isdir(path) ? sum(filesize(joinpath(r, f)) for (r, _, fs) in walkdir(path) for f in fs) : filesize(path)
spectra_path(path) = (p = splitext(path); string(p[1], ".", IM.SPECTRA_FILE_TAG, p[2]))

function report(label, path, rows, seconds, orbit_rows)
    main = disk_bytes(path)
    spectra = ispath(spectra_path(path)) ? disk_bytes(spectra_path(path)) : 0
    per_row = (main + spectra) / rows
    orbit = per_row * orbit_rows
    decade = orbit * ORBITS_PER_DAY * DAYS_PER_10_YEARS
    @printf("%s,%d,%d,%d,%.1f,%.1f,%.3f,%.2f\n", label, rows, main, spectra, per_row, orbit / 1e6, decade / 1e12, seconds)
    flush(stdout)
end

function main(capture_toml, full_toml, outdir, rows=nothing)
    mkpath(outdir)
    captured = load_capture(capture_toml)
    full = read_run(full_toml)
    orbit_rows = IM.expected_soundings(full, full.scene)
    rows = something(rows, orbit_rows)
    println("label,rows,main_bytes,spectra_bytes,bytes_per_sounding,MB_per_orbit,TB_per_10_years,writer_seconds")
    zstd = RIO.ZarrStore(RIO.Zstd(1, RIO.ByteShuffle()))
    variants = [
        ("cdf5_nospectra", RIO.CDF5(), NoSpectra(), (), ".nc"),
        ("cdf5_sampled", RIO.CDF5(), SampledSpectra(IM.SPECTRA_DEFAULT_EVERY_NTH_FRAME, IM.SPECTRA_DEFAULT_CHI2_THRESHOLD,
                                                   IM.SPECTRA_DEFAULT_TRIGGERED_CAP), (), ".nc"),
        ("cdf5_nospectra_no_ak", RIO.CDF5(), NoSpectra(), (IM.AveragingKernelContent(), IM.ColumnAveragingKernelContent()), ".nc"),
        ("zarr_zstd1_nospectra", zstd, NoSpectra(), (), ".zarr"),
        ("zarr_zstd1_sampled", zstd, SampledSpectra(IM.SPECTRA_DEFAULT_EVERY_NTH_FRAME, IM.SPECTRA_DEFAULT_CHI2_THRESHOLD,
                                                    IM.SPECTRA_DEFAULT_TRIGGERED_CAP), (), ".zarr")]
    for (label, format, spectra, omit, ext) in variants
        product = ColumnarOutput(format, spectra; omit)
        path = joinpath(outdir, label * ext)
        for p in (path, spectra_path(path))
            ispath(p) && rm(p; recursive=true)
        end
        variant = with_product_output(full, product, path)
        _, seconds = replay(variant, product, captured, rows, Xoshiro(REPLAY_SEED))
        report(label, path, rows, seconds, orbit_rows)
        if format isa RIO.CDF5
            nc4 = joinpath(outdir, label * ".deflate1.nc")
            ispath(nc4) && rm(nc4)
            seconds = @elapsed run(`nccopy -k nc4 -d1 -s $path $nc4`)
            ispath(spectra_path(path)) && run(`nccopy -k nc4 -d1 -s $(spectra_path(path)) $(spectra_path(nc4))`)
            report(label * "_nccopy_deflate1_shuffle", nc4, rows, seconds, orbit_rows)
        end
    end
end

main(ARGS[1], ARGS[2], ARGS[3], length(ARGS) > 3 ? parse(Int, ARGS[4]) : nothing)
