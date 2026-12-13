# Fine ABSCO CO₂ and H₂O on OCO-2 orbit 58704a

This experiment uses 512 sounding slots across eight footprints at 64
evenly spaced frames. Each four-window fit uses the B11.2 detector intervals,
measured instrument line shapes, archived atmosphere and geometry, archived
CO₂ reference profile, and full-disk Toon line synthesis. The integration
spacing is 0.125 pm in all four windows, based on the [gas grid study](gas_grid.md).
The gas LUTs use `Float64` for all axes and coefficients. The solver runs in
Float64 on CPU. The O₂ window inputs are held fixed across trials. The
earlier grid study used Float32 gas LUTs with its Float64 solver. Its
full-orbit weak-band offset for 6,188 clear-land soundings applies to the
earlier 0.5 pm recipe. The fine-table effects here were measured on the
512-slot sample and the selected 64-slot subset.

The public and fine v5.2 gas tables use 0.01 and 0.002 cm⁻¹ native spacing,
respectively. The padded slices span 6221–6264 cm⁻¹ in the weak band and
4850–4889 cm⁻¹ in the strong band. The pressure, temperature and broadener
axes agree exactly and the public spectral nodes occur in both files. A
third LUT uses the fine file's coefficients at those shared nodes, keeping
the 0.01 cm⁻¹ spacing. The relative L2 differences at the shared nodes are
6.80 × 10⁻⁸ weak and 3.22 × 10⁻⁸ strong for CO₂, and 1.85 × 10⁻⁷ weak and
1.68 × 10⁻⁷ strong for H₂O across all broadeners and atmospheric nodes in the
slices. [Fine v5.2 source files](https://drive.google.com/drive/folders/1MN2CCe7FccfZFHRvqGIMdMwsZEAE4k8H)

The four primary trials use both public tables, fine CO₂ only, fine H₂O
only, and both fine tables. An eight-frame subset repeats the public and
both-fine cases, plus the fine-source LUTs sampled on the public grid. It
also halves the forward integration spacing in both gas windows for the
public and both-fine cases. The subset includes clear land, the one
clear-water slot with both bands converged in the earlier public-table
trial, and cloudy scenes. It deliberately includes two frames used in the
previous fixed-state weak-grid replay.

The score compares each native CO₂ column and B11.2.05 IDP column using
the same IDP a priori dry-air denominator and reports the difference in
ppm. RMS uses the same observed radiances, nominal IDP noise and common
detector pixels in each comparison. The primary summary fixes a per-band
cohort across all four trials, requiring a converged native gas fit, an
IDP band success flag, valid columns and common detector samples. For the
clear-land or clear-water rows, both bands must meet these conditions,
IDP must classify the scene as probably or very clear, L1B quality flags
must be clean, and the land fraction must be 100% or 0%, respectively.
The status counts cover every sounding slot and include gas ratios, cloud
categories, the two O₂-window fit statuses and SIF availability. Gas fit
eligibility is independent of native SIF availability.

## Measured results

On 61 matched clear-land soundings, fine CO₂ reduced the absolute weak-band
discrepancy from IDP and increased the strong-band discrepancy. Fine H₂O
changed the paired median CO₂ columns by about 0.001 ppm in both bands.
The table uses weak / strong order throughout.

| Gas LUTs | Median native − IDP (ppm) | Median paired change from public (ppm) | Median RMS (σ) |
| --- | ---: | ---: | ---: |
| Both public | −3.118 / +0.610 | 0 / 0 | 3.125 / 3.543 |
| Fine CO₂ | −1.019 / +2.392 | +2.078 / +1.790 | 3.150 / 3.585 |
| Fine H₂O | −3.116 / +0.612 | +0.0010 / +0.0007 | 3.125 / 3.548 |
| Both fine | −1.017 / +2.394 | +2.079 / +1.791 | 3.150 / 3.591 |
| Operational IDP | | | 3.097 / 3.660 |

The 95th percentile absolute native-minus-IDP difference went from 3.863
to 1.777 ppm weak and from 0.987 to 2.774 ppm strong. On the same detectors,
median χ² per channel increased from 9.767 to 9.925 weak and from 12.550
to 12.893 strong. The corresponding IDP values were 9.592 and 13.394.
The saved reduced χ² for public, both fine, and IDP was 10.076, 10.244 and
9.172 weak, and 12.956, 13.310 and 13.394 strong. The median channel counts
were 240 weak and 283 strong.

Across 451 weak and 460 strong jointly successful band matches, both fine
tables changed the median paired columns by +1.972 and +0.873 ppm. Among
IDP cloud categories 0 and 1, the paired medians were +1.758 and +2.022 ppm
weak, and +0.676 and +1.178 ppm strong. The one matched clear-water slot
changed by +2.021 and +0.856 ppm.

| Gas LUTs | Weak / strong converged | Weak / strong status changes | Cloud category changes | Newly classified / lost classification | Clear-to-cloudy crossings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both public | 456 / 487 | 0 / 0 | 0 | 0 / 0 | 0 |
| Fine CO₂ | 457 / 487 | 11 / 0 | 16 | 6 / 5 | 4 |
| Fine H₂O | 457 / 487 | 1 / 0 | 1 | 1 / 0 | 0 |
| Both fine | 458 / 487 | 12 / 0 | 17 | 7 / 5 | 4 |

Status counts use all 512 slots. For the 487 usable SIF soundings in each
O₂ window, the fits, states and SIF estimates agree exactly across trials.
The fresh public Float32-LUT run exactly reproduced the
earlier gas-grid fit datasets at 0.125 pm. On the same clear-land cohort,
the Float32-LUT offsets were −3.179 / +0.569 ppm compared with
−3.118 / +0.610 ppm from the public Float64 LUTs.

For clear-land sounding `2025071511205408` (frame 4149, footprint 8),
substituting the fine tables at the saved public fit states changed the
modeled spectrum by 0.718σ weak and 0.701σ strong on 240 and 281 shared
detectors, respectively. The spectral changes after refitting were
0.165σ and 0.281σ RMS. The additional changes due to refitting correlated
with the fixed-state table changes at −0.964 and −0.836. The reoptimized
columns moved by +2.086 and +1.854 ppm. The fixed-state replay
reproduced the saved spectra within 2.0 × 10⁻¹³σ.

## Sampling and integration controls

The 64-slot public and both-fine reruns at 0.125 pm reproduced the full
run's gas states, covariance, detector masks and fitted spectra exactly.
Replacing both public LUTs with fine-source
coefficients at the identical public nodes changed CO₂ by at most
1.22 × 10⁻⁶ ppm weak and 8.24 × 10⁻⁷ ppm strong at the 95th percentile.
Using the native fine nodes added a median +2.023 ppm weak and +1.349 ppm
strong relative to the public tables. The estimated effect is nearly all
due to the 0.002 cm⁻¹ source sampling on this subset.

| Gas integration halved from 0.125 to 0.0625 pm | Weak p95 absolute change (ppm) | Strong p95 absolute change (ppm) |
| --- | ---: | ---: |
| Public tables | 0.00636 | 0.00157 |
| Fine tables | 0.00717 | 0.00198 |
| Paired fine minus public response | 0.00110 | 0.00046 |

The last row uses the same 64 soundings in all four table and quadrature
combinations. The difference between the fine and public grid responses
is small compared with the approximately +2.0 / +1.35 ppm table effect.
The subset's fine tables changed two cloud categories, including one
clear-to-cloudy crossing. All 64 weak and strong fits converged in each
control.

The two staged Float64 gas slices occupy 0.43 GB for public tables and
2.14 GB for native fine tables. Three interleaved, warmed four-window runs
on 16 soundings took a median 15.26 seconds public and 17.62 seconds fine
on 16 Julia workers with one BLAS thread. Source loading rose from 0.80 to
2.15 seconds and provenance through input hashing from 2.54 to 3.64
seconds. Cumulative worker time for layer spectroscopy rose from 15.43 to
16.42 seconds. Cumulative fit time was 14.25 seconds public and 13.71
seconds fine. The worker times sum concurrent calls.

One warmed pair on 128 slots spread across the primary sample took 52.65
seconds public and 54.65 seconds fine. Provenance took 2.62 and 3.58
seconds, and source loading took 0.80 and 2.11 seconds. The two timings
use the same 16 CPU workers and one BLAS thread.

The 512-slot public and both-fine runs took 397 and 381 seconds inside the
cold retrieval entry point, including compilation, input preparation and
product writing. These jobs overlapped on a shared host, so the elapsed times
reflect the execution schedule as well as retrieval cost.

## Clear-water holdout

This nadir orbit has 337 clean, clear, fully water slots with successful IDP
weak and strong fits, spanning 124 eligible frames. A separate holdout
takes 16 evenly spaced ranks in that ordered frame list, with both end
frames included. The 16 selected frames are disjoint from the primary
64 and contain 37 IDP-eligible clear-water slots. Eleven selected frames
fall between frames 4478 and 4579, where eligible scenes concentrate.
Both table variants
process all eight footprints in each frame with the same Float64 settings
and 0.125 pm spacing. The selection uses only IDP and L1B fields. This
oversampled water cohort is scored separately from the primary sample.

All 37 eligible clear-water slots matched in both bands. The fine tables
increased the weak and strong median native-minus-IDP offsets. Both gas
fits converged in both runs for all 128 slots. Of the 37 IDP clear-water
slots, seven native classifications moved from probably clear to probably
cloudy and three moved from very clear to probably clear.

| Band | Public median native − IDP (ppm) | Fine median native − IDP (ppm) | Median paired fine − public (ppm) | Public / fine / IDP median RMS (σ) | Median paired RMS change (σ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weak | +0.539 | +2.564 | +2.019 | 1.364 / 1.365 / 1.390 | +0.0065 |
| Strong | +0.377 | +1.353 | +0.958 | 1.403 / 1.421 / 1.417 | +0.0182 |

The 95th percentile absolute paired column shifts were 2.029 ppm weak
and 1.008 ppm strong. The median common detector counts were 240 and
282, respectively.

## Reproduce

Use the B11.2 staging commands in [the four-window guide](four_window.md)
and configure the 0.125 pm `RUN.toml` as in [the gas grid study](gas_grid.md).
Use one BLAS thread and 16 Julia CPU workers. Set `PUBLIC_RAW_DIR` to the
public table directory, `FINE_RAW_DIR` to the downloaded fine v5.2 files,
and `TABLES` and `OUT` to local output directories. The scorer uses netCDF4,
NumPy and tomli on Python versions before 3.11. Point `L1B` and `IDP` to
the full orbit inputs for 58704a.

```sh
julia --project=examples/oco2/native examples/oco2/legacy/fine_absco_stage.jl \
    "$PUBLIC_RAW_DIR" "$FINE_RAW_DIR" "$TABLES" CO2 H2O
public="$TABLES/four-window-public-f64-luts"
fine="$TABLES/four-window-luts"
coarse="$TABLES/four-window-fine-on-public-grid-luts"
run() {
    OPENBLAS_NUM_THREADS=1 julia -t16 --project=examples/oco2/native \
        examples/oco2/legacy/fine_absco_replay.jl RUN.toml "$@"
}
run "$OUT" standard "$public/CO2.jls" "$public/H2O.jls"
run "$OUT" fine_co2 "$fine/CO2.jls" "$public/H2O.jls"
run "$OUT" fine_h2o "$public/CO2.jls" "$fine/H2O.jls"
run "$OUT" fine_both "$fine/CO2.jls" "$fine/H2O.jls"

frames=107,2235,3937,4043,4256,4575,5319,6064
run "$OUT/subset" standard "$public/CO2.jls" "$public/H2O.jls" --frames="$frames"
run "$OUT/subset" fine_both "$fine/CO2.jls" "$fine/H2O.jls" --frames="$frames"
run "$OUT/subset" fine_on_public "$coarse/CO2.jls" "$coarse/H2O.jls" --frames="$frames"
run "$OUT/subset" standard_half "$public/CO2.jls" "$public/H2O.jls" --frames="$frames" --gas-step-pm=0.0625
run "$OUT/subset" fine_half "$fine/CO2.jls" "$fine/H2O.jls" --frames="$frames" --gas-step-pm=0.0625

score() {
    python examples/oco2/legacy/fine_absco_replay.py "$L1B" "$IDP" "$@"
}
score "$OUT/full" "$OUT/standard.nc" "$OUT/fine_co2.nc" "$OUT/fine_h2o.nc" "$OUT/fine_both.nc"
score "$OUT/controls" "$OUT/subset/standard.nc" "$OUT/subset/fine_on_public.nc" \
    "$OUT/subset/fine_both.nc" "$OUT/subset/standard_half.nc" "$OUT/subset/fine_half.nc" \
    --frames="$frames" --grid-variant=standard_half=standard --grid-variant=fine_half=fine_both
score "$OUT/source_sampling" "$OUT/subset/fine_on_public.nc" "$OUT/subset/fine_both.nc" --frames="$frames"

water_frames=156,4478,4486,4495,4503,4511,4519,4527,4536,4545,4558,4579,4709,4872,5750,6100
run "$OUT/water" standard "$public/CO2.jls" "$public/H2O.jls" --frames="$water_frames"
run "$OUT/water" fine_both "$fine/CO2.jls" "$fine/H2O.jls" --frames="$water_frames"
score "$OUT/water/score" "$OUT/water/standard.nc" "$OUT/water/fine_both.nc" --frames="$water_frames"
```

The scores include per-sounding and cohort CSVs, a full status transition
CSV and the fingerprints of both archived inputs and the tables. The
reported reduced χ² values use their respective product weights and
normalization. The matched χ² per channel is RMS squared. The quadrature
CSV reports the fine-minus-public difference in paired effects
of reducing the integration spacing from 0.125 to 0.0625 pm, on the same
soundings with successful band fits in all four grid/table combinations.

## Relaxing the upper CO₂ subcolumn prior

The first CO₂ multiplier scales layers from the atmosphere top to 35% of the
bottom full-level pressure. Its archived Gaussian standard deviation is 0.001%
in the weak band and 1% in the strong band. To test more freedom in that
interval, set its mean to 1 and its variance to 0.0004 (2%) or 0.0009 (3%) in
both bands. The middle and lower CO₂ priors and both H₂O subcolumns retain
their archived settings. The trial uses the same reference VMR profile in all
cases, including 375 ppm at 103.5 hPa and 380 ppm at 227 hPa.

Repeat a staged run with the [prior replay](replay_upper_co2_prior.jl). Pass
the prior standard deviation as a fraction. Each run produces a standalone
science TOML that includes the new covariance and records the reason.

```sh
OPENBLAS_NUM_THREADS=1 julia -t16 --project=examples/oco2/native \
    examples/oco2/legacy/replay_upper_co2_prior.jl 0.02 "$BASE_RUN" "$OUT/fine_2pct.nc"
```

The fine-ABSCO results below use the same 61 clean, clear-land soundings and
37 targeted clear-water soundings across all configurations. ΔRMS is the
median **paired** change from the archived prior in nominal IDP detector-noise
units. The column entries are median native minus IDP, in ppm.

| Sample and band | ΔRMS at 2% | ΔRMS at 3% | Column offset, archived / 2% / 3% (ppm) |
|---|---:|---:|---:|
| Land, weak | −0.217 | −0.223 | −1.02 / +5.04 / +5.84 |
| Land, strong | −0.0018 | −0.0007 | +2.39 / +4.24 / +4.73 |
| Water, weak | −0.0254 | −0.0386 | +2.56 / +4.75 / +6.13 |
| Water, strong | −0.0363 | −0.0489 | +1.35 / +5.65 / +8.18 |

The weak-band residual decreased on every clear-land and clear-water sounding.
With a 2% prior, the median clear-land upper multiplier increased by 0.145
and the lower decreased by 0.114. Their median posterior correlation was
−0.96. On the full primary sample, 27 previously unsuccessful fine-table
weak fits converged at 2%, while one previously converged fit failed. The
corresponding counts at 3% were 28 and three. This study measures sensitivity
to a prior choice on a single nadir orbit. The independent
[paired scorer](score_upper_co2_prior.py) also reports the public-table
results, posterior uncertainties, averaging kernels and cloud flags.
