# OCO-3 registration sensitivity to fine-grid spacing

This Float64 CPU replay compares 1, 0.25 and 0.125 pm grids on measured
September 25, 2024 OCO-3 orbits 30537a and 30538a. The 758 nm fit uses GGG2020
H₂O and the 770 nm fit uses ABSCO O₂ with a fitted effective path pressure. Both fit
apparent SIF and independent wavelength shifts with ±15 pm bounds and a
zero-shift start. Both use the buffered tabulated solar input from the
[earlier shift sensitivity replay](README.md#Shared-OCO-3-radiance-windows).
The [B11 detector map](oco3_b11_detector.toml) and strict detector quality
selection stay fixed. Only the fine-grid sampling used for ILS integration
and rest-wavelength gas calculations changes.

Each orbit contributes all eight footprints in 12 frames, selected at the
midpoint of 12 equal subdivisions of the locally sampled granule. Frame numbers
below are one-based indices in those local subsets.

| Orbit | Sampled frames | Slots |
|---|---|---:|
| 30537a | 3, 9, 14, 19, 25, 30, 35, 41, 46, 51, 57, 62 | 96 |
| 30538a | 5, 14, 23, 32, 41, 50, 59, 68, 77, 86, 95, 104 | 96 |

The scorer checks exact agreement of sounding IDs, measurement arrays,
detector pixel numbers and wavelengths, noise, masks and channel quality flags.
Comparison of reduced χ², shift and SIF uses only fits that converged on all
three grids. SIF differences are expressed in units of each sounding's
0.125 pm posterior SIF standard deviation.

## Matched results

The 758 nm registration on 30538a stayed at a median of +5.034 to +5.035 pm
over the three grids. On each grid, 71 of 84 converged shifts were at least
+4.75 pm. At 0.125 pm the 5th–95th percentile interval was +4.614 to
+5.379 pm. The largest matched 758 nm shift change on 30538a from 1 to
0.125 pm was 0.0038 pm. On 30537a, the 758 nm median stayed near +0.69 pm.

Each grid attempted 95 soundings on 30537a and 84 on 30538a after input
screening. All 358 window-level solver statuses and SIF usability flags agreed
across grids. One 30537a fit at 758 nm reached the iteration limit at all
three spacings. The table compares 357 common converged fits. Absolute
differences use matched soundings with 0.125 pm as the reference.

| Orbit | Window (nm) | Grid (pm) | Converged | Median shift (pm) | Median reduced χ² | P95 abs Δshift (pm) | P95 abs Δχ² | P95 abs ΔSIF (σ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30537a | 758 | 1.0 | 94/95 | 0.68957 | 1.0109 | 0.00304 | 0.00435 | 0.0201 |
| 30537a | 758 | 0.25 | 94/95 | 0.68818 | 1.0114 | 0.000643 | 0.000228 | 0.00147 |
| 30537a | 758 | 0.125 | 94/95 | 0.68789 | 1.0114 | 0 | 0 | 0 |
| 30537a | 770 | 1.0 | 95/95 | 0.13872 | 1.1184 | 0.0167 | 0.453 | 0.229 |
| 30537a | 770 | 0.25 | 95/95 | 0.14815 | 1.1094 | 0.00659 | 0.0181 | 0.0155 |
| 30537a | 770 | 0.125 | 95/95 | 0.14547 | 1.1089 | 0 | 0 | 0 |
| 30538a | 758 | 1.0 | 84/84 | 5.03504 | 1.0633 | 0.00242 | 0.00288 | 0.0166 |
| 30538a | 758 | 0.25 | 84/84 | 5.03387 | 1.0637 | 0.000497 | 0.000187 | 0.00115 |
| 30538a | 758 | 0.125 | 84/84 | 5.03389 | 1.0636 | 0 | 0 | 0 |
| 30538a | 770 | 1.0 | 84/84 | 2.41265 | 1.2528 | 0.0365 | 0.136 | 0.117 |
| 30538a | 770 | 0.25 | 84/84 | 2.41338 | 1.2289 | 0.00655 | 0.0111 | 0.0135 |
| 30538a | 770 | 0.125 | 84/84 | 2.41241 | 1.2278 | 0 | 0 | 0 |

At 770 nm, the 1 pm grid gave a lower paired effective O₂ path pressure on
both orbits, with median changes of −7.79 and −6.25 hPa relative to 0.125 pm.
The 0.25 pm shifts stayed within 0.014 pm of 0.125 pm on both orbits. The
largest paired 770 nm SIF changes at 1 and 0.25 pm were 0.276σ and 0.058σ.

| Orbit | Grid (pm) | Median Δpressure (hPa) | P95 abs Δpressure (hPa) | Max abs Δpressure (hPa) |
|---|---:|---:|---:|---:|
| 30537a | 1.0 | −7.792 | 9.665 | 10.219 |
| 30537a | 0.25 | −0.314 | 0.693 | 1.153 |
| 30538a | 1.0 | −6.249 | 9.785 | 10.334 |
| 30538a | 0.25 | −0.339 | 0.822 | 1.018 |

The reduced χ² ≤ 5 gate changed for one sounding, `2024092512441508` on
30537a (local frame 14, footprint 8). At 770 nm it failed at 1 pm (5.0214) and
passed at 0.25 pm (4.8090) and 0.125 pm (4.7922). Its fitted effective O₂ path
pressure went from 647.33 to 654.89 to 654.98 hPa. The solver converged and
marked SIF usable in each fit.

## Reproduce the replay

For another OCO-3 granule, stage its measured L1B, Met, footprint detector map and wide-shift recipe as described in the [native workflow](README.md). Use the same frames and independent priors in each grid trial. The shared benchmark and scorer accept this run directly.

```sh
julia -t3 --project=examples/oco2/native examples/oco2/native/grid_benchmark.jl \
    oco3-run.toml oco3-grids 1 0.25 0.125
python examples/oco2/native/grid_convergence.py oco3-summary oco3-grids
```

The resulting `sounding_pairs.csv` includes fitted shift in pm, reduced χ², and `ancillary` (log H₂O scale at 758 nm or effective O₂ pressure in hPa at 770 nm). Match on sounding ID and window for the gate comparison.

The local working directory is `/temp1/cfranken/imapdoas/oco3-grid-convergence`.
The input run settings and wide-shift recipe come from `../oco3-modern/shift-sensitivity`.
The HDF5 retrievals record SHA-256 provenance for the measured L1B/Met subsets,
solar and spectroscopy inputs, recipe, pixel map and source trees. From this
repository root on the measurement host, copy the local replay and scoring
scripts to a fresh directory beside the original working directory.

```sh
base=/temp1/cfranken/imapdoas
work=$(mktemp -d "$base/oco3-grid-rerun.XXXXXX")
cp "$base/oco3-grid-convergence/"{run.jl,score.py} "$work/"
OPENBLAS_NUM_THREADS=1 julia --project=examples/oco2/native -t 3 "$work/run.jl"
python "$work/score.py"
```

The scorer writes `summary.csv` and the matched sounding-level `pairs.csv`.
The original replay stores 30537a HDF5 products and settings in the main
working directory and 30538a products and settings in its `parallel` subdirectory.
