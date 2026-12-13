# CO₂ window wavelength grids on OCO-2 orbit 58704a

The fine grid samples the solar spectrum and atmospheric transmission before
integration against each measured instrument line shape. A finer grid gives
more points across sharp lines and across each detector's response. It leaves
the measured channels and their quality masks fixed. The ABSCO 5.2 CO₂
table has 0.01 cm⁻¹ wavenumber spacing in both bands, equivalent to about
2.57 pm weak and 4.22 pm strong at band center. Finer integration samples
the interpolated absorption and the solar lines more densely. The underlying
absorption table still has the same spectral resolution.

The fixed windows contain 245 weak detectors (210–454) and 283 strong
detectors (100–382). Across all eight footprints, the padded integration
grids contain roughly 20,200 weak-band and 29,900 strong-band points at
0.5 pm, and 80,700 and 119,500 at 0.125 pm.

The experiment uses all eight footprints at 64 frames evenly spaced from
frame 1 through 6702, rounded to the nearest frame. The Float64 CPU run holds
both O₂ grids at 0.125 pm and varies both CO₂ grids together. It uses the fixed
B11.2 detector intervals, measured instrument line shapes, archived atmosphere,
geometry and reference CO₂ profile, ABSCO 5.2 and direct synthesis from the
full-disk Toon 20240731 line list. The B11.2.05 L2IDP product supplies the
comparison columns, dry-air denominator, radiance and nominal channel noise.

## Results

On 61 matched clear-land soundings, the median weak-band CO₂ difference
from IDP moved from −4.046 ppm at 2 pm to −3.309 ppm at 0.5 pm and
−3.179 ppm at 0.125 pm. Refining beyond 0.5 pm changed this median by
0.130 ppm. The [full-orbit comparison](ratio_validation.md) gave −3.152 ppm
on 6,188 clear-land soundings at 0.5 pm. Fine-grid integration accounts
for part of the coarse-grid offset. The roughly −3 ppm difference persists
at the finest spacing tested jointly in both gas bands.

The table gives weak / strong results for the same 61 soundings at all six
spacings. Each residual RMS uses nominal IDP channel noise. The median
shared channel counts are 240 weak and 283 strong. The corresponding IDP
RMS medians are 3.097σ and 3.660σ.

| Gas spacing (pm) | Wall time for 512 soundings (s) | Median native − IDP CO₂ (ppm) | p95 absolute CO₂ change from 0.125 pm (ppm) | Median residual RMS (σ) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 19.1 | −7.365 / −0.980 | 6.407 / 1.930 | 3.189 / 3.541 |
| 2 | 22.8 | −4.046 / +0.201 | 1.717 / 0.513 | 3.110 / 3.536 |
| 1 | 29.5 | −3.429 / +0.479 | 0.579 / 0.160 | 3.121 / 3.536 |
| 0.5 | 47.0 | −3.309 / +0.546 | 0.197 / 0.049 | 3.125 / 3.536 |
| 0.25 | 91.0 | −3.208 / +0.566 | 0.328 / 0.014 | 3.145 / 3.536 |
| 0.125 | 191.2 | −3.179 / +0.569 | reference | 3.137 / 3.537 |

The strong-band column is progressively more stable on finer grids. In the
weak band the median approaches the reference, while individual fits move
nonmonotonically. The p95 per-sounding weak column change from 0.125 pm
is 0.88 reference posterior standard deviations at 0.5 pm and 1.50 at
0.25 pm. The comparable modeled-spectrum changes reach 0.248σ and 0.292σ
RMS in nominal channel noise at p95. Similar median residual RMS can
therefore accompany materially different columns on individual soundings.

| Gas spacing (pm) | Converged weak / strong fits | Weak / strong status changes | Cloud category changes | Classification gained or lost | Clear/cloudy crossings among classified pairs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 435 / 475 | 28 / 10 | 88 | 32 | 23 |
| 2 | 438 / 478 | 25 / 7 | 42 | 26 | 6 |
| 1 | 434 / 482 | 24 / 5 | 28 | 24 | 1 |
| 0.5 | 445 / 482 | 20 / 5 | 26 | 24 | 0 |
| 0.25 | 447 / 483 | 18 / 6 | 26 | 23 | 2 |
| 0.125 | 455 / 485 | reference | reference | reference | reference |

Status and category changes compare all 512 sounding IDs with the 0.125 pm
run. The clear/cloudy boundary lies between categories 1 and 2. At 0.5 pm,
24 of the 26 category changes are gains or losses of a classification.
The other two retain the same side of the clear/cloudy boundary.

Timing used 16 CPU workers and one BLAS thread on a shared Intel Xeon
Platinum 8462Y+ host. The 0.5, 2, 1 and 0.25 pm runs completed in one
warmed Julia process. A second process completed 0.125 and 4 pm after
its own four-frame warm-up. Each time is one end-to-end observation for
512 soundings. Timing differences include host load and fixed overhead.

### Halving the weak grid again

All 61 clear-land soundings from the main comparison converged at 0.0625 pm
with the strong and both O₂ grids held at 0.125 pm. The median weak-band
offset changed by only 0.00009 ppm from −3.17880 to −3.17889 ppm.
Individual columns still moved. Comparing 0.125 minus 0.0625 pm gives a
median paired change of −0.0176 ppm, p95 absolute change of 0.202 ppm and
maximum absolute change of 0.205 ppm. A difference of population medians
and a median of individual differences measure different quantities.

| Weak spacing (pm) | Median native − IDP (ppm) | p95 absolute change from 0.0625 pm (ppm) | p95 absolute change in 0.0625 pm posterior σ |
| ---: | ---: | ---: | ---: |
| 0.5 | −3.309 | 0.300 | 1.167 |
| 0.25 | −3.208 | 0.186 | 0.894 |
| 0.125 | −3.179 | 0.202 | 0.750 |
| 0.0625 | −3.179 | reference | reference |

This follow-up selected the 13 frames containing those 61 soundings. It
processed all 104 footprint records in those frames. The 0.125 pm subset
control exactly reproduced the weak status, detector coordinates and masks,
state, covariance, spectra and columns from the 512-sounding run. Halving
only the weak grid changed zero weak-fit statuses across the 104 records.
Two cloud categories changed among the 43 neighboring records, one from
probably clear to probably cloudy and one from probably clear to very clear.
The 61 selected clear-land soundings kept their cloud categories. Warm wall
times for the 104 records were 46.23 s at 0.125 pm and 61.76 s at 0.0625 pm.
The 0.5 and 0.25 pm rows use the independently fitted weak window of the
original six-grid sweep. These results describe the selected clear-land
cohort and its neighboring footprints.

### Forward-model replay at fixed fit states

Frames 4043 and 4256, footprints 2 and 3, supply four clear-land cases
spanning positive and negative paired CO₂ changes. Each grid was evaluated
at both saved fit states, including the four post-ILS continuum coefficients,
detector shift, two water subcolumns and three CO₂ subcolumns. The gas
reference and dry-air columns agreed exactly across the two products.
Each same-grid evaluation reproduced its saved modeled spectrum to within
2.27 × 10⁻¹³ detector-noise standard deviations on the common mask.

| Frame / footprint | Used channels | Grid change at fixed 0.125 pm state (σ RMS) | State change on 0.0625 pm grid (σ RMS) | Correlation between changes | Total fitted-spectrum change (σ RMS) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4043 / 2 | 235 | 0.134 | 0.032 | −0.245 | 0.129 |
| 4043 / 3 | 240 | 0.191 | 0.067 | −0.311 | 0.179 |
| 4256 / 2 | 235 | 0.200 | 0.078 | −0.345 | 0.184 |
| 4256 / 3 | 240 | 0.187 | 0.039 | −0.221 | 0.182 |

The two changes add channel by channel. At either fixed state, grid
refinement alone changed the modeled spectra by 0.133–0.200σ RMS. Moving
to the reoptimized state partially canceled that change, with opposite
signs at 52–69% of the detectors. Both orders of evaluation gave the same
total spectral change. This experiment measures the combined effect of the
forward grid and cannot assign it to an individual spectroscopy, solar or
instrument calculation.

## Reproduce

Follow the [four-window staging instructions](four_window.md) with
`--archive-root` and the default B11.2 pixel map. In a copy of the staged run
in the same directory, set CPU and Float64, set `workers = 16` under `[oco]`,
and select footprints 1–8 and the following frames.

```toml
frames = [1, 107, 214, 320, 426, 533, 639, 746, 852, 958, 1065, 1171,
          1277, 1384, 1490, 1596, 1703, 1809, 1916, 2022, 2128, 2235, 2341,
          2447, 2554, 2660, 2766, 2873, 2979, 3086, 3192, 3298, 3405,
          3511, 3617, 3724, 3830, 3937, 4043, 4149, 4256, 4362, 4468, 4575,
          4681, 4787, 4894, 5000, 5107, 5213, 5319, 5426, 5532, 5638, 5745,
          5851, 5957, 6064, 6170, 6277, 6383, 6489, 6596, 6702]
footprints = [1, 2, 3, 4, 5, 6, 7, 8]

[oco.window_grid_step_nm]
fluorescence_757nm = 0.000125
fluorescence_771nm = 0.000125
```

The sweep takes gas spacings in pm. It warms the retrieval in the same process
and records one elapsed wall time for each trial, including input loading,
preparation, retrieval and product writing. The comparison uses h5py (archive inputs), netCDF4 and NumPy.
For Python versions earlier than 3.11, it also uses tomli.

```sh
OPENBLAS_NUM_THREADS=1 julia -t 16 --project=examples/oco2/native \
    examples/oco2/legacy/gas_grid_sensitivity.jl RUN.toml gas-grid \
    0.5 2 1 0.25 0.125 4
python examples/oco2/legacy/gas_grid_sensitivity.py "$L1B" "$IDP" gas-grid \
    gas-grid/grid_0.125pm.nc gas-grid/grid_0.25pm.nc gas-grid/grid_0.5pm.nc \
    gas-grid/grid_1.0pm.nc gas-grid/grid_2.0pm.nc gas-grid/grid_4.0pm.nc
```

The comparison checks input fingerprints, sounding order, detector intervals
and detector masks. Residuals use the same measurements and nominal IDP noise
on the shared channels. The clear-land subset has IDP cloud categories 2 or
3, clean L1B flags, 100% land fraction and both bands converged at every
tested spacing and in IDP. Each CO₂ difference uses the same IDP dry-air
column in the denominator. The convergence CSV also reports per-band
comparisons across all successfully paired scenes. The transitions CSV
counts changes in fit status, ratio availability and cloud category for
all 512 soundings.

### Weak-only halving check

The main comparison writes `gas_grid_clear_land.csv` with the 61 common
clear-land sounding IDs. Copy the staged run to `SUBSET.toml` beside the
original. Use all eight footprints in frames 2235, 2341, 2766, 2873, 3937,
4043, 4149, 4256, 4362, 4468, 5000, 5319 and 6170. Set both gas and
both O₂ window overrides to 0.000125 nm. Run the subset control first and
then halve the weak spacing only.

```sh
OPENBLAS_NUM_THREADS=1 julia -t16 --project=examples/oco2/native -e '
    include("examples/oco2/native/grid_benchmark.jl")
    benchmark_grids(ARGS[1], ARGS[2], [0.125, 0.0625];
        windows=("weak_co2_band",), repeats=1, warm_frames=1)
    ' SUBSET.toml weak-refinement
python examples/oco2/legacy/gas_grid_weak_refinement.py \
    gas-grid/gas_grid_clear_land.csv "$IDP" weak-refinement \
    gas-grid/grid_0.125pm.nc weak-refinement/grid_0.125pm.nc \
    weak-refinement/grid_0.0625pm.nc gas-grid/grid_0.25pm.nc gas-grid/grid_0.5pm.nc
```

Replay both fitted states on both grids using the two subset products.
The checker writes `weak_grid_forward.csv` and `weak_grid_forward_channels.csv`
beside the products. The channel file retains all four modeled spectra and
the noise used for the comparison.

```sh
OPENBLAS_NUM_THREADS=1 julia -t4 --project=examples/oco2/native \
    examples/oco2/legacy/gas_grid_weak_forward.jl SUBSET.toml weak-refinement
```
