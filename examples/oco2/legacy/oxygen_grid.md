# Oxygen-window wavelength grid on orbit 58704a

The convergence sample contains all eight footprints at 64 frames evenly
spaced from frame 1 through 6702, rounded to the nearest frame. Each run uses
Float64, the same B11.2 comparison detector intervals and masks, the
archived atmosphere, geometry and CO₂ pressure profile, ABSCO 5.2 and
the full-disk Toon 20240731 line list. For this controlled experiment, set the common spacing under
`[oco]` to 0.002 nm for both CO₂ windows. Only the spacings of the 757 and 771 nm
fluorescence windows vary.

For each trial, copy the same staged run, choose a distinct netCDF output
filename and set the per-window grid spacing. For example, the finest
wavelength grid tested uses the following settings.

```toml
[oco.window_grid_step_nm]
fluorescence_757nm = 0.0000625
fluorescence_771nm = 0.0000625
```

Use the [native four-window instructions](four_window.md) to stage and run
these trials. The [comparison script](oxygen_grid_sensitivity.py) verifies
sounding IDs, footprints and oxygen-window detector masks before comparing
sounding pairs. The comparison includes both apparent SIF amplitudes as
percentage points of the local continuum, both oxygen columns relative to
their respective reference columns, CO₂ and H₂O column ratios, and cloud
category changes. Numerical differences use the finest run as reference and
pair only converged, usable values for each metric.

```sh
python examples/oco2/legacy/oxygen_grid_sensitivity.py \
    OUTPUT_DIR oxygen_0.0000625.nc oxygen_0.000125.nc oxygen_0.00025.nc \
    --idp-csv soundings.csv
```

The optional `soundings.csv` comes from [the ratio
comparison](compare_ratios.py). The footprint summary reports the
median native-minus-IDP 771 nm oxygen ratio on a common subset with
`idp_cloud_flag >= 2`, `idp_771_flag == 0` and finite ratios in all variants.
IDP offsets compare separate retrieval systems. The paired native differences
measure numerical grid sensitivity with the physical inputs held fixed.

## Results

The 0.000125 nm spacing for both fluorescence windows gives a 95th
percentile absolute change of 0.00039 in the 771 nm oxygen ratio relative to
0.0000625 nm. This is 0.040 of the finer-grid posterior standard deviation
at the 95th percentile. The largest absolute change is 0.00087.

| Spacing (nm) | Paired oxygen fits | 771 nm O₂ ratio p95 absolute change | 757 nm SIF p95 absolute change (percentage points) | 771 nm SIF p95 absolute change (percentage points) | Crossings of the 0.9 O₂ threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.002 | 486 | 0.07666 | 0.08800 | 0.12401 | 14 |
| 0.00025 | 487 | 0.00177 | 0.00138 | 0.00550 | 0 |
| 0.000125 | 487 | 0.00039 | 0.00029 | 0.00145 | 0 |

On 62 common clear IDP soundings, the median 771 nm oxygen ratio difference
by footprint spans −0.072 to −0.0049 at 0.002 nm. The largest negative
offsets occur in footprints 6 through 8. The footprint medians span
+0.00977 to +0.01014 at 0.000125 nm and +0.01005 to +0.01041 at 0.0000625 nm.
The 0.002 nm run changes 15 cloud categories. Both finer trial grids
preserve the reference cloud categories and oxygen fit statuses on all
512 soundings. CO₂ and H₂O ratios agree exactly on all 433 soundings with
successful gas ratios.

## Solar reference at fixed grid spacing

At 0.000125 nm, switching to the archived v42_4 solar tables brings the
eight median native-minus-IDP oxygen ratio offsets to +0.00018 through
+0.00050 on the same 62 clear IDP soundings. Across the 487 successful
native oxygen fits, the median 771 nm ratio change is −0.00576 and the
95th percentile absolute change is 0.01010. The median signed relative
SIF changes are −1.022 percentage points at 757 nm and −0.843 percentage
points at 771 nm. The 95th percentile absolute CO₂ and H₂O column-ratio
changes are 0.00084 and 0.05442 on 429 successful pairs. Sixteen native
cloud categories change.

To reproduce this pair, stage the same recipe with and without
`--archive-solar` and keep the two oxygen grids at 0.000125 nm. Use the
Toon run as the first product argument to the comparison script.
