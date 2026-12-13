# Choosing the spectral integration grid

The high-resolution grid samples atmospheric transmission and sunlight before the measured instrument line shape is applied. A change in spacing can move fitted SIF or gas columns while leaving the detector residual and reduced χ² almost unchanged. Check the fitted quantities and their uncertainties alongside the residuals.

## Radiance-space OCO-2 SIF

The benchmark uses orbit 37333a with the modern radiance recipe, the fixed mission detector map, measured L1B and meteorology, GGG2020 H₂O near 758 nm, ABSCO 5.2 O₂ near 770 nm, and the same tabulated disk-integrated Toon spectrum throughout. All runs use Float64. Only the model grid spacing varies. The solar table has median wavelength increments of 0.55 pm near 758 nm and 0.61 pm near 770 nm. Refinement interpolates the same solar and ABSCO tables and evaluates the H₂O line model at the finer spacing. It cannot recover spectral information absent from the supplied tables.

Use the [mission staging instructions](README.md) to prepare a native run. Select frames 433–436, 865–868 and 897–900 and all eight footprints for this 96-slot comparison. Each set of four adjacent frames exercises the shifts' previous-frame priors; the three blocks sample water, land and mixed scenes. Use eight CPU workers or four workers on one L40S GPU. Set the backend in the run TOML and use its matching Julia environment.

```sh
julia -t8 --project=examples/oco2/native examples/oco2/native/grid_benchmark.jl \
    CPU.toml results/cpu 2 1 0.5 0.25 0.125 0.0625
julia -t8 --project=examples/cuda examples/oco2/native/grid_benchmark.jl \
    CUDA.toml results/cuda 2 1 0.5 0.25 0.125 0.0625
python examples/oco2/native/grid_convergence.py results/figures results/cpu results/cuda
```

Spacings on this command line are **picometers**. Run TOML uses nanometers. The CUDA project supplies the pinned CUDA and GPUCompiler stack. Each backend processes the same scene selection once to warm Julia and then times three full runs per spacing, reversing the spacing order on the middle pass. Timing starts at the public `run_retrieval` call and includes native L1B/Met reads, input hashing, layer spectroscopy, fitting, device transfers and the final product write. Parsing the run and recipe, including loading the tabulated solar source during recipe construction, precedes this timer. The plot shows median elapsed time and its observed range. The CPU and GPU jobs overlapped on the shared host, and the three passes do not fully balance run order. The CSV retains each timing.

The comparison verifies input digests, ordered sounding IDs, measured wavelengths, pixel IDs, masks, radiance and noise. The CSV reports all attempted IDs, changes in band readiness, solver status and SIF usability, and changes in walking-prior use on common prepared fits. Each window's quantitative comparisons use the same soundings that converged and produced usable SIF at **every** spacing on that backend. Differences are relative to the finest sampled result. SIF is expressed in units of that fit's posterior standard deviation, and spectral RMS in units of each channel's measurement noise.

The table uses median times over all 96 attempted slots and reports accuracy on the GPU.

| Both window grids (pm) | CPU (s) | L40S (s) | 758 nm SIF p95 (σ) | 770 nm SIF p95 (σ) | 770 nm spectral RMS p95 (noise σ) |
|---:|---:|---:|---:|---:|---:|
| 2 | 6.93 | 2.52 | 0.05583 | 0.32164 | 0.30593 |
| 1 | 12.82 | 3.12 | 0.00750 | 0.11265 | 0.06837 |
| 0.5 | 24.61 | 3.70 | 0.00126 | 0.02452 | 0.03260 |
| 0.25 | 48.31 | 5.65 | 0.00053 | 0.00935 | 0.01328 |
| 0.125 | 95.64 | 9.20 | 0.00021 | 0.00491 | 0.00525 |
| 0.0625 | 189.55 | 15.54 | reference | reference | reference |

The 96-slot GPU sweep had 95 common usable 758 nm fits and 96 at 770 nm. The 2 pm result converged on one additional 758 nm sounding (frame 436, footprint 4). The five finer grids reached the iteration limit on that sounding. All 770 nm fits retained their status. At 2 pm, the 770 nm median reduced χ² was 1.102 and the 95th percentile absolute change in effective O₂ pressure was 43.7 hPa. At 0.125 pm those values were 1.058 and 0.253 hPa.

Halving the reference spacing again to 0.03125 pm on the L40S preserved all fit statuses and prior-use decisions. At 0.0625 pm the absolute SIF differences from that run were 0.000022σ and 0.00196σ at the 95th percentile at 758 and 770 nm, respectively. The maximum at 770 nm was 0.00775σ. The ILS quadrature samples the tabulated response on each grid, so differences can vary with the alignment of integration nodes and line centers.

The mixed-grid trial uses the same modern recipe and detector pixels. Set its spacings in the run file as follows.

```toml
[product]
spectra = "all"
omit = []

[oco]
grid_step_nm = 0.001

[oco.window_grid_step_nm]
w770 = 0.000125
```

The checks below read the spectra and the prior trace, which `grid_benchmark.jl` and `stage_mission_l2h.jl` also keep.

On the same 96 slots, the mixed run took **15.64 s on CPU and 4.01 s on the L40S** in three warmed trials, compared with **95.64 s and 9.20 s** for uniform 0.125 pm. On the mixed-grid CPU profile, fitting took 68.8 cumulative worker-seconds and layer spectroscopy took 37.4. The corresponding GPU values were 6.43 and 4.25. Workers overlap, so these totals exceed individual wall times. Across all six uniform grids, CPU and GPU had identical fit statuses and SIF usability on the same IDs and detectors. Their largest paired SIF difference was 1.91 × 10⁻⁷ CPU posterior standard deviations.

We also compared each window in the mixed product to the uniform run that used its spacing (Float64 products of an earlier version; the checker now resolves Float32 columns to one rounding step). Every stored CPU fit field matched exactly. On CUDA the largest SIF change was 8.3 × 10⁻¹¹ posterior standard deviations and the largest modeled sample change was 1.9 × 10⁻⁹ detector-noise standard deviations. With the checker’s strict absolute tolerance, five CUDA entries exceeded the threshold. They were one detector shift (4.9 × 10⁻¹⁰ pm), its two symmetric covariance entries with pressure, and the shift carried into the next frame’s initial value and prior mean. The following CUDA invocation accepts these numerical differences while requiring exact discrete fields.

```sh
python examples/oco2/native/check_mixed_grid.py mixed.nc grid_1.0pm.nc grid_0.125pm.nc \
    --atol 1e-9 --rtol 1e-8
```

For an independent check, we applied the mixed grid and a uniform 0.0625 pm grid to the existing glint and bright-land holdouts. Each pair used the same backend, original contiguous frames and walking priors. This comparison covers raw retrievals. The mission calibration records both grid settings when it binds a zero-level table to a recipe.

| Holdout | Slots | Common converged fits per band | 758 nm SIF p95 / maximum (σ) | 770 nm SIF p95 / maximum (σ) | 770 nm pressure p95 (hPa) |
|---|---:|---:|---:|---:|---:|
| Ocean glint 35966a | 512 | 512 | 0.0116 / 0.0140 | 0.0036 / 0.0097 | 0.193 |
| Bright Sahara land 35870a | 256 | 256 | 0.0170 / 0.0240 | 0.0063 / 0.0115 | 0.198 |

The mixed and fine runs agreed on readiness, solver status, SIF usability, previous-frame prior use, and the native quality gates for all 1,536 window fits. The mixed-minus-fine mean raw SIF difference at 758 nm was −0.00010 over glint and −0.00329 over the Sahara, in equivalent unpolarized mW m⁻² sr⁻¹ nm⁻¹. To compare two such products, run the scorer with the mission quality policy used for that processing version.

```sh
python examples/oco2/native/score_grid_pair.py mixed.nc uniform_fine.nc --l1b "$L1B" \
    --configuration ../OCO2-SIF-Retrieval/config/products/oco2_golden_l2h.toml \
    --soundings sounding_pairs.tsv > window_summary.tsv
```

## Checks on a wider orbit sample

An earlier 512-slot sample of the same orbit compared 1 and 0.25 pm against 0.125 pm. That recipe capped fitted reflecting pressure at the Met surface and selected 758 nm detectors by wavelength. Measured detector masks were verified identical across its three grids. The 96-slot recipe permits an effective O₂ pressure up to 1.3 times Met pressure and fixes detector IDs in both windows. Among 380 common 758 nm fits, the 95th percentile absolute SIF changes were 0.0109 and 0.00073 posterior standard deviations. Among 382 common 770 nm fits they were 0.241 and 0.0404. At 770 nm, the corresponding 95th percentile absolute changes in fitted reflecting pressure were 13.3 and 1.20 hPa. At 1 pm, five of 382 common 770 nm fits moved by more than one posterior standard deviation in SIF, with a maximum change of 1.34σ. Four of those five fits reached the Met pressure cap at both spacings. The 0.25 pm maximum was 0.087σ. Both coarser grids changed the same 770 nm convergence result at frame 337, footprint 2, affecting prior use in the next frame. The 770 nm pressure and SIF merit a finer grid than would be suggested by inspecting median reduced χ² alone.

The [historical four-window oxygen study](../legacy/oxygen_grid.md) uses log-radiance SIF, a different solar source and the 58704a L1B granule. On 512 sounding slots, 2 pm changed 15 cloud categories relative to 0.0625 pm. Both 0.25 and 0.125 pm gave the reference cloud categories on all 512 slots. At 0.125 pm the 95th percentile absolute change in the 771 nm O₂ ratio was 0.00039, or 0.040 posterior standard deviations.

The [gas-only grid sweep](../legacy/gas_grid.md) holds the oxygen sampling fixed while refining the weak and strong CO₂ windows. The [OCO-3 comparison](oco3_grid.md) checks whether finer sampling explains the 758 nm shift on a second instrument.

## Fine ABSCO oxygen tables at 770 nm

Changing the native O₂ table from 0.01 to 0.002 cm⁻¹ shifted raw SIF downward
and fitted effective reflecting pressure upward. The same fixed detectors,
measured ILS, Toon solar spectrum, meteorology, pressure prior and 0.125 pm
integration grid were used for each pair. All 352 w770 fits converged in
both runs. SIF usability, quality screening and walking-prior decisions
agreed throughout. The independent 758 nm H₂O window reproduced SIF within
3 × 10⁻¹² posterior standard deviations.

| OCO-2 sample | Soundings | Median ΔSIF (public posterior σ) | p95 absolute ΔSIF (σ) | Median Δpressure (hPa) | p95 RMS model change (detector σ) |
|---|---:|---:|---:|---:|---:|
| Mixed surfaces, 37333a | 96 | −0.0202 | 0.0270 | +3.16 | 0.0153 |
| Ocean glint, 35966a | 128 | −0.0158 | 0.0219 | +2.24 | 0.0113 |
| Bright Sahara, 35870a | 128 | −0.0222 | 0.0296 | +2.15 | 0.0163 |

Differences are fine minus public. Each holdout samples four contiguous frames
per block, with all eight footprints. On 37333a, refining the w770 integration
grid to 0.03125 pm gave a p95 absolute table effect of 0.0265σ. Retaining only
every fifth wavenumber of the fine-source table reproduced the public-table SIF
within 7 × 10⁻⁹σ on both grids. This attributes the change to additional
samples within the O₂ lines. The dry O₂ LUTs for this effective-pressure model
span 12960–13010 cm⁻¹ and preserve the source Float64 wavenumbers.

Compare a pair with `score_grid_pair.py fine.nc public.nc --l1b "$L1B" --oxygen-table` and
the same mission `--configuration` used for the grid study above. These
figures describe raw SIF before zero-level calibration.
