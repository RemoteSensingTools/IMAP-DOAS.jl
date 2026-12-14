# OCO-2 golden SIF retrieval

This example fits real OCO-2 L1B spectra from orbit 58704a on 2025-07-15.
It uses footprint 4 at consecutive frames 5305–5308 and then skips a frame
before fitting 5310. The first frame and the gap both start a fresh shift
chain. The 758 nm fit retrieves an H₂O slant-column scale and uses a cubic
continuum. The 770 nm fit retrieves the dry O₂ reflecting pressure and uses
a quadratic continuum. Apparent SIF is a flat additive term in each fit.

The [science recipe](recipe.toml) records the reference and uncertainty for each nonlinear state. In the output, `explain_prior(IMAPDOAS.RetrievalIO.CDF5(), file, "shift758"; sounding_index=2)` shows the first frame’s contribution to the second fit.

From the package root, run the included fixture and check the fit against
the [recorded Float64 fits](analytic_reference.toml). The `--analytic` option
matches the default analytic Jacobian and Catmull–Rom interpolation. The
comparison without this option uses the embedded finite-difference,
linear-interpolation reference described below.

```sh
julia --project=. bin/imap-doas validate examples/oco2/run.toml
julia --project=. bin/imap-doas run examples/oco2/run.toml
julia --project=. examples/oco2/compare_golden.jl --analytic examples/oco2/result_cpu.nc
```

For an NVIDIA GPU, instantiate the CUDA example project and run the same
scene and recipe through its CUDA run file.

```sh
julia --project=examples/cuda -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/cuda bin/imap-doas run examples/oco2/run_nvidia.toml
julia --project=. examples/oco2/compare_golden.jl --analytic examples/oco2/result_nvidia.nc
```

`golden_scene.h5` contains the calibrated detector spectra and uncertainty,
compact ILS quadrature, TOON solar spectrum, GGG2020 H₂O, and ABSCO v5.2
dry O₂ optical depths on 15 atmospheric layers plus a below-surface extension.
It also includes meteorological pressure bounds and H₂O
anchors, and both fixed L1B Doppler factors. The fixture stores slant optical
depths. The stored relative air masses sum to one. Detector radiance, noise,
and the reference fitted spectra use the reference sounding's L1B continuum
normalization. Multiply by the scene’s
`radiance_scale_photons`, stored as `continuum_radiance_scale` in the output,
to recover photon radiance.

The embedded outputs use `OCO2-SIF-Retrieval`'s exact optimal-estimation fit
with the retrieval settings from `config/products/oco2_golden_l2h.toml`.
Both replays use Float64 and start the reference cache and shift chain at
frame 5305. The comparison ends at the spectral fit, before the product's
zero-level and Raman corrections.

`historical` records the original fit and the values it passed to the next
frame. In the reference's `src/optimal_estimation_solver.jl`, the
`state_from_compact` and `exact_design` closures at lines 173 and 190
assign `state` and `water` from each trial. The diagnostic Jacobian call
at line 303 runs after the final spectrum
is computed and captures the last negative finite-difference trial in those
variables. At line 320 the reported H₂O or pressure therefore differs from
the fitted value by 0.005 in log H₂O scale or 1 hPa, respectively, for
the fixture soundings away from their bounds. The runner uses those reported
values to initialize the next accepted frame.

`reference` records a second replay using the same solver with only the
closures' local variables renamed `full_state`, `trial_state`, and
`trial_water`. The generator
loads this method from a temporary file and retains the source and replay
SHA-256 hashes in the fixture. The comparison checks fitted states, priors,
covariance, averaging-kernel diagonals, spectra and chi-square against this
replay. It also checks the spectra and relative SIF against `historical`.

Regeneration requires the reference project, the matching L1B and
meteorology files, and the spectroscopy paths specified in the reference
configuration.

```sh
julia --project=/path/to/OCO2-SIF-Retrieval examples/oco2/prepare_golden.jl \
    /path/to/OCO2-SIF-Retrieval
```

For the paired OCO-2 and OCO-3 red-edge experiment, see the [window study and run commands](../../docs/red-window-study.md). It includes the detector scan, held-out O₂ line tests on measured radiances, and the OCO-2 within-footprint brightness check.

For the four-window preprocessor, orbit 58704a has a full L2IDP with detector spectra, weak/strong columns and cloud-screen ratios. The [operational orbit check](../../docs/implementation-plan.md#operational-orbit-reference) identifies which comparison fields are available in the reduced archive.

## Fire potassium and the 770 nm window

Use [the two-window detection recipe](potassium_detection.toml) to screen each spectrum for terrestrial K I D1 emission at 770.108 nm. A positive candidate switches both windows out of SIF mode. The 770 nm fit then reports integrated line radiance and intrinsic FWHM with their joint uncertainty. Exact external fire IDs also activate this fit. For an uncatalogued scene, omit the run's `[fire]` table. The recipe uses fixed OCO-2 footprint-4 pixel protection on catalogued fires only.

The [Washington example](fire_case.toml) includes three footprint-4 soundings with overlapping Aqua MODIS active-fire pixels on 7 September 2020. Given the prepared six-sounding orbit 32905a scene in `$CASE/scene.h5`, run from the package root

```sh
cp examples/oco2/{potassium_detection.toml,fire_case.toml} "$CASE/"
julia --project=. bin/imap-doas run "$CASE/fire_case.toml"
```

Inspect `w770__potassium_screen_status` in `fire-products.nc` for each 770 nm fit. For an active line, the `w770__potassium_*` variables (`w770__potassium_area`, `w770__potassium_intrinsic_fwhm_nm`, …) contain the area, FWHM, uncertainties and width-quality diagnostics. The [scene interface](../../docs/scene.md) defines the fields.

Prepared inputs need raw SpikeEOF scores, nominal uncertainty, detector IDs and hard eligibility to reproduce the protection study. The diagnostic script below explicitly enables potassium on all soundings and tests unconditional protection.

To compare all four combinations of line fitting and pixel protection on the same prepared scene, run from the package root:

```sh
julia --project=. examples/oco2/check_potassium.jl ORBIT/scene.h5 NEW_DIRECTORY --width-scan
```

The output contains the per-sounding state, formal line-area uncertainty, SIF–K correlation, fit statistics, and detector-space models and residuals in physical radiance. The example assumes a 2 pm Gaussian and 15 pm Lorentz HWHM. The width scan evaluates 7.5, 15, 30 and 45 pm Lorentz HWHM. Add `--fire-table examples/oco2/fire_case.toml` for the Washington case to repeat the scan with the independently classified fire-only policy. The 757 nm water control and operational comparison run independently:

```sh
julia --project=. examples/oco2/check_replay_water.jl --spectra examples/oco2/recipe.toml WATER_DIR ORBIT ORBIT/scene.h5
julia --project=. examples/oco2/evaluate_replay.jl ORBIT/scene.h5 PARITY_DIR
julia --project=. examples/oco2/compare_idp.jl ORBIT/scene.h5 PARITY_DIR/result_cpu.nc L1B.h5 IDP.h5 idp.csv
```

## Calibrating protected detector pixels across footprints

Each OCO footprint has its own dispersion and instrument line shape (ILS). The [calibration script](calibrate_spike_pixels.jl) projects three absorption cores in the prepared high-resolution Toon solar spectrum (769.7744, 769.8905 and 770.1099 nm) and an unresolved terrestrial potassium line (770.108 nm) onto the native detector. Each solar feature uses its local absorption depth relative to a baseline connecting shoulders ±25 pm away. At each allowed displacement the script selects good pixels receiving at least 70% of the strongest channel's response to that feature. This study threshold selects the line cores. The union is frozen before a retrieval and the same IDs apply to every frame using that map.

The last five arguments specify the minimum and maximum **signed solar Doppler displacement**, the corresponding **telluric Doppler displacements**, and the absolute **residual wavelength shift**, all in pm at 770.108 nm. For native velocities in m/s, the telluric factor is `1 − spacecraft_velocity/c` and the solar factor multiplies this by `1 + solar_velocity/c`. Subtract the fitted wavelength offset when projecting a rest-frame wavelength onto a detector. From the package root, reproduce the example maps with

```sh
julia --project=. examples/oco2/calibrate_spike_pixels.jl "$OCO2_L1B_58704A" examples/oco2/golden_scene.h5 oco2-map.toml -1 1 -1 1 5
julia --project=. examples/oco2/calibrate_spike_pixels.jl "$OCO3_CALIBRATION_30538A" examples/oco2/golden_scene.h5 oco3-map.toml -18 14 -16 15 5
```

The [OCO-2 58704a map](spike_pixels_oco2_58704a.toml) selects 10–11 pixels per footprint. Its Doppler envelope covers the full granule's reported velocities. The [OCO-3 30538a map](spike_pixels_oco3_30538a.toml) selects 16–18 per footprint. Its wider envelope covers the velocities observed in the available 108-frame sample of the granule. Both maps allow a further ±5 pm fitted offset. Use the generated `[windows.w770.spike_eof.footprints]` table in a recipe whose detector ranges include all the listed pixels. Freeze a new map when a different calibration, solar window, velocity envelope or residual-shift allowance applies.

Both tables are instrument projections. The measured protection comparisons use the separate [FP4 demonstration settings](potassium_fp4.toml) on OCO-2. Full-footprint efficacy and OCO-3 retrieval behavior require their own measured tests. Native hard-quality exclusions continue to apply in every footprint.

The [paired SIF and fire validation](../../docs/oco-sif-validation.md) reports spectral agreement, raw SIF, runtime, line-width sensitivity and the measured ocean spike control.

## Matching FIRMS hotspots to OCO soundings

[match_fire_footprints.jl](match_fire_footprints.jl) writes the `[fire]` table for a run from a native OCO L1B and a local FIRMS active-fire CSV. It tests whether a hotspot center falls inside the measured O₂-band footprint or on its boundary, unwrapping the four corner longitudes across the date line. The time comparison uses the UTC date and tenth of a second encoded in the OCO sounding ID and the UTC acquisition minute in FIRMS. A match requires both conditions.

For the Washington case, supply the orbit 32905a XS L1B and the [2020 US MODIS archive](https://firms.modaps.eosdis.nasa.gov/data/country/2020/modis_2020_United_States.csv). From the package root run

```sh
julia --project=. examples/oco2/match_fire_footprints.jl "$OCO2_L1B_32905A" "$FIRMS_CSV" fire-table.toml \
    --satellite=Aqua --minutes=10 --confidence=80 --frames=134:136,138:140 --footprints=4 --clean-o2
```

The 21:03 UTC Aqua pass yields 3, 3 and 2 centers at confidence ≥80% in frames 134–136, respectively, and zero in frames 138–140. The three IDs in `fire-table.toml` reproduce [the example run](fire_case.toml). Insert the generated table once in the run TOML. Standard output lists matching frames, footprints, IDs and counts. Omit `--frames` and `--footprints` to scan the granule. For all 7,728 soundings in this granule the same filters yielded 73 positive matches. An independent polygon containment calculation with GEOS reproduced every ID and count.

Defaults are ±10 minutes and MODIS confidence ≥80%. For VIIRS, use the product's categorical threshold, e.g. `--confidence=h`. When the CSV contains the FIRMS `type` field, the matcher keeps presumed vegetation fires (0). It excludes invalid corners and O₂ geolocation, time, ephemeris and attitude flags. `--clean-o2` also requires the remaining O₂ footprint quality bits to be zero. A positive match is independent spatial and temporal evidence of fire. Footprint edges use straight segments in locally unwrapped longitude and latitude. Hotspot pixel size, cloud cover, acquisition lag and geolocation uncertainty limit attribution near an edge. A sounding without a matched hotspot can still contain fire.
