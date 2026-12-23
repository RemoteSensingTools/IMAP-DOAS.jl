# SIF beyond 771 nm on OCO-2 and OCO-3

Use **771.08–772.30 nm** on both missions for the long-wave research fit. Fit one additive apparent SIF amplitude over the full interval and report it at 771.405 nm. Use the fixed detector map for each footprint and the native flag-zero mask. On the tested granules OCO-2 contributes 54–57 good channels, all below 772 nm. OCO-3 contributes 99–100, including 24–25 above 772 nm. The 771.08–771.73 nm fit provides a control with comparable spectral coverage on both missions.

## What the detectors can measure

Dispersion was evaluated on one-based detector pixels separately for all eight footprints. The native L1B header defines `bad_sample_list == 0` as good and mask value 2 as a spatial problem. Use the mission mask by default and report any experiment that admits spatially flagged samples separately.

| Instrument and granule | First native center (nm) | Last native center (nm) | First flag-zero center (nm) | Last flag-zero center (nm) |
|---|---:|---:|---:|---:|
| OCO-2 nadir 58704a, 2025-07-15 | 757.634–757.663 | 772.543–772.577 | 759.185–759.215 | 771.747–771.781 |
| OCO-3 science 30538a, 2024-09-25 | 757.717–757.734 | 772.608–772.615 | 757.891–757.908 | 772.489–772.496 |

Endpoint ranges are over the eight footprints of each granule. Their shared native envelope runs from approximately 757.734 to 772.543 nm across all 16 footprints. Requiring flag-zero endpoints gives a shared envelope of approximately 759.215–771.747 nm. Check individual channel flags inside those bounds.

OCO-2 glint orbit 18689a (2018-01-05) also ended at good pixel 950 across the footprints. OCO-3 orbit 30538a ended at good pixel 1006. The shortest flag-zero red edge among the 16 footprints in the paired screen was 771.747 nm on OCO-2. This sets the upper limit for the common candidate search on these granules. Check additional epochs, modes, spatial homogeneity, calibration validation range and per-sounding masks before adopting a window. [OCO-2/3 Level 1B ATBD](https://docserver.gesdisc.eosdis.nasa.gov/public/project/OCO/OCO_L1B_ATBD.pdf) · [OCO-3 preflight characterization](https://doi.org/10.1029/2025EA004317)

Across 30 local OCO-2 granules selected by year and product code from 2018 through 2026, every one of the 240 footprint headers had 24–25 native centers in 772.00–772.30 nm. All of those centers had spatial-problem flag 2. The last flag-zero center ranged from 771.747 to 771.782 nm. The survey included the GL, ND, TG and XS product codes, with 11 distinct dispersion/mask combinations across the 30 granules. On OCO-3, both measured 2024 orbit samples retained 24–25 flag-zero channels in that same interval. Earlier OCO-2 partial headers without the bad-sample list cannot establish strict coverage.

## First detector-space screen

The [Julia screen](../examples/oco2/screen_red_windows.jl) convolves Toon 2024 disk-integrated sunlight times O₂ and H₂O transmission with each channel's measured ILS on a 0.0005 nm grid. With both granules supplied, it restricts candidates to the intersection of the spectral coverage of all footprints and sweeps contiguous windows starting at 771.00 nm in 0.02 nm steps with widths 0.30, 0.50 and 0.65 nm. It requires full ILS support in all input spectra and at least 12 good pixels per footprint. The oxygen table ends at 772.8 nm, which also limits the reddest OCO-3 channels available to this particular scan.

A resolved solar minimum in the solar-only detector spectrum must be at least 1% below a shoulder on each side within 0.06 nm. This solar feature list is made once per footprint. A window counts features whose centers it contains, so a shoulder can lie outside the candidate. For a candidate near a bad-pixel gap, verify both shoulders on contiguous channels in the retrieval test. At each such center we measure the fractional radiance depression caused by each gas by recomputing the spectrum with that gas omitted. A depression of at least 0.2% counts as a blend with that gas. These counts describe observable features at instrument resolution, including absorption in line wings. Both thresholds are explicit analysis choices.

The precision estimate is the reciprocal norm of the additive SIF response after projection against a quadratic multiplicative detector continuum, a common wavelength shift and both gas-column Jacobians. Channel noise is equal, gas columns are free in the local linear fit, and nominal surface continuum and apparent SIF are one and zero, respectively. Smaller standard deviation per unit detector noise is better. The screen uses one fixed O₂ cross section (600 hPa, 270 K), a tropical profile-weighted H₂O cross section, slant columns of 10²⁵ and 10²³ molecules cm⁻², respectively, and zero Doppler shifts. This measures local spectral distinguishability under a direct path. Actual retrieval bias and precision depend on the sounding.

| Instrument and interval (nm) | Solar minima | With O₂ | With H₂O | SIF σ per unit noise |
|---|---:|---:|---:|---:|
| OCO-2 771.08–771.73 | 4 | 2 | 0 | 2.47 |
| OCO-3 771.08–771.73 | 4 | 2 | 0 | 2.41 |

Table entries are footprint medians. Of 41 shared intervals tested, this window minimized the largest predicted SIF standard deviation across all 16 footprints. The worst-footprint values were 2.4754 on OCO-2 and 2.4196 on OCO-3 per unit detector noise. Two of the four resolved solar minima crossed the O₂ blend threshold on each mission, so retain O₂ in the fit. No H₂O blend crossed the threshold at those centers in the reference atmosphere.

The earlier OCO-2 prototype fitted 771.20–772.50 nm on real spectra. In 3,068 matched soundings it had weaker SIF–O₂ posterior correlation and roughly 40% higher SIF uncertainty than the heritage fit near 770 nm. Its input channel policy and wider spectral coverage differ from this flag-zero screen. The measured test below compares both masks on the same OCO-2 soundings. The earlier comparison is documented separately in `OCO2-SIF-Retrieval/docs/o2_771_prototype.md`.

## O₂ spectroscopy beyond 772 nm

AtmosphericAbsorption.jl predicts three HITRAN2024 O₂ line centers between 772 nm and the reddest native OCO-3 sample in this pair of granules. For each footprint, the [oxygen diagnostic](../examples/oco2/check_red_oxygen.jl) integrates disk-integrated Toon sunlight with and without O₂ against each channel's ILS. It reports the largest fractional depression among channel centers within ±0.02 nm of each catalog position. The calculation uses a Voigt cross section at 600 hPa and 270 K, 10²⁵ slant O₂ molecules cm⁻², and zero Doppler shift. These are modeled line depths for a reference atmosphere.

| O₂ center (vacuum nm) | OCO-2 model, spatial flag 2 | OCO-3 model, flag 0 |
|---:|---:|---:|
| 772.03843 | 1.82–1.87% | 1.87–1.92% |
| 772.24333 | 1.88–1.94% | 1.93–1.99% |
| 772.36124 | 2.20–2.27% | 2.29–2.32% |

Each range spans eight footprints. The first two lines lie inside the OCO-3 preflight interval with direct ILS and dispersion measurements (through 772.30 nm). The third offers a test of the calibration farther out. All three would require admitting spatially flagged samples on this OCO-2 granule. From the package root run `julia --project=. examples/oco2/check_red_oxygen.jl "$OCO2_L1B" "$OCO3_L1B"`. [OCO-3 preflight calibration, Table 2](https://doi.org/10.1029/2025EA004317)

## OCO-3 detector-edge diagnostic

The following OCO-3-only experiment characterizes the extra detector channels. Its intervals lie outside the shared product definition. For granule 30538a we extended the 600 hPa, 270 K O₂ cross section to 773.25 nm with AtmosphericAbsorption.jl, preserving the original Voigt model, broadening and wing cutoff. This supplies full ILS support through the last good pixel. Using the same eight footprints, gas columns, apparent flat SIF coefficient, noise and nuisance states as above gives the following medians.

| Fit window (nm) | Good pixels per footprint | Solar minima | SIF σ per unit noise |
|---|---:|---:|---:|
| 771.50–772.15 | 53 | 3 | 2.62 |
| 771.50–772.30 | 65–66 | 4 | 2.58 |
| 771.50–772.48 | 80–81 | 4 | 2.54 |
| 772.15–772.48 | 27–28 | 1 | 29.08 |

All four windows have zero median gas blends under the screen's 0.2% criterion. Extending the upper endpoint from 772.15 to 772.48 nm improves predicted precision by about 3% for one shared SIF amplitude. Fitting a separate red-tail amplitude requires its own information test. The red-tail-only fit here has about eleven times the noise sensitivity of the full interval. Use 772.30 nm as an intermediate cutoff for real-data fits because it marks the end of directly measured preflight dispersion and ILS. Check the added channels against on-orbit solar spectra and matched Earth soundings by footprint. For OCO-2, extending past the flag-zero limit requires a dedicated paired test of mask-value-2 channels on homogeneous and heterogeneous scenes. [OCO-3 preflight calibration, Table 2](https://doi.org/10.1029/2025EA004317)

## Measured radiance and held-out line cores

The radiance-space experiment uses the same detector wavelength bounds on both missions. The base fit spans 771.08–771.73 nm with flag-zero samples. The extended fit spans 771.08–772.48 nm and admits flags 0 and 2. A third fit keeps the extended bounds and admits only flag zero, providing a same-sounding control for the mask change. The analysis samples across each granule and all eight footprints, selecting valid L1B soundings with solar zenith ≤70°, viewing zenith <85° and positive finite radiances and noise. The per-pixel noise uses the band-specific L1B signal scale and photon and background coefficients. No empirical SIF zero correction is applied.

Each sounding uses its own solar and spacecraft Doppler factors, two-way geometric air mass, and measured footprint ILS. AtmosphericAbsorption.jl supplies the 2024 Toon disk-integrated solar spectrum and HITRAN2024 O₂, with a Voigt profile at 600 hPa and 270 K. The reference vertical O₂ and H₂O columns are 4.45 × 10²⁴ and 6.69 × 10²² molecules/cm². H₂O uses a tropical profile-weighted cross section. A noise-weighted linearized model fits a quadratic continuum multiplying the water-attenuated solar spectrum, a flat additive radiance, an O₂ imprint amplitude, and a first-order common wavelength shift. The O₂ imprint is the difference between the projected spectra with and without oxygen. Its amplitude is an effective feature scale. The reported apparent SIF divides the fitted additive radiance by the fitted total continuum at 771.405 nm. These choices allow paired comparisons without assuming that the inferred additive signal is entirely fluorescence.

For prediction, exclude all pixels within ±0.032 nm of any of the three catalog centers in the telluric rest frame. Fit the remaining pixels twice, with and without O₂. Each model refits the continuum, apparent SIF and wavelength shift using its own shift derivative. Compare their mean squared noise-normalized errors on the same withheld pixels. To measure individual features, average the deficit from the oxygen-on fit's continuum-plus-solar baseline within ±0.018 nm of each center. Subtract a linear interpolation of the mean deficits on its two shoulders, 0.038–0.065 nm away. Apply the identical operation to the predicted O₂ imprint. Only the cores are withheld. The flanks help determine the nuisance parameters.

Use a native grouped L1B as both of the first two arguments. An OPeNDAP science subset may instead be paired with a header from the same granule, retaining native pixel order and the calibration fields. The final argument selects every *n*th frame in the supplied science file. The per-sounding CSV includes both masks, both held-out errors, and the measured and predicted depths in continuum fractions.

```sh
julia --project=. examples/oco2/check_measured_red.jl "$OCO2_L1B" "$OCO2_L1B" \
    oco2-red.csv "$WATER_CROSS_SECTION_CSV" 64
julia --project=. examples/oco2/check_measured_red.jl "$OCO3_HEADER" "$OCO3_SCIENCE_SUBSET" \
    oco3-red.csv "$WATER_CROSS_SECTION_CSV" 1
julia --project=. examples/oco2/check_red_spatial.jl "$OCO2_L1B" oco2-red.csv
```

### Results on the two measured granules

We sampled native OCO-2 frames starting at frame 1 with stride 64 (105 of 6,702 frames). The OCO-3 subset starts at native frame 1 with stride 74 (108 of 7,944 frames). For a full grouped OCO-3 granule, pass it as both inputs and use stride 74 to reproduce the subset experiment. The subset file-local frame index maps to the original as `1 + 74*(frame - 1)`, and its sounding IDs match the original granule. After selection there were 732 OCO-2 soundings across 92 frames and 680 OCO-3 soundings across 88 frames. Each sample covers all eight footprints. These orbits cover different scenes.

| Catalog center, vacuum nm | OCO-2 measured / predicted | OCO-3 measured / predicted |
|---:|---:|---:|
| 772.03843 | 0.97% / 1.01% | 1.08% / 1.08% |
| 772.24333 | 1.28% / 1.30% | 1.36% / 1.39% |
| 772.36124 | 1.54% / 1.53% | 1.58% / 1.63% |

Values are median shoulder-corrected depressions as percentages of the fitted continuum. Adding O₂ reduced the median held-out mean squared noise-normalized error from 12.50 to 0.98 on OCO-2 and from 19.90 to 1.12 on OCO-3. It improved prediction on 96.9% and 98.2% of the respective soundings. This supports using O₂ in a fit extending through these lines, including the 772.36124 nm feature beyond the 772.30 nm preflight calibration interval on OCO-3. The line-core data establish sensitivity to oxygen. A separate validation with an independent SIF reference or zero-SIF controls is needed to establish fluorescence accuracy.

The extended interval retained 114–115 pixels on each instrument. With flag zero alone it retained 54–57 on OCO-2 and all 114–115 on OCO-3. Changing from the base to the extended window shifted the median paired apparent SIF by −0.237 and −0.097 percentage points of the fitted continuum, respectively. Since geometry, scene types and dates differ between these orbits, these shifts cannot be interpreted as an intermission SIF calibration.

### OCO-2 spatial mask check

For orbit 58704a, the unsummed continuum color at FPA 920 corresponds to ascending science sample 101 (about 759.37 nm in footprint 4). The native footprint bounds require a four-row clocking adjustment at this color. The reconstructed mean matches the science pixel to a median absolute 0.21% after footprint gain normalization. The same offset also improved agreement in an independent check on orbit 18689a. Within each footprint, compare the medians of the first and last thirds of its rows, dividing their difference by their mean. Subtract the full-orbit median signed contrast for each footprint before taking its magnitude. This measures across-footprint brightness structure at an independent wavelength. [OCO-2 Data Product User’s Guide, clocking and slice geometry](https://docserver.gesdisc.eosdis.nasa.gov/public/project/OCO/OCO2_DUG.V9.pdf#page=55)

The following comparison keeps 771.08–772.48 nm fixed and pairs each sounding with itself, first excluding and then admitting mask-value-2 channels. Low and high contrast are the bottom and top quartiles within footprint and continuum brightness quartile. Each group contains 192 of the 732 accepted soundings. SIF changes are percentage points of the fitted continuum at 771.405 nm.

| Spatial contrast group | Median contrast | Median signed SIF change | Median absolute SIF change | 90th percentile absolute change |
|---|---:|---:|---:|---:|
| Low | 0.59% | −0.207 pp | 0.327 pp | 1.042 pp |
| High | 26.17% | −0.265 pp | 0.310 pp | 0.842 pp |

The high-contrast group showed a similar typical absolute shift on this orbit. Both groups show an apparent SIF shift when the mask changes. The experiment lacks an independent true SIF value, and a single direction of continuum contrast cannot represent every form of spatial contamination.

## Layer-resolved fits and signed SIF injection

The [layer-resolved replay](../examples/oco2/study_red_layers.jl) uses the
same wavelength choices on all four granules. It freezes the detector
intervals by instrument and footprint before reading the scene spectra.
The measured fits use layer pressure, temperature and water vapor from the
matching L2Met, ABSCO v5.2 O₂ and H₂O cross sections, Toon solar lines, the
measured detector ILS and a 0.125 pm forward grid. The native reader applies
each sounding's Doppler velocities, zenith angles, noise and saturation
calibration. The analysis requires a zero sounding-quality flag, a solar
zenith of at most 70°, a viewing zenith below 85° and at least 12 usable
detectors. Each available footprint and land, water or mixed surface pair
contributes one scene, alternating the 25th and 75th Met water-column
percentiles across footprints.

The two OCO-3 L1B subsets retain the original channels and native header
values. The 30538a forward L1B subset has all eight footprints from every
74th frame of 7,944, with all 864 sounding IDs matched to the 11r Met
granule `oco3_L2MetSC_30538a_240925_B11069r_241108031001.h5`. The
independent 30537a retrospective L1B
`oco3_L1bScSC_30537a_240925_B11069r_241114011204.h5` uses every 125th frame
of 7,974 and matches all 512 IDs to
`oco3_L2MetSC_30537a_240925_B11069r_241108042330.h5`. The assembler verifies
the granule identity and exactly matching IDs before combining the NASA
header, geometry and radiance subsets. OCO-2 replay uses the matched L1B
and Met pairs for 58704a and 37333a. [OCO-3 Level 2 Met collection](https://www.earthdata.nasa.gov/data/catalog/ges-disc-oco3-l2-met-11r)

| Fit interval (vacuum nm) | Good OCO-2 detectors before scene masks | Good OCO-3 detectors before scene masks |
|---|---:|---:|
| 769.55–770.38, heritage | 63–64 | 63–64 |
| 771.08–771.73, shared red candidate | 52–53 | 52–53 |
| 771.08–772.48, extended | 54–57 | 114–115 |
| 772.00–772.30, red tail | 0 | 24–25 |

The measured fit estimates a quadratic continuum, apparent SIF, residual
wavelength shift and O₂ scale. It fixes H₂O to the native Met profile. The
injection reuses the matched ILS, layer optics, Doppler mapping, absolute
radiance scale, detector noise and mask of each scene. A flat apparent SIF
offset injects zero or ±0.5 percentage points of a known continuum. Separate
zero-SIF runs enhance the O₂ column by 10%, the H₂O column by 20%, and both
together, keeping each layer's cross section, line broadening and air mass
fixed. The fixed-O₂ control isolates O₂ model error in the two scenarios with
enhanced O₂. These injections omit random noise so that the recovered offset
directly measures model leakage at the observed noise weights. Formal SIF
uncertainty divides the coefficient's formal error by the fitted total
continuum. Real-data SIF accuracy also depends on scattering, surface
structure and independent SIF reference data.

The strict mask uses flag-zero detector channels through all windows. The
scene check additionally requires finite positive measured radiance and noise
and radiance below the native saturation limit. A separate OCO-2 replay admits
flag 2 in the extended and tail intervals, keeping the rest of the detector
checks and the scene sample fixed.

### Results from 74 matched soundings

The sample contains 24 land, 32 water and 18 mixed scenes. The Met water
column spans 6.24–64.55 kg m⁻², and the two-way air mass spans 2.01–4.11.
An independent L1B calibration and noise calculation reproduced each observed
detector count under both masks. All 74 scenes converged in each of the three
broader strict-mask intervals. Both OCO-2 granules had zero flag-zero
red-tail channels across all eight footprints. All 32 selected OCO-2
soundings (8 on 37333a, 24 on 58704a) therefore had zero usable tail channels
under the strict mask. The tail fit converged on all 42 selected OCO-3
soundings. The checked masks establish coverage for these granules and
observing conditions. Promotion would require validation across additional
instrument calibration periods and independent SIF reference data.

| Mission and orbit | Soundings | Heritage formal SIF σ (pp) | Shared red σ (pp) | Extended σ (pp) | Red-tail σ (pp) |
|---|---:|---:|---:|---:|---:|
| OCO-2 37333a | 8 | 0.347 | 0.504 | 0.501 | |
| OCO-2 58704a | 24 | 0.398 | 0.577 | 0.573 | |
| OCO-3 30537a | 21 | 0.363 | 0.539 | 0.484 | 2.821 |
| OCO-3 30538a | 21 | 0.268 | 0.393 | 0.351 | 2.060 |

Table entries are median percentage points of the continuum. The median
paired uncertainty ratio of shared red to heritage spans 1.442–1.463 across
orbits. Extending the strict red interval reduces paired formal uncertainty
by about 10.5% on OCO-3 and about 1.0% on OCO-2. The measured shared-red
median residual RMS ranges from 0.903σ to 0.929σ. The median measured
apparent SIF changes from heritage to shared red range from −1.047 to
−0.390 percentage points. A comparable residual and a well-conditioned
injection are insufficient to identify which measured offset is fluorescence.

The zero and ±0.5 percentage-point injections recover the imposed values to
within 8 × 10⁻¹³ percentage points in each of 328 available scene/window/mask
combinations. With O₂ fitted, a 10% O₂ perturbation has less than
5 × 10⁻⁷ percentage points of leakage in these same-model tests. Holding O₂
fixed raises the 95th percentile absolute false SIF to 1.351–1.707 percentage
points in heritage and 0.091–0.251 in shared red. With 20% higher true H₂O
and fixed fitted H₂O, that percentile stays below 0.0063 percentage points
in shared red on each orbit.

In the same OCO-2 extended interval, admitting spatial flag 2 reduces formal
uncertainty by about 10%. It shifts the measured median apparent SIF by
−0.182 percentage points on 58704a and −0.093 on 37333a. Median absolute
changes are 0.223 and 0.288 percentage points, respectively. These comparisons used
771.08–771.73 nm as the common-coverage control. The isolated red tail
has substantially higher SIF uncertainty even on OCO-3.

```sh
julia --project=examples/oco2/native -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/oco2/native examples/oco2/study_red_layers.jl "$WORK" "$ABSCO_V52" "$TOON_LINES" \
    oco3_30538a "$OCO3_30538_L1B" "$OCO3_30538_MET" 1 \
    oco3_30537a "$OCO3_30537_L1B" "$OCO3_30537_MET" 1 \
    oco2_58704a "$OCO2_58704_L1B" "$OCO2_58704_MET" 73 \
    oco2_37333a "$OCO2_37333_L1B" "$OCO2_37333_MET" 19
python examples/oco2/summarize_red_layers.py "$WORK/red_layers.csv" --out "$WORK"
```

Use [the OCO-3 subset assembler](../examples/oco2/assemble_red_l1b.py) when
input fields arrive in multiple OPeNDAP files. Pass the ILS/header subset,
science subset, supplementary L1B geometry/continuum subset, Met subset and
output path. If one L1B subset already contains both science and supplementary
variables, pass its path twice. The native reader needs `sounding_altitude` for
local gravity; assemble subsets made before 2026-12-23 again. The replay saves each fixed map, the input
SHA-256s and per-scene outcomes. The Python summary preserves both fit-pair
denominators and the absolute signed-injection errors.

## Fixed-pixel radiance replay with persistent spectroscopy

The five-window comparison in `imap-doas-setup/studies/longwave-sif` used identical vacuum-wavelength bounds on both instruments. Its `capped` window supplies the wider research fit. The pixel map stays fixed for each granule and footprint. The runs use measured ILS, native Doppler factors, a full-disk Toon 2024 spline, public ABSCO v5.2 O₂/H₂O and 0.125 pm integration. Each window fits an additive apparent SIF, a quadratic continuum, a detector shift and an O₂ multiplier with prior 1 ± 0.2. H₂O follows the Met profile.

The following median formal SIF uncertainties are percentage points of the fixed native L1B continuum radiance. The replay attempted 512 OCO-2 slots and all 1,376 slots in two strided OCO-3 granule subsets. The table selects solar zenith angles through 70° and matched convergence in every supported window. It contains 432 OCO-2 soundings and 360 and 682 OCO-3 soundings, respectively.

| Vacuum interval (nm) | OCO-2 58704a | OCO-3 30537a | OCO-3 30538a |
|---|---:|---:|---:|
| 769.55–770.38 heritage | 0.364 | 0.267 | 0.282 |
| 771.08–771.73 shared red | 0.525 | 0.382 | 0.410 |
| 771.08–772.30 | 0.520 | 0.347 | 0.372 |
| 771.08–772.48 | 0.520 | 0.342 | 0.367 |
| 772.00–772.30 isolated tail | No good pixels | 1.987 | 2.143 |

The shared red interval contained four resolved Fraunhofer minima in six scene/footprint examples covering different Doppler shifts. O₂ overlapped two of those minima. Keeping O₂ fixed shifted the median retrieved SIF on 118 paired OCO-2 cases by +0.096 percentage points in the shared interval and +2.495 in heritage. Changing from a quadratic to a linear continuum moved shared-red SIF by a median absolute 0.015 percentage points across the larger OCO-2 comparison.

Widening 771.08–771.73 nm to 771.08–772.30 nm reduced the median paired formal SIF uncertainty by 0.87% on OCO-2 (46,822 pairs) and 9.17% and 9.21% on OCO-3 (360 and 682 pairs). The corresponding median changes in apparent SIF were +0.005, −0.103 and −0.099 percentage points of the native continuum. Extending to 772.48 nm yielded only another 1.3% in formal precision on OCO-3. The 772.30 nm cutoff reaches the end of its directly measured preflight dispersion and ILS interval. Absolute SIF accuracy still requires independent validation. [OCO-3 spectral calibration, Table 2](https://doi.org/10.1029/2025EA004317)

## Integration spacing for the wider window

A paired replay used 16 soundings each on OCO-2 58704a and OCO-3 30537a and 30538a. Each case sampled four frames and footprints 1, 3, 6 and 8, with fixed detector IDs and the same saved solar and ABSCO tables. Every fit converged at all four spacings. The uncertainty below is the posterior SIF standard deviation at 0.0625 pm. The two native timing passes ran in opposite spacing order on three CPU workers and included source loading and product output.

| Grid spacing (pm) | OCO-2 wall time for 16 slots (s) | OCO-3 wall time for 16 slots (s), two tracks | Largest of the three p95 SIF differences from 0.0625 pm (σ) |
|---:|---:|---:|---:|
| 0.5 | 3.60 | 1.42 / 1.35 | 0.0280 |
| 0.25 | 3.63 | 1.55 / 1.56 | 0.0050 |
| 0.125 | 4.19 | 1.94 / 1.94 | 0.0010 |
| 0.0625 | 5.05 | 2.79 / 2.88 | Reference |

The 0.125 pm grid retained the same detector masks as the reference. Across the 48 soundings its largest absolute SIF difference was 0.00114 posterior standard deviations. The 0.25 pm setting also merits a larger orbit comparison before changing the common 0.125 pm recipe. Use the [native grid benchmark](../examples/oco2/native/grid_benchmark.jl) with the wider-window TOML to repeat the test.

## Along-track agreement of independent windows

Across all 53,616 native sounding slots in OCO-2 nadir granule 58704a, 46,823 heritage/shared-red pairs converged with solar zenith ≤70° and viewing zenith <85°. Their Pearson correlation was 0.910 in apparent SIF radiance and 0.271 after expressing each offset as a percentage of the native O₂-band continuum. Shared-red SIF was lower by a median 0.132 mW m⁻² sr⁻¹ nm⁻¹. Heritage and shared red use disjoint detectors.

On the 360 and 682 matched soundings from OCO-3 30537a and 30538a, sounding-level radiance correlations with heritage were 0.887 and 0.699 for shared red, 0.887 and 0.769 for 771.08–772.30 nm, and 0.344 and 0.059 for the isolated 772.00–772.30 nm fit. Averaging at least four matched footprints per frame raised the respective heritage/shared-red correlations to 0.972 and 0.922. These are signed apparent-SIF retrievals before empirical zero-level correction. Shared scene brightness contributes to the along-track agreement. Nested windows additionally share detector noise.

Among 30,608 matching OCO-2 soundings with successful IDP fits and good official fluorescence quality, the shared-red apparent SIF correlated with uncorrected IDP radiance at 0.768 (757 nm) and 0.822 (771 nm). Using the operational bias-corrected IDP values gave 0.516 and 0.010, respectively. The new red retrieval has its own brightness-dependent zero level to characterize. The raw agreement alone cannot validate its absolute fluorescence accuracy.

## Reproduction and decision tests

Run from the IMAP-DOAS.jl root. Supply the OCO-2 and OCO-3 L1Bs together (native grouped files or OPeNDAP subsets preserving the instrument headers), the Toon HDF5 spectrum, an O₂ cross-section CSV, and a water cross-section CSV. The CSVs have a one-line header, vacuum wavelength in nm in the first column and cross section in cm²/molecule in the last column. Each output row evaluates the same bounds on every supplied footprint. Sort by ascending `worst_sigma_per_unit_noise` to reproduce the shared ranking. Passing one granule reports its footprint statistics for those same bounds.

```sh
julia --project=. examples/oco2/screen_red_windows.jl "$OCO2_L1B" "$OCO3_L1B" \
    "$SOLAR/toon_2024_disk_integrated_o2a.h5" \
    "$O2/o2_fixed_p600_t270_cross_section.csv" \
    "$H2O/h2o_tropical_cross_sections_769p3_785p5.csv"
```

The OCO-2 native granule was `oco2_L1bScND_58704a_250715_B11213r_250811204620.h5` and the OCO-3 granule was `oco3_L1bScSC_30538a_240925_B11069_240926020955.h5`. The native O₂-band fields needed are `dispersion_coef_samp`, `bad_sample_list`, `ils_delta_lambda` and `ils_relative_response` under `InstrumentHeader`. The H₂O table includes all isotopologues present in the source HITRAN2020 line selection. [OCO-3 science granule](https://opendap.earthdata.nasa.gov/collections/C3272764389-GES_DISC/granules/OCO3_L1B_Science.11%3Aoco3_L1bScSC_30538a_240925_B11069_240926020955.h5.html)

1. **Repeat the screen under actual observing conditions.** Retain the measured test’s per-sounding Doppler factors, noise, and masks while replacing the fixed O₂ reference state with AtmosphericAbsorption.jl cross sections evaluated over layer profiles, humidity, pressure and slant paths spanning the sample. Record the wavelengths and ordering of useful Fraunhofer lines and blended features. Vary the blend thresholds, continuum, SIF shape and ILS within calibration uncertainty.
2. **Measure leakage into SIF.** Simulate zero and signed injected SIF. Perturb H₂O and O₂ separately and together. Compare gas-omission and mismodeled-gas SIF bias, uncertainty and coverage against the heritage window. Repeat the simulations with scattering, polarization and realistic surface spectra using the planned RT interface. Fit the same soundings in radiance and, as a controlled comparison, log radiance.
3. **Fit real spectra on held-out orbits for each instrument.** Include dark and bright barren/ocean controls, vegetated scenes, dry/humid regimes, viewing modes and footprints. Compare zero-SIF bias, uncertainty, residuals at individual lines, DOFS, precision, and sounding yield on matched samples. Use heterogeneous scenes to test spatial-edge flags and solar observations to check instrumental residuals. Establish the science error budget before promotion. Promote a common interval only when both instruments meet the science error budget. If either falls short, retain the shared heritage windows.
