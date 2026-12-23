# Four-window OCO-2 comparison on orbit 58704a

The comparison uses the full B11.2.05 L2IDP granule from collection
`Ops_B11213_r02` and the same orbit's L1B science granule. The L2IDP filename
ends in `58704a_250715_B11213r_250812020031.h5`. The reference file digest is
in [the orbit manifest](operational_58704a.toml). The full L2IDP contains the
per-detector measurements, model and uncertainty needed for this comparison.

```sh
python examples/oco2/legacy/compare_ratios.py L1B.h5 L2IDP.h5 comparison \
  --result four_window.nc
```

The scorer requires Python with NumPy, h5py (archive inputs) and netCDF4
(the product, written with `[product] spectra = "all"`). Matplotlib is used to export
the selected fit as PNG and PDF. The command writes a new comparison directory
with a per-sounding table, a summary, the representative plot and its detector
data. `--sounding ID` selects a specific two-band success. By default the
plot is chosen from common successes nearest the median residual RMS across
the two bands, with preference for instrument-clean soundings classified as
probably or very clear by IDP. Omitting `--result` audits the full archive and
writes its scalar reference fields for every sounding.

For selective reprocessing, repeat `--overlay RERUN.nc` once per footprint
and point `--result` at the frozen full result. The scorer checks that every
baseline sounding with a stalled fit is present exactly once, that each
rerun has the same measurements and science configuration, and that all four
detector masks match. It replaces each complete scoring record by sounding
ID. `--baseline-comparison DIR` reuses the checksum-verified baseline
scores and reads the new product rows plus the representative spectrum.
The output records the source of each replaced row, unchanged and replaced
sounding counts, and the footprint selections in its comparison manifest.

## Archived fields and orbit audit

The 53,616 unique L1B and IDP sounding IDs and archived sounding-quality bits
match exactly. The processing flag is per band, with `0` for success, `1` for
failure and `2` for skipped. There were 53,172 weak-band successes and 49,428
strong-band successes, with 49,427 joint successes. Both bands have 78 skipped
soundings. The sounding quality bitfield is nonzero for 373 scenes, including
eight of the jointly successful IDP retrievals. The four-window comparison
retains all attempted native scenes, including those which produced no fit or
failed in just one band. It records processing status, sounding and footprint
quality, fluorescence quality and cloud classification independently.

The CO₂ columns and their errors in `DOASCO2` are vertical densities in
molecules m⁻². `dry_air_column_apriori_idp` carries that same unit in the
file and has a median of 2.127 × 10²⁹ molecules m⁻². The dry-air unit in the
prose description of section 10.3 of the data guide is inconsistent with those
archived values. The ratio of the CO₂ column to this dry-air column, multiplied
by 10⁶, gives the apparent single-band CO₂ mole fraction in ppm. Comparisons
in ppm use the same archived dry-air prior for both column estimates. Native
column values are converted from molecules cm⁻² to molecules m⁻². [OCO-2 v11.2
Data User's Guide](https://docserver.gesdisc.eosdis.nasa.gov/public/project/OCO/OCO2_v11.2_OCO3_v10_L2_Data_Users_Guide_V3_RevB.pdf#page=61)

`DOASCloudScreen/co2_ratio_idp` and `DOASCloudScreen/h2o_ratio_idp` are the
weak/strong vertical column ratios. Among jointly successful CO₂ fits, there
are 49,216 usable archived CO₂ column pairs and stored ratios, and 46,482
positive archived H₂O ratios. Recomputing the CO₂ ratio from the stored
columns gives a median absolute difference of 1.53 × 10⁻⁵ and a maximum of
4.07 × 10⁻⁵ against the stored ratio. The L2IDP omits individual H₂O columns.
Of the archived positive H₂O ratios, 4,343 lack a positive ratio uncertainty.
The historical Python postprocessor reported a fractional uncertainty for the
lower weak-band H₂O subcolumn. The native product instead propagates both
columns' posterior errors. The 771 nm O₂ ratio uses the retrieved O₂ column
and that window's meteorological reference column.

The archived `tools/postProcessing_OCO2.py` decision tree reproduced all
53,616 of the official cloud classes when evaluated on the archived ratios
and processing flags. The outcome counts in order from −2 to 3 are 78, 4,123,
33,123, 9,613, 5,427 and 1,252. After processing-status checks, the tree assigns
`0` for O₂ below 0.9. For the remaining cases, a departure from one greater
than 0.02 in CO₂ or 0.5 in H₂O gives `1`, and a departure greater than 0.01 in
CO₂ or 0.2 in H₂O gives `2`. Both departures must be below the inner bounds
for class `3`. Numeric archive fills enter that historical arithmetic as
written. The comparison requires a finite positive archived value and
successful operands. A Julia ratio can be zero when its numerator is zero
and its denominator is finite and positive. There are 210 rows without a
positive CO₂ ratio and 2,937 without a positive H₂O ratio in archived class `0`.

The v11.2 full-physics sounding selection uses additional quality, geometry,
ABP and signal-to-noise requirements. Its ratio criteria for ordinary land and
Antarctica are [0.995, 1.035] for CO₂ and [0.85, 1.13] for H₂O. Ocean glint
uses [0.998, 1.020] and [0.90, 1.08]. Tropical forests use [0.985, 1.045] for
CO₂ only. Target observations use neither ratio test. [OCO-2 v11.2 Data User's
Guide](https://docserver.gesdisc.eosdis.nasa.gov/public/project/OCO/OCO2_v11.2_OCO3_v10_L2_Data_Users_Guide_V3_RevB.pdf#page=61)
[Taylor et al., Table 9](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2026EA005360)

## Detector comparison

Each of the 13,116,810 archived weak-band measurements matches its L1B radiance
exactly in one-based detector channels 210–454. All 15,151,254 archived strong-band
measurements match channels 100–382, including 50,703 signed negative radiances.
The archived uncertainty for a bad sample is fixed at 2.45 × 10²¹ or 1.25 × 10²¹
photons s⁻¹ m⁻² sr⁻¹ µm⁻¹ for weak or strong, respectively. Those values agree
exactly with the L1B bad-sample flags wherever the archived fit spectra are
available. Status flags remain authoritative even when a failure has archived
spectra.

On each paired successful band, the scorer intersects the native fit mask
with the valid nominal-noise IDP detectors. Both residuals use the same
archived measured radiance and per-detector IDP 1σ uncertainty. The paired
χ² per sample is the mean squared standardized residual over those common
detectors. The native and IDP reduced χ² values are also reported separately
as stored. Fit masks and denominator conventions can differ. The comparison
reports the common and source-only nominal detectors, plus the corresponding
counts over the full fit masks including downweighted detectors.

The native stored χ² uses the fit's weighted residual sum divided by
the number of fitted detectors minus the trace of the averaging kernel.
The archived C++ writer uses an N−1 denominator for the last whitened
spectral residual. Using all stored detectors with their archived uncertainties,
including downweighted bad samples, the recomputed `RSS/(N−1)` is within 1%
of the stored reduced χ² for all 6,679 IDP probably or very clear soundings in
both bands. For those same soundings the median fractional differences are
−0.0452% weak and +0.00056% strong. The statistics differ in the dim strong-band
tail. Across the full orbit, the 1% agreement holds for 52,971 of 53,172 weak
successes and 38,084 of 49,428 strong successes. The common-detector comparison
uses `RSS/N` on the shared mask so two archived solver conventions do not enter
the paired metric.

## Refined-grid full orbit

The Float64 CPU run preserves all 53,616 sounding IDs. It uses 0.125 pm
fine sampling at 757 and 771 nm and 0.5 pm in the two CO₂ windows, with
the same fixed B11.2 detectors, signed gas measurements, archived
atmospheric integration and CO₂ prior, Kasten–Young air masses and
direct Toon solar spectrum as the coarse control. Across-grid comparisons
use the 2 pm result after the selective solver retry below. Of 52,992 ready
soundings, 52,987 converge at 757 nm, 52,976 at 771 nm, 47,064 in the
weak CO₂ band and 52,558 in the strong band. The other records retain
373 L1 quality, 173 meteorology and 78 solar-zenith exclusions.

| Full-orbit comparison | Weak CO₂ | Strong CO₂ |
| --- | ---: | ---: |
| Paired successful native and IDP spectra | 47,063 | 48,895 |
| Total nominal channels on the shared mask | 11,223,950 | 13,794,581 |
| Median shared nominal channels per spectrum | 240 | 283 |
| Median common-channel RMS, native / IDP (σ) | 1.779 / 1.777 | 1.814 / 1.893 |
| Median common-channel χ² per sample, native / IDP | 3.164 / 3.157 | 3.289 / 3.582 |
| Median reported reduced χ², native / IDP | 3.263 / 3.087 | 3.388 / 3.439 |
| Fitted CO₂ pairs with valid archived dry air | 47,063 | 48,730 |
| Median fitted CO₂ difference using archived dry air (ppm) | −0.869 | +0.114 |

Every nominal channel in these pairs appears in both products. The archive
also retains 306,485 weak and 42,704 strong downweighted channels outside
this common mask. The common-channel comparison uses the same archived
calibrated measurements and nominal IDP noise for both model spectra and
divides by the shared channel count. The reported reduced χ² values retain
each product's own fit weights and denominator. The representative clear result
`2025071511204876` includes fitted spectra and standardized residuals
with the ±1σ band.

| Full-orbit ratio | Paired soundings | Median native − IDP | 95th percentile absolute difference |
| --- | ---: | ---: | ---: |
| Weak / strong CO₂ | 46,204 | −0.00272 | 0.04039 |
| Weak / strong H₂O | 44,967 | −0.00631 | 0.39508 |
| 771 nm O₂ | 52,969 | +0.00537 | 0.01020 |

The native run gives 46,918 usable CO₂ ratios, 46,913 H₂O ratios and
52,976 O₂ ratios on its own success criteria. Five zero or invalid
H₂O column operands have a separate `invalid_column` status. Among
6,658 clean, probably or very clear IDP scenes in both native runs,
the 771 nm ratio increases from −0.01355 to +0.00987 against IDP at
the median. All eight footprints give +0.00977 to +0.01003 after
refinement on their matched soundings. In particular, footprints 6–8
change from −0.06801, −0.06882 and −0.06944 to +0.00977, +0.01003
and +0.00993. Their sample counts are 829, 805 and 919.

The same 6,658 clear gas pairs give refined fitted CO₂ differences of
−3.034 ppm weak and +0.534 ppm strong, compared with −3.820 and
+0.235 ppm on the 2 pm grid. The weak difference is −3.152 ppm on
land (6,188 pairs), +0.379 ppm on water (337) and −0.419 ppm on mixed
surfaces (133). Reference CO₂ and the dry-air columns agree at the
95th absolute percentile to 0.000162 ppm and 5.56 × 10⁻⁷ relative.
The residual clear-land weak-band difference persists with those
verified reference columns. Among the clean clear pairs the largest
absolute CO₂ ratio difference is +0.01348 for `2025071510584304`.
At 82.2° solar zenith over water, 1.02715 native versus 1.01367 IDP
moves this sounding from probably clear to probably cloudy despite
similar residual RMS in both fits. At the cloudy extreme, an IDP
ratio of 737.23 for `2025071510585073` comes from an archived strong
column of 6.89 × 10²² molecules m⁻². Both products assign that sounding
class 0.

Of 46,219 soundings with cloud classes 0–3 in both products, 88.17%
agree exactly and 96.98% agree after combining 0–1 as cloudy and 2–3
as clear. The most frequent class difference remains the 3,896 IDP
class 2 cases assigned native class 3. On a fixed cohort of 45,393
soundings with usable ratios in both grids and valid classes for both
grids and IDP, 2,621 native classes change. Of these, 1,348 cross
the 0.9 O₂ boundary and 1,273 change under the gas-ratio rules.
Exact IDP agreement increases from 38,103 to 39,928 in this cohort
and binary agreement from 43,375 to 43,999.

| Surface | Attempted soundings | Refined native counts by class¹ | Pairs with classes 0–3 | Exact / binary agreement |
| --- | ---: | --- | ---: | ---: |
| Land | 26,358 | 173 / 0 / 3,835 / 7,412 / 7,523 / 2,342 / 5,073 | 21,702 | 75.88% / 94.31% |
| Water | 25,498 | 8 / 78 / 2,007 / 22,612 / 339 / 390 / 64 | 23,377 | 99.25% / 99.45% |
| Mixed | 1,395 | 0 / 0 / 247 / 404 / 596 / 100 / 48 | 1,140 | 95.18% / 97.28% |
| Surface unavailable | 365 | 365 / 0 / 0 / 0 / 0 / 0 / 0 | 0 | |

¹ Class order is −127 (unavailable), −2 (solar zenith excluded),
−1 (fit failed), 0 (low O₂ ratio), 1 (probably cloudy), 2 (probably clear)
and 3 (very clear).

### Optimized CPU replay

The compact CPU convolution replay has the same physical input digests,
53,616 ordered sounding IDs, measurements and detector masks as the
refined reference. Fit and ratio statuses, SIF usability, cloud classes
and the zero-variance posterior support match on every sounding.
The largest modeled spectral RMS difference is 0.000107 detector
standard deviations. The largest state difference is 0.000788
posterior standard deviations. Maximum absolute CO₂, H₂O and O₂
ratio differences are 1.36 × 10⁻⁸, 1.08 × 10⁻⁷ and 1.41 × 10⁻⁶,
respectively. The paired uncertainty counts follow the qualifying
fits or products for each reported quantity.

## 2 pm control orbit with archived atmosphere and signed detectors

The baseline native run keeps all 53,616 sounding IDs and uses B11.2 detector
intervals, signed gas-band radiances, Kasten–Young air masses, the archived
pressure and dry-air integration, the archived pressure-table CO₂ prior, and a
2 pm fine grid for all four fits.
Of 52,992 scenes ready to fit, 52,136 converged at 757 nm, 52,969 at 771 nm,
45,940 in the weak CO₂ band and 50,790 in the strong band. The native gas
ratios are available on 45,081 scenes and the O₂ ratio on 52,969. There are
373 L1 quality exclusions, 173 invalid meteorology scenes and 78 solar-zenith
exclusions.

| Baseline comparison | Weak CO₂ | Strong CO₂ |
| --- | ---: | ---: |
| Paired successful spectra | 45,940 | 47,770 |
| Common nominal detectors across the pairs | 10,956,109 | 13,477,152 |
| Median common nominal detectors per spectrum | 239 | 283 |
| Median residual RMS, native / IDP (σ) | 1.781 / 1.786 | 1.808 / 1.886 |
| Median common-detector χ² per sample, native / IDP | 3.173 / 3.191 | 3.268 / 3.556 |
| Median reported reduced χ², native / IDP | 3.272 / 3.120 | 3.367 / 3.431 |
| Fitted CO₂ column pairs with valid archived dry air | 45,940 | 47,630 |
| Median fitted CO₂ difference using archived dry air (ppm) | −1.946 | −0.113 |

There are zero native-only or IDP-only nominal detectors among the paired
spectra. The archive keeps another 299,191 weak and 41,758 strong downweighted
fit detectors outside this shared mask. The representative two-band spectrum
is sounding `2025071511204876`. Its plot and per-detector export include the
observed radiance and the standardized residuals with the ±1σ band.

| Baseline ratio | Paired soundings | Median native − IDP | 95th percentile absolute difference |
| --- | ---: | ---: | ---: |
| Weak / strong CO₂ | 44,625 | −0.00502 | 0.02809 |
| Weak / strong H₂O | 43,655 | −0.00685 | 0.29272 |
| 771 nm O₂ | 52,960 | −0.01642 | 0.06682 |

For 6,658 matched probably or very clear IDP scenes, the fitted CO₂ medians
are −3.820 ppm weak and +0.235 ppm strong. The median weak-band difference
is −3.908 ppm on land (6,188 scenes), −0.840 ppm over water (337) and
−1.592 ppm over mixed scenes (133). It is negative at all eight footprints,
with medians between −5.079 and −3.415 ppm. The reference CO₂ and dry
columns agree to 0.000162 ppm and 5.56 × 10⁻⁷ relative at the 95th percentile
of absolute difference. The greatest clear, instrument-clean CO₂ ratio
difference is −0.01638 for `2025071511211403` (0.99442 native, 1.01080 IDP).
Both fits produce residuals of similar size in each band. The weak column is
1.30 × 10²⁴ molecules m⁻² lower and the strong column is 8.33 × 10²² molecules
m⁻² higher. The strongest clear O₂ ratio difference is −0.07760 for
`2025071511235778` (0.94926 native, 1.02686 IDP). Among cloudy soundings, a
much larger archived CO₂ ratio of 317.50 for `2025071510584008` comes from an
archived strong column of 1.75 × 10²³ molecules m⁻². Both versions give that
scene cloud class 0.

The 2 pm 771 nm quadrature also introduces a footprint discontinuity. In the
same clear CO₂ pairs, the median O₂ ratio difference is −0.0054 to −0.0066
on footprints 1–5 and −0.0680 to −0.0694 on footprints 6–8. A check on 100
frames with all eight footprints clear verified the same 54 detectors in each
IDP and native spectrum (780–833). Differences in measured radiance are
consistent with the IDP log radiance's storage precision. The ratio between
the native O₂ reference and the archived dry-air reference is 0.2095 across
all footprints. In a controlled 512-sounding replay with the same instrument,
atmosphere and direct Toon solar model, changing 771 nm grid resolution from
2 pm to 0.25 pm removes the discontinuity. The eight native-minus-IDP footprint
medians then range from +0.0085 to +0.0094. The full-orbit scores here retain
the 2 pm baseline and measure its footprint effect. Further refinement to
0.125 pm gives O₂ ratio differences of 0.000390 at the 95th percentile and
0.000872 at most against 0.0625 pm across 487 pairs. Those two fine grids
produce identical cloud categories for all 512 soundings. The 2 pm grid has
14 additional crossings of the 0.9 O₂ threshold relative to 0.0625 pm.

The baseline agrees exactly on 83.67% of the 44,606 pairs with cloud classes
0–3 in both products. Combining 0–1 as cloudy and 2–3 as clear yields 95.48%
agreement on the same denominator. The most frequent categorical difference
is 4,444 IDP class 2 soundings assigned native class 3.

| Surface | Soundings | Baseline native counts by class¹ | IDP counts by class¹ | Pairs with classes 0–3 | Exact / binary agreement |
| --- | ---: | --- | --- | ---: | ---: |
| Land | 26,358 | 173 / 0 / 4,464 / 7,617 / 6,253 / 2,111 / 5,740 | 0 / 0 / 3,390 / 8,058 / 8,701 / 5,044 / 1,165 | 21,286 | 68.37% / 92.01% |
| Water | 25,498 | 8 / 78 / 3,184 / 21,859 / 191 / 118 / 60 | 0 / 78 / 193 / 24,573 / 317 / 288 / 49 | 22,214 | 98.37% / 98.88% |
| Mixed | 1,395 | 0 / 0 / 281 / 519 / 449 / 94 / 52 | 0 / 0 / 175 / 492 / 595 / 95 / 38 | 1,106 | 82.64% / 93.94% |
| Surface unavailable | 365 | 365 / 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 365 / 0 / 0 / 0 / 0 | 0 | |

¹ Class order is −127 (unavailable), −2 (solar zenith excluded), −1 (fit
failed), 0 (low O₂ ratio), 1 (probably cloudy), 2 (probably clear) and 3
(very clear).

### Selective solver retry on the 2 pm baseline

The retry reran all four windows on the 8,536 soundings with at least one
`no_descent` result. The eight footprint files contain 1,082, 1,145, 1,031,
1,039, 1,066, 1,058, 1,090 and 1,025 soundings. The comparison replaces the
complete record for each of those IDs and retains the other 45,080 baseline
records exactly. The retry adds 788 converged fits at 757 nm, 710 weak-band
and 1,562 strong-band fits. At 771 nm, the convergence count stays at 52,969.
The combined run has 46,400 usable CO₂ ratios, 46,398 H₂O ratios and 46,382
classified scenes. Two H₂O ratios have zero refitted strong-band denominators
and both scenes meet the low-O₂ class 0 rule. All previously available ratios
have the same values.

| Comparison after the 2 pm retry | Weak CO₂ | Strong CO₂ |
| --- | ---: | ---: |
| Paired successful spectra | 46,650 | 48,670 |
| Common nominal detectors across the pairs | 11,125,508 | 13,731,067 |
| Median residual RMS, native / IDP (σ) | 1.780 / 1.782 | 1.821 / 1.903 |
| Median common-detector χ² per sample, native / IDP | 3.167 / 3.175 | 3.316 / 3.621 |
| Median reported reduced χ², native / IDP | 3.266 / 3.104 | 3.417 / 3.487 |
| Fitted CO₂ column pairs with valid archived dry air | 46,650 | 48,497 |
| Median fitted CO₂ difference using archived dry air (ppm) | −1.900 | −0.109 |

The mask intersection excludes another 303,742 weak and 42,543 strong
detectors that IDP downweights. The new paired successes have median residuals
of 1.419σ native and 1.266σ IDP on 710 weak spectra, and 2.235σ native and
6.819σ IDP on 900 strong spectra. The clear CO₂ bias is unchanged. Median
ratio differences after the retry are −0.00511 for CO₂ (45,784 pairs),
−0.00685 for H₂O (44,590), and −0.01642 for O₂ (52,960). The 95th percentiles
of their absolute differences are 0.03566, 0.38242 and 0.06682, respectively.

Of 45,781 pairs with classes 0–3 in both products, 84.08% agree exactly and
95.59% agree on clear versus cloudy. The IDP surface class counts are the same
as in the baseline table.

| Surface | Native counts by class¹ after retry | Pairs with classes 0–3 | Exact / binary agreement |
| --- | --- | ---: | ---: |
| Land | 173 / 0 / 3,898 / 8,132 / 6,304 / 2,111 / 5,740 | 21,719 | 68.99% / 92.17% |
| Water | 8 / 78 / 2,463 / 22,577 / 193 / 119 / 60 | 22,928 | 98.42% / 98.91% |
| Mixed | 0 / 0 / 249 / 549 / 451 / 94 / 52 | 1,134 | 83.07% / 94.09% |
| Surface unavailable | 365 / 0 / 0 / 0 / 0 / 0 / 0 | 0 | |

### Refined-grid comparison on 512 soundings

The controlled CPU replay uses 0.125 pm for the two O₂ windows and 0.5 pm for
the two CO₂ windows. On 445 weak and 455 strong paired spectra, the median
native / IDP RMS is 1.779σ / 1.809σ and 1.837σ / 1.971σ, respectively. The
median shared-detector χ² per sample is 3.165 / 3.273 weak and 3.376 / 3.884
strong. Median reported reduced χ² is 3.263 / 3.151 weak and 3.481 / 3.677
strong. Median ratio differences are −0.00337 CO₂ (431 pairs), −0.00601 H₂O
(415) and +0.00606 O₂ (487). The cloud category agrees exactly for 87.01% of
431 jointly classified soundings and on clear versus cloudy for 95.59%.

The coarse and refined runs have identical detector hashes on common
successes. On the same 62 IDP probably or very clear soundings, median fitted
CO₂ changes from −4.038 ppm to −3.264 ppm weak and from +0.201 ppm to
+0.546 ppm strong, using the archived dry column for both estimates. Across
the eight footprints the clear O₂ ratio difference ranges from +0.00977 to
+0.01014 with the refined grid. The paired median increase is +0.0157 to
+0.0174 on footprints 1–5 and +0.0781 to +0.0819 on footprints 6–8.

Among 418 soundings with all three ratios in both native runs and a valid
category in all three products, 28 native categories change with finer
sampling. Fourteen cross the 0.9 O₂ threshold and fourteen change under
the gas-ratio rules.
Exact IDP agreement increases from 339 to 362 on this fixed set.

### Solar coordinate and Float32 precision

A separate precision comparison used 128 soundings from 16 frames of
58704a, with the fine model grids, fixed detector intervals and the same
direct Toon spectrum. All 118 ready 771 nm fits converged in each run.
The trial held the common detector shift and fixed Doppler inputs to the
same definitions and replaced the fitted solar wavelength multiplier
with a residual solar recession velocity in m/s. Its physical multiplier
is `c/(c+v)`. The comparison transforms the fitted velocity covariance
with the derivative `−c/(c+v)²`.

| 95th-percentile difference from Float64 wavelength-scale reference | Float32 wavelength scale | Float32 residual velocity |
| --- | ---: | ---: |
| 771 nm modeled spectral RMS in detector noise units | 0.04998 | 0.000587 |
| Solar wavelength scale in posterior standard deviations | 0.2266 | 0.00241 |
| Relative difference in posterior solar-scale standard deviation | 0.000464 | 0.0000957 |
| Absolute O₂ ratio difference | 0.0002033 | 0.0000289 |

In Float64, changing coordinates gives a 95th-percentile modeled RMS
difference of 1.84 × 10⁻⁹ detector standard deviations. Within either
precision, the gas-window and 757 nm fit products and the cloud categories
are bitwise identical across the two solar coordinates. Eight soundings
lose a classification in both Float32 runs when a weak or strong gas fit
stalls at an active bound. The affected terminal gas spectra differ by
0.00044–0.00181 detector standard deviations RMS from their converged
Float64 counterparts. The Float32 products keep the failure status.

Repeating the 118 fitted pairs with identical tabulated Toon wavelength
knots in all trials gives 95th-percentile modeled RMS differences of
0.04992σ with the Float32 multiplier and 0.000934σ with the Float32
velocity. The corresponding posterior-standardized scale differences
are 0.2255 and 0.00360.

## Early secant geometry control

The CPU check selected 256 approximately uniformly spaced frames including
both orbit endpoints and all eight footprints. Julia returned 1,817 converged
weak fits and 1,738 converged strong fits. Both gas ratios were usable on 1,694
of the 2,048 scenes. Eight scenes seen by Julia were skipped by IDP at solar
zenith above 85°. Julia retained 28 no-fit scenes in the comparison table.

| Common detectors | Weak band | Strong band |
| --- | ---: | ---: |
| Paired successful fits | 1,809 | 1,715 |
| Median channels per fit | 239 | 282 |
| Julia / IDP median residual RMS (σ) | 1.803 / 1.766 | 1.749 / 1.771 |
| Julia / IDP median χ² per sample | 3.251 / 3.118 | 3.057 / 3.137 |
| Julia / IDP residual RMS (σ), 95th percentile | 4.976 / 3.211 | 6.945 / 17.515 |
| Julia / IDP median residual RMS on 257 IDP clear fits (σ) | 3.012 / 2.978 | 3.435 / 3.576 |

The native and IDP nominal-noise masks agree exactly in every paired weak fit.
The median number of IDP-only nominal channels is zero in the strong band.
Its 95th percentile is five detectors. Native excludes the signed negative
radiances that can occur in dim strong-band scenes.

| Native minus IDP | All paired median | IDP clear median |
| --- | ---: | ---: |
| CO₂ ratio | −0.00541 (1,673) | −0.01014 (257) |
| H₂O ratio | −0.00672 (1,645) | −0.00902 (257) |
| 771 nm O₂ ratio | −0.01744 (2,012) | −0.01063 (257) |

Among 1,678 scenes with both cloud classifications in `0`–`3`, 83.7% agree
exactly and 94.9% agree on cloudy (0–1) or clear (2–3). Among 257 scenes
classified clear by IDP with valid Julia cloud classes, the same rates are
32.3% and 95.7% respectively. A large share of the apparent good category
agreement across the orbit comes from the common cloudy scenes.

### Clear weak-band column difference

Using the same IDP dry-air column for both products, the median estimate is
−3.953 ppm weak and +0.145 ppm strong for the 257 clear paired soundings. Using
each product's own dry air gives −1.734 ppm weak and +2.348 ppm strong. The
per-sounding dry-air normalization contribution has a median near −2.14 ppm
in both bands. The prescribed CO₂ mole fraction is 379.01358 ppm in this
Julia run and the median difference from the IDP CO₂ prior is +0.009 ppm.

The weak common-dry median is −4.036 ppm over 235 clear land soundings,
−1.024 ppm over 14 ocean soundings and −1.215 ppm over 8 mixed soundings.
Across the eight footprints the weak common-dry medians range from −5.188 ppm
(footprint 3) to −3.551 ppm (footprint 6). With each product's dry air they range
from −3.101 to −1.414 ppm for those footprints. The dry-air contribution stays
between −2.159 and −2.110 ppm across footprints.

For the full set of 6,679 IDP clear soundings with usable meteorology, modern
native dry air was lower by 0.514% at the median. That calculation used
standard gravity; the native atmosphere has since used local gravity at each
layer's height, which raises a sea-level column by 0.50% at the equator and
0.24% at 45° ([hydrostatic_layers.jl](../../../src/model/hydrostatic_layers.jl)).
For the historical integral,
we evaluated the original hypsometric thickness on recursively reconstructed
pressure interfaces, using virtual temperature and local gravity that
changes with latitude and geometric layer height. With the same matched
Met file and the arithmetic mean of the three band-specific surface
pressures, the historical integration matches the IDP dry amount to a
median absolute relative difference of 1.70 × 10⁻⁷ and a 95th percentile
of 5.22 × 10⁻⁷ across the orbit. Using the weak-band surface pressure alone
gives a 95th-percentile difference of 3.17 × 10⁻⁴. Changing only the pressure
interfaces in the modern hydrostatic mass calculation changes dry air by
+0.0010% at the median for clear soundings. The two thin signed layer spans
near the top of the GEOS 72-level grid follow from the archived interface
recursion. The residual spectral retrieval difference remains after
accounting for dry-air normalization.

The L1B and IDP solar and viewing zenith arrays are identical. Replacing the
plane-parallel secant paths with the archived Kasten–Young formula lowers the
median total air mass by approximately 0.036% among the same clear soundings.
This would change the fitted column by about +0.15 ppm at fixed slant amount.
The corresponding median and 95th percentile total-air-mass differences
across valid Met rows are 0.059% and 2.055%. Air mass has a larger effect near
the high solar-zenith end of the orbit.

### Kasten–Young geometry control

Both native runs used the same 64 evenly spaced frames, eight footprints and
modern meteorological integration. The archive's `0 < SZA < 85°` rule
identifies all 78 official IDP skips across the orbit. The Kasten–Young run
reproduced the eight skips within this 512-sounding sample. The median
column changes relative to secant geometry in the 62 IDP clear paired
fits were +0.135 ppm weak and +0.144 ppm strong, using the common IDP dry
column. The corresponding median RMS changes were +0.0013σ and +0.0001σ.
For paired soundings at SZA ≥ 70°, the median column changes were +2.95 ppm
weak (56 soundings) and +2.49 ppm strong (53 soundings). The clear sample's
median changes in CO₂, H₂O and O₂ ratios were −0.0000220, −0.00000617 and
+0.000368 respectively.

### Controlled atmosphere and CO₂ profile comparisons

With Kasten–Young geometry and the updated bounded solver held fixed, the
archived atmosphere integration changes clear fitted columns by +0.268 ppm
weak and +0.103 ppm strong at the median, using the shared IDP dry air. The
native-minus-IDP VCD bias shifts from −3.977 to −3.707 ppm weak and from
+0.335 to +0.446 ppm strong. The weak and strong median paired RMS changes
are −0.0254σ and −0.0020σ. Native dry air now agrees with IDP to 4.02 × 10⁻⁷
at the 95th percentile in relative absolute difference for the 62 clear
pairs. These refits show that the unadjusted dry-air normalization accounts
for much of the difference when reporting each retrieval in ppm, while
the retrieved weak-band vertical amount responds modestly to the updated
atmosphere.

The archived `usstandar_co2_new.dat` profile is about 370 ppm through much
of the stratosphere and reaches 380 ppm below about 227 hPa. The source selects the
last pressure node at or below each layer's full-level pressure. Combining
that profile with the reproduced dry-air integration gives the official
weak-band CO₂ prior column to within 0.000142 ppm at the 95th percentile
of absolute difference. A flat 379.01358 ppm prior matches the archive's
mean level closely, while redistributing CO₂ vertically. Linear interpolation
of the table raises the median predicted prior by 0.134 ppm. A staged run
can use the pinned file and lower-node sampling with `four_window_stage.jl
--archive-root IMAP_DOAS_TRUNK`.

An isolated native refit used the flat and pressure-table CO₂ priors with
the same archived atmosphere, Kasten–Young air mass, bounded solver and
detector policy. The two runs retained the same 62 IDP clear pairs. The
pressure table reproduces the archived reference CO₂ to 0.000136 ppm at the
95th percentile of absolute difference. Fitted CO₂ changes by −0.328 ppm
weak and −0.244 ppm strong at the median. The resulting median fitted biases
are −4.038 ppm weak and +0.201 ppm strong. Common RMS changes by +0.0114σ
weak and +0.00066σ strong. CO₂ and H₂O ratios change by −0.00019 each and
the O₂ ratios are identical. A weak-band fitted difference persists with
the verified dry-air and reference CO₂ columns.

## Early archived-physics comparison on 512 soundings

The final configured CPU run uses the operational detector intervals, archived
Kasten–Young geometry and atmosphere, signed gas-band radiances, and the
pinned CO₂ pressure table. Its 512 soundings have the same selection as the
controls above. There are 429 paired weak-band successes and 440 paired
strong-band successes. The weak median common-detector RMS is 1.806σ native
and 1.821σ IDP. The strong median is 1.844σ native and 1.997σ IDP. The median
paired χ² per sample is 3.261 versus 3.316 weak and 3.400 versus 3.989 strong.
Each pair has zero native-only samples when the masks include archived
finite downweights. The median IDP-only counts across the weak and strong
pairs are 6 and 0.5, respectively. The two central strong-band counts are 0 and 1.
Julia masks detectors that the archive gives 10M noise.

Among available ratio pairs, native minus IDP medians are −0.00573 for CO₂
(409 soundings), −0.00675 for H₂O (397) and −0.01708 for O₂ (486). Of 408
soundings with both cloud classes between 0 and 3, 80.6% agree exactly and
93.6% agree on clear versus cloudy. The clear/cloudy agreement is 98.4% for
the 62 jointly classified scenes that IDP marks probably or very clear.
The native file preserves all 512 sounding IDs. It labels the eight SZA
exclusions as −2 and the 15 L1-quality exclusions and two invalid Met scenes
as −127. The 512-sounding preprocessed comparison can be repeated with the
same evenly spaced frames and all footprints.

Retrying stalled fits from their latest linearization recovered 9 additional
weak-band and 14 strong-band solutions on the same 512 soundings. It also
recovered 8 fits at 757 nm and added 17 native gas ratios and cloud
classifications. RMS and ratio values for pairs that already converged
were identical. The 9 recovered weak-band fits and 11 recovered strong-band
fits with official IDP success had paired median native/IDP RMS of
1.070σ/1.059σ and 1.883σ/4.392σ respectively. With the recovered fits included,
paired median common-detector RMS is 1.783σ/1.812σ weak and 1.852σ/2.010σ
strong. The signed-detector controls and the retry results use the same
IDs and archived pressure, geometry and gas-profile inputs.

Adding `--archive-pixels` to staging instead selects the detector intervals
from the older C++ recipe. In a four-sounding replay it retained 152 common
weak-band detectors per fit versus 241 with the B11.2 sampling. Both
recipes retained the same 280 nominal common strong-band detectors.
The weak/strong CO₂ ratio changed by −0.0020 to −0.0031 across those four
soundings.
