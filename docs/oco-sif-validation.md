# OCO-2 SIF, fire potassium and detector weighting

## Paired SIF replay

We replayed 117 OCO-2 footprint-4 soundings in four nadir orbits (50142a, 56244a, 57394a, 58704a). The 39 [surface-sample anchors](../examples/oco2/native/trace_gas/surface_sample.csv) span land-cover classes. Each anchor begins a three-frame block. Each window had 39 shift-prior resets and 78 carried priors. The product names 757 and 771 nm are window labels. The windows lie near 758.7 and 769.95 nm ([known limits](src/limits.md#The-labels-757-and-771-nm)). All soundings used one-based detector pixels 38–89 and 780–833, respectively.

The first window fits apparent SIF, a cubic continuum, wavelength shift and log H₂O slant-column scaling with GGG2020 atm.161 spectroscopy. The second uses a quadratic continuum, SIF, shift and reflecting pressure with dry O₂ from ABSCO 5.2. Both fit radiance. Solar and telluric Doppler shifts are distinct. The preparation pads the tabulated spectra for the measured ILS and the full ±5 pm shift range.

| Metric across 117 paired soundings | 757 nm | 771 nm |
|---|---:|---:|
| Converged IMAP fits / IDP success flags | 117 / 117 | 117 / 117 |
| Median reported reduced χ², IMAP / IDP | 1.120 / 1.250 | 1.100 / 1.040 |
| Pooled RMS using the same archived measurement and log-radiance noise, IMAP / IDP | 1.003 / 1.113 | 0.998 / 1.015 |
| Soundings with lower common RMS for IMAP | 106 | 75 |
| Median paired raw SIF difference, IMAP minus IDP (mW m⁻² sr⁻¹ nm⁻¹) | +0.293 | +0.258 |

The operational IDP residuals reproduce its archived reduced χ² with denominators of approximately 51 and 53. IMAP uses the number of fitted pixels minus the averaging-kernel trace. The common RMS compares the same calibrated pixels without this denominator difference. The original mechanistic Julia code is a separate reference. The corrected mechanistic reference matched all fitted models within 3 × 10⁻¹⁰ noise units RMS. The archived SIF comparison precedes zero-level and Raman product corrections.

Across the three 757 nm water models, all 351 fits converged. Omitting water raised median reduced χ² by 0.0557 and median window-center relative SIF by 0.0058 percentage points. Holding water fixed at the Met column raised median reduced χ² by 0.00087. The median fitted log-water averaging-kernel diagonal was 0.685. All SIF shifts on omission were below one fitted formal SIF uncertainty in this sample.

On a Xeon Platinum 8462Y+ with one Julia and BLAS thread, the 234 ordered fits took 2.95 s on CPU and 1.54 s on one NVIDIA L40S in Float64. Those are medians of three warm solve timings summed across the four orbits. The public prepared-HDF5-to-result pass took 5.15 and 3.77 s respectively, including serialization. Raw granule reading and physical input generation are outside those timings. The older mechanistic Julia solver took median 9.2 and 8.3 ms per fitted window, excluding the first fit of each orbit and window. Archived operational IDP results supply quality diagnostics but no elapsed time on this hardware.

## Fire products

The [Washington example](../examples/oco2/fire_case.toml) applies an external fire classification to three soundings. The science recipe activates the K I D1 line and restores otherwise usable protected pixels for those fires. It suppresses and flags both SIF products. Frame 135 and the nearby background frame 139 reproduce the geographical footprints and spectral shape of Figure 4. Four Aqua MODIS hotspot centers fell inside frame 135 and none inside frame 139. [Julstrom et al.](https://doi.org/10.1016/j.rse.2026.115542)

With the [spectral detection recipe](../examples/oco2/potassium_detection.toml), a blind run recovered all three catalogued fire soundings, suppressed SIF in both windows and left the three nearby background soundings eligible for SIF. Fitted line products were unchanged when the fire IDs were supplied. The source Gaussian FWHM was held at 4 pm. Errors below are joint-fit posterior standard deviations.

| OCO-2 frame | Screen area / σ | Integrated D1 radiance (mW m⁻² sr⁻¹) | Intrinsic D1 FWHM (pm) | Reduced χ² |
|---|---:|---:|---:|---:|
| 134 | 22.9 | 0.290 ± 0.014 | 81.9 ± 4.8 | 1.54 |
| 135 | 73.5 | 0.732 ± 0.011 | 75.6 ± 1.4 | 3.26 |
| 136 | 9.6 | 0.121 ± 0.011 | 59.8 ± 7.6 | 1.20 |

A separate run read the raw orbit 32905a L1B and Met without a fire table. Using the measured ILS, Toon solar spectrum and HITRAN O₂, it recovered 0.731 mW m⁻² sr⁻¹ and 75.59 pm for frame 135. Frame 139 remained eligible for SIF. The table above uses the prepared ABSCO-based replay.

The 117 surface-replay soundings produced zero candidates at the example threshold of 3.0 (largest score 2.20). Three independent spike controls, one over ocean and two over land, produced `spike_ambiguous`. All six adjacent soundings gave `not_detected`. This tests the OCO-2 footprint-4 recipe. Population-level sensitivity and false-alarm rates remain unmeasured.

For the 30-sounding surface subset from orbit 50142a, the two-window retrieval including all four D1 screening fits took 91 ms per sounding on one CPU thread and 53 ms on an NVIDIA L40S. For the six Washington soundings, half of which qualified for a free-width fit, the times were 107 and 65 ms per sounding. These are median warm solve times over three repetitions in Float64, starting with prepared spectra and excluding file I/O.

In the earlier fixed-width study with 2 pm Gaussian and 15 pm Lorentz HWHM, the K-only fit at frame 135 yielded 0.4230 ± 0.0027 mW m⁻² sr⁻¹ with reduced χ² 38.17. That uncertainty is conditional on the chosen profile and continuum. With Lorentz HWHM of 30 and 45 pm the areas rose to 0.625 and 0.837 and reduced χ² fell to 5.99 and 4.97. A free broadband emission term at 15 pm gave SIF–K posterior correlation −0.975 and an apparent broadband radiance of −15.62 mW m⁻² sr⁻¹ nm⁻¹. A controlled injection of smooth 1000 K surface emission at +1 mW m⁻² sr⁻¹ nm⁻¹ shifted K-only area by +0.0247 mW m⁻² sr⁻¹. Width and broadband source assumptions dominate the formal precision here.

The fire did not cross the SpikeEOF threshold at the K line. South Atlantic ocean frame 2867 of orbit 32902a did, with scores +111, +127 and +127 near the line. It has nine threshold crossings across the window. With ordinary weights its SIF fit gave reduced χ² 0.934. An unconditional joint SIF–K fit that restored six flagged core pixels gave reduced χ² 911 and an apparent 74σ K amplitude. The fire-only configuration preserves the ordinary weights for this unclassified ocean observation. Reconstruction scores and a fitted line by themselves do not establish a fire.

The enlarged replay used OCO-2 footprint 4. The OCO-2 and OCO-3 maps for the other footprints are instrument projections with specified Doppler envelopes. The [OCO example guide](../examples/oco2/README.md) gives the calibration, science and comparison commands.

## Native mission radiance validation

On OCO-2 orbit 37333a, the two-window mechanistic recipe fitted H₂O and SIF
near 758 nm and reflecting pressure and SIF near 770 nm. The 770 nm fit kept
one-based detectors 780–833 for all footprints. Over 512 attempts across
land, water and mixed scenes, median native/golden reduced χ² was 1.090/1.089
at 758 nm and 1.099/1.089 at 770 nm. Every matched detector had the same
calibrated L1B radiance. The mission bridge kept all 512 IDs and reported
finite 740 nm SIF for 378 soundings. The golden product reported 398, with
374 finite in common. The bridge used provisional golden-trained correction
tables. The [native OCO guide](../examples/oco2/native/README.md) gives the
recipe, inputs and run commands. The sibling mission checkout documents the
per-sounding coverage differences in `OCO2-SIF-Retrieval/docs/l2h_product.md`.

On the same 512 native attempts, changing the integration spacing from the
golden recipe’s 1 pm to 0.125 pm changed single-polarization raw SIF by a
95th-percentile absolute 0.0020 and 0.0286 mW m⁻² sr⁻¹ nm⁻¹ at 758 and
770 nm, respectively (380 and 382 common converged fits). The 770 nm
reflecting-pressure difference was 13.29 hPa at that percentile. Comparing
0.25 to 0.125 pm reduced these values to 0.00014 and 0.00496 mW m⁻² sr⁻¹
nm⁻¹ and 1.20 hPa. The detector pixels, radiances, noise and masks matched
exactly at all three spacings. The mission replay keeps the golden 1 pm
spacing for comparisons with that product.
