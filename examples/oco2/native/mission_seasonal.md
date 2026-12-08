# Native OCO-2 radiance SIF across the four 2021 golden periods

Each seasonal trial uses a B11006r nadir L1B orbit, the exact Met and IDP
inputs named by the existing golden retrievals, and both golden fit windows.
The four orbits are independent of the July 8 trial on 37333a. The archive
also contains the corresponding Raman and bias tables for each period.

| Period | Orbit | Date | Water block starts | Land block starts |
| --- | --- | --- | --- | --- |
| January 19–February 3 | 34948a | 2021-01-26 | 1246, 2846, 4860, 6481 | 398, 762, 7630, 8073 |
| March 28–April 12 | 35938a | 2021-04-04 | 691, 2416, 4531, 7467 | 6267, 6711, 7062, 7402 |
| July 7–22 | 37424a | 2021-07-15 | 460, 3229, 4706, 7754 | 1375, 2134, 5594, 6456 |
| October 3–18 | 38691a | 2021-10-10 | 954, 1040, 1143, 1229 | 71, 250, 471, 643 |

Each one-based block start includes four consecutive frames and all eight
footprints. Each orbit contributes 128 water (land fraction ≤20%) and 128
land (land fraction ≥80%) slots. The selection used L1B land fraction,
daylight solar zenith angles below 90°, and matched positive sounding IDs
in Met. It used neither fitted states nor quality flags. Ninety-six October
water slots have solar zenith angles of at least 85° and exercise the native
geometry exclusion.

Expand the block starts into sorted frame indices and follow the
[mission staging example](README.md) with `--frames` and no injected fire
IDs. Keep the sample at 0.001 nm for comparison with the golden retrievals.
Both fits use radiance, an additive apparent SIF coefficient, measured
instrument line shapes and a Legendre continuum before convolution. The
758 nm window fits slant H₂O with a cubic continuum. The dry 770 nm window
uses fixed O₂ and fits reflector pressure with a quadratic continuum.
The same [detector map](mission_detector.toml) applies to all four orbits.
L1B dispersion maps every stored golden spectrum to the exact fixed pixel
interval, and each available sampled golden measurement equals the cited
L1B photon radiance at those detector indices. Across the four orbits,
the largest stored wavelength-label difference is 0.000081 nm.

The raw comparison joins by sounding ID. It converts the native additive
radiance coefficient times its L1B normalization and the golden absolute
photon SIF with the same total-intensity conversion, 2hc/λ at 757 or
771 nm. This gives mW m⁻² sr⁻¹ nm⁻¹. Raw paired statistics use usable,
converged native fits within the mission continuum, reduced χ² and
shift-margin limits and zero golden quality flag. Residual comparisons
use common valid pixels and each retrieval's stored noise. Coverage
statistics retain every attempted slot.

For the provisional L2H comparison, apply each period's
`tables_mechanistic_raman_nbhd_pol_reflp` with the same mission configuration
to both retrievals. The native bridge uses golden-trained tables and sparse
Raman neighborhoods from the selected adjacent blocks. The golden L2H
comparison uses full-orbit neighborhoods. Both the layer optics and the
native reflector limit can affect corrected SIF and coverage.

## Seasonal results

All 1,024 attempted slots were retained. The native reader prepared 928 and
excluded the 96 October slots above its solar-zenith limit. The comparison
used 891 and 877 matched spectra and 874 and 858 joint good fits at 758 and
770 nm, respectively.

| Period | Joint good 758 / 770 | Median raw SIF difference 758 / 770 | p95 absolute raw difference 758 / 770 | Median reduced χ² native / golden at 758 | At 770 |
| --- | ---: | ---: | ---: | ---: | ---: |
| January | 247 / 246 | −0.0036 / +0.0038 | 0.1096 / 0.1208 | 1.124 / 1.122 | 1.095 / 1.092 |
| April | 233 / 219 | +0.0013 / −0.0200 | 0.0692 / 0.4842 | 1.089 / 1.090 | 1.151 / 1.097 |
| July | 250 / 250 | +0.0037 / +0.0074 | 0.0767 / 0.1843 | 1.123 / 1.116 | 1.128 / 1.101 |
| October | 144 / 143 | +0.0012 / +0.0252 | 0.0501 / 0.0555 | 1.071 / 1.067 | 1.076 / 1.058 |

SIF differences are native minus golden in mW m⁻² sr⁻¹ nm⁻¹. In the
provisional L2H products, the median corrected differences are −0.00058
and +0.00464 on 838 pairs in each band. Corrected 740 nm coverage is 849
slots in both products, 35 native-only, 85 golden-only, and 55 in neither.
All 32 April native-only slots have a golden Raman-unavailable flag and a
missing or out-of-support golden reflector pressure. Twenty-one have a
retrieved pressure above 1050 hPa, the configured upper support, and
eleven have a missing pressure.
Seventy-eight of the 80 October golden-only slots have SZA ≥85°.

## Reflecting-pressure comparison

In these golden 770 nm files, the retrieved pressure is an effective O₂
path coordinate. The prior is centered on O₂-band Met pressure with a
300 hPa standard deviation, the lower bound is 100 hPa, and the upper
bound is 1.3 times Met pressure. The golden meteorology code integrates
15 equal-pressure physical layers using two Gauss points per layer. Its
explicit extension adds a slab at the bottom with a mass proportional to
pressure thickness. The additional optical depth uses ABSCO at the Met
surface pressure and the deepest Met temperature and specific humidity.
The partial optical depth in the extension is linear in the fitted
excess pressure. See `OCO2-SIF-Retrieval/src/meteorology.jl` and
`OCO2-SIF-Retrieval/diagnostics/run_three_window_orbit.jl`.

The [native hydrostatic reader](../../../ext/oco_reader.jl#L213) clips
layer edges to actual band Met pressure. The
[native window preparation](../../../ext/oco_windows.jl#L195) also
caps the fit there. Across the spring and summer trials, above-Met
golden pressures coincide with many native fits at the physical cap.
The table counts pressures above the Met value by more than 0.001 hPa
and native fits within 0.001 hPa of the cap.

| Period | Golden above Met, native at cap | Median / p95 absolute raw SIF difference | Both within Met, native interior | Median / p95 absolute raw SIF difference |
| --- | ---: | ---: | ---: | ---: |
| January | 1 | +0.0156 / 0.0156 | 244 | +0.0038 / 0.1212 |
| April | 116 | −0.2141 / 0.5519 | 99 | +0.0067 / 0.0351 |
| July | 40 | −0.0783 / 0.7081 | 195 | +0.0090 / 0.1087 |
| October | 0 | — | 143 | +0.0252 / 0.0555 |

All 24 770 nm differences above 0.4 mW in magnitude are in the joint
above-Met and cap cohort. The April land blocks give a paired test for
separating the pressure representation from other model differences.
At frames 7402–7405 all 27 joint good fits hit the native cap. At frames
6267–6270 only 8 of 32 hit it. A Golden-only rerun at factors 1.0 and 1.3
can control the pressure bound and extension with its existing documented
retrieval option. The [native paired trial](effective_oxygen_pressure.md)
holds radiances, detector masks, grid, solver, meteorology and shift
policy fixed and changes the reflecting-pressure policy.
