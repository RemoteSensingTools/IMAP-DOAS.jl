# OCO-2 zero-level calibration coverage on bright barren land

In the frozen CUDA replay, all 249 unsupported 758 nm and 253 unsupported
770 nm band measurements on Sahara nadir orbit `35870a` were brighter than
the highest calibrated cell for their footprint. The median distance to that
cell was 35.89 and 36.56 mW m⁻² sr⁻¹ nm⁻¹, about seven 5 mW bins. On the
held-out ocean glint orbit `35966a`, the median distances were 2.29 and
2.30 mW m⁻² sr⁻¹ nm⁻¹, less than half a bin. The correction reached just
6 of 255 eligible Sahara measurements at 758 nm and 2 of 255 at 770 nm.
Those corrections came from the dimmest of the four sampled Sahara blocks
(starting at frame 4847). The brightest block (frame 5084) had no support
for any of its 64 soundings at either band. Its median distances were
53.62 and 55.41 mW m⁻² sr⁻¹ nm⁻¹.

| Orbit | Band (nm) | Eligible | Supported | Above footprint support | Distance among unsupported, min / median / p95 / max | Unsupported with 1–19 / 0 development samples in exact cell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sahara nadir `35870a` | 758 | 255 | 6 | 249 | 0.06 / 35.89 / 57.04 / 58.52 | 21 / 228 |
| Sahara nadir `35870a` | 770 | 255 | 2 | 253 | 0.30 / 36.56 / 60.23 / 62.43 | 19 / 234 |
| Ocean glint `35966a` | 758 | 511 | 483 | 28 | 0.37 / 2.29 / 4.17 / 4.29 | 3 / 25 |
| Ocean glint `35966a` | 770 | 512 | 432 | 80 | 0.18 / 2.30 / 7.36 / 8.02 | 69 / 11 |

All eligible radiances fell inside the nominal table grid `[0, 230)`. At
758 nm, every footprint has calibrated cells covering `[20, 40)`. At 770 nm,
footprints 3 and 6 cover `[20, 40)` and the other six cover `[20, 35)`.
No eligible measurement fell below its footprint's calibrated span or into
a hole within it. At 770 nm, 59 of the 80 unsupported glint measurements
fell in `[35, 40)` in a footprint with only 18 or 19 development samples in
that cell, short of the 20 required to estimate a correction. The remaining
10 glint measurements that hit a sparsely sampled cell landed in `[40, 45)`
with one development sample. This sparse glint coverage occurs near the
supported edge. The Sahara gaps extend through many brighter cells, and most
exact Sahara cells received zero development samples. The measured Sahara
coverage leaves the bright-land zero level unvalidated.

The diagnostic uses the final replay's two provisional CUDA tables from
development orbits `35893a` and `35922a`, and the measured L2H products for
`35870a` and `35966a`. Eligibility requires a passing band fit and finite
Raman correction. One Sahara 758 nm fit lacked Raman, one Sahara 770 nm
fit failed its band gate, and one glint 758 nm fit failed its band gate.
The diagnostic converts L2H continuum radiance to the table's single-polarization
coordinate by multiplying by the reporting wavelength divided by twice the
actual fit-center wavelength. The table assigns brightness to left-closed,
right-open intervals. Distance is zero inside a populated cell. Otherwise
it is the smallest radiance gap to an edge of a populated interval for that
footprint. The analysis checks each table hash against L2H provenance
and checks each predicted correction mask against the finite L2H SIF mask.
Both holdouts are used for coverage diagnostics only.

From the repository root with Python, NumPy, and h5py installed:

```sh
python examples/oco2/native/barren_support.py \
  /temp1/cfranken/imapdoas/mission-native-calibration-final \
  --soundings /tmp/oco2-barren-support-soundings.tsv
```

The command prints the four band summaries as TSV. The optional sounding
TSV includes each measured radiance, eligible flag, supported footprint
span, nearest supported interval, and the development sample count in the
sounding's own cell. For the Sahara frame blocks, join `sounding_id` and `band`
to `cuda/barren-35870a-matched/barren_sounding_audit.tsv` under the replay root.
