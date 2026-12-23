# Archived OCO v42_4 reference

[oco_v42_4.toml](oco_v42_4.toml) records the four-window configuration from the archived IMAP-DOAS C++ working copy. It pins the local source, parameter files, solar spectra, cross-section lists, gas profiles and candidate executable by SHA-256. Give the verifier the root of your copy of the archive. It uses Julia's standard library and requires no network or Julia package dependencies.

```sh
julia --startup-file=no examples/oco2/legacy/verify.jl
julia --startup-file=no examples/oco2/legacy/verify.jl /path/to/IMAP_DOAS/trunk
```

The first command checks the manifest and its internal references. The second also checks file hashes and compares each window's settings, input paths and gas priors against the original parameter and cross-section files.

## Detector and fit conventions

| NetCDF retrieval group | Channel | Parameter bounds | Effective one-based pixels | Continuum pixel | Spectroscopy bounds (nm) | Domain |
| --- | ---: | --- | --- | ---: | --- | --- |
| `fluorescence_757nm` | 1 | 30–90 | 30–92 | 61 | 756.3–760.2 | Log radiance |
| `fluorescence_771nm` | 1 | 780–831 | 780–833 | 807 | 768.0–771.5 | Log radiance |
| `weak_co2_band` | 2 | 230–382 | 230–384 | 307 | 1596–1611 | Radiance |
| `strong_co2_band` | 3 | 100–380 | 100–382 | 241 | 2046–2061 | Radiance |

`OCO2ImapOrbit.cpp` reads zero-based detector indices from `vXSecLow-1` to `vXSecHigh+1`, inclusive. `CRefSpec_OCO2.cpp` evaluates the continuum about the element at zero-based position `floor(N/2)` within that array. The 757 and 771 names identify the windows. The calibrated wavelength of the continuum pixel varies by sounding. The spectroscopy bounds select the high-resolution input grid.

For the two SIF windows the raw `IntensOffset` state is the signed, dimensionless coefficient multiplying the continuum in radiance, despite the NetCDF state label `radiance`. At the continuum reference pixel the model denominator is `exp(P(0))`. `NetCDF_level2_fileOCO.cpp` writes `exp(min(P(0),50))`, and `tools/postProcessing_OCO2.py` uses that stored continuum to convert the relative offset and marginal uncertainty to photon radiance. Preserve that historical reported uncertainty for replay comparisons. A full propagated uncertainty also uses the continuum variance and continuum–SIF covariance.

The raw output contains per-window fit status, continuum, gas subcolumns, retrieved states and uncertainty diagnostics. The strong-band parameter file has an uppercase letter `O` as the boolean for `writeSpectra`. The archived parser leaves that flag false. The writer still defines the legacy residual field for that window. The file's `weighted_spectral_residual` holds the final linearized QR residual after multiplication by fit-domain standard deviation, and the variable named `wavenumber` contains detector wavelengths in nm where spectra are written. The reduced χ² uses the squared whitened measurement residuals before that multiplication, divided by the number of fitted samples minus one.

## Replay status

The available binary is `OCO_netCDF_static`. Its hash identifies the file in the archive. The archived batch launcher selects v42_3, and the connection between this executable, the local source and a particular v42_4 run is unverified. An executable replay requires the five specific external ABSCO binaries listed in the manifest, with verified bytes, plus matching three-band L1B, ECMWF and raw C++ output files with build and sounding metadata.

`IMAP_orbitSim008_old.nc` contains 1,298 paired records for a separate simulator case. Its weak and strong outputs have 378 and 574 detector samples, respectively, compared with 155 and 283 for the four-window archive. It has a single sounding dimension and no root provenance attributes. Its input pairing is unresolved.

Use the operational L2IDP, SIF Lite and mechanistic L2H as build-specific comparison products. The archived C++ source defines the raw window fits, and the archived Python postprocessor derives screening ratios and SIF quantities from those groups. Product agreement and a verified replay of the C++ implementation are separate validation results. The manifest records exact requirements for file hashes, sounding/channel identities, masks and categorical flags. Numerical fit tolerances remain pending a matched replay, where the stored variable precision and comparison metrics in the manifest can be applied.

The [four-window native run](four_window.md) fits matching B11.2 detector maps
for orbit 58704a and exposes the archived v42_4 detector intervals as a
staging option. It writes the independent SIF and gas fits, column ratios and
cloud-screen fields in one file.

## Native 757 nm log-radiance example

The [science recipe](recipe_757.toml) and [run file](run_757.toml) fit all 63
native detector samples numbered 30 through 92 from OCO-2 orbit 58704a.
The quadratic log continuum is centered on detector 61. The run opts into
`detector_quality = "early_o2_spatial"` to retain the spatial-only flag 2 on
early O₂-band detectors. In this orbit that flag covers detectors 30–90 in
the 757 nm segment. The fit keeps the raw flags and continues to exclude
invalid measurements and hard flags. The signed
dimensionless fluorescence state starts at zero with prior standard deviation
one. The model evaluates solar and O₂ transmission, integrates with each
detector's measured ILS, then fits `P(x) + log(t + f)` with log-domain noise
`σᵧ/y`. The result contains both relative and apparent SIF, with full
propagated uncertainty `sigma` and the archived convention `sigma_legacy`.
Modeled spectra and the main residual are in radiance units.

Run these commands from the repository root. The [native project](../native/Project.toml)
supplies the OCO readers for the matching L1B and L2Met files. Python with
NumPy and Matplotlib renders the optional plot.

```sh
julia --project=examples/oco2/native examples/oco2/legacy/stage_757.jl L1B.h5 L2Met.nc4 ./historical-757
julia --project=examples/oco2/native bin/imap-doas run ./historical-757/run_757.toml
julia --project=. examples/oco2/legacy/compare_757.jl ./historical-757/result_757.nc L1B.h5 IDP.h5 ./historical-757/official
python examples/oco2/legacy/plot_757.py ./historical-757/official/spectra.csv 2025071511271934 ./historical-757/fit.png
```

For repeated native runs, add the path to `o2_v52.hdf` as a fourth staging
argument. This stages an ABSCO v5.2 O₂ lookup table over 13100–13265 cm⁻¹,
retains all available broadener nodes, and selects `source = "absco"` in the
local science recipe.

Use the complete OCO-2 B11.2 L2IDP with spectral arrays for the comparison.
The script checks the L1B and IDP sounding IDs, maps fitted IDP wavenumbers to
the nearest native calibrated detector within half a sample, and reports the
two radiance RMS values and noise-weighted RMS values over the detector
intersection. Both models use the native L1B measurements and their noise for
these scores. It reports the Julia full-window fit-domain χ² with effective
degrees of freedom, Julia's N−1 diagnostic, and the official product's
reported reduced χ². The apparent SIF columns use the photon energy at 757 nm
to convert both products to mW m⁻² sr⁻¹ nm⁻¹. Compare the IDP uncertainty to
the Julia `julia_sif_sigma_legacy_mw` field for the matching convention.

The native example uses the Toon 20240731 solar line list, the HITRAN2024 O₂
line list, matched L2Met, numerical integration of the native tabulated ILS,
and one residual wavelength shift. The archived v42_4 configuration uses a
frozen solar table, ABSCO O₂ lookup tables and three fitted dispersion
coefficients. The B11.2 reference uses its operational 52-sample window.

### Measured comparison for orbit 58704a

All four footprint-4 fits converged. Each used native samples 30–92 and shared
52 samples (38–89) with the official product. The archived IDP measured
radiance agreed with L1B to within 0.001 times the L1B noise in RMS on each
intersection. Radiance RMS and SIF values below are in mW m⁻² sr⁻¹ nm⁻¹.

| Sounding ID | Radiance RMS, Julia / IDP | RMS in L1B σ, Julia / IDP | Reduced χ², Julia / Julia N−1 / IDP | Julia apparent SIF ± legacy 1σ | IDP apparent SIF ± 1σ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025071511105374 | 0.0446 / 0.0430 | 0.941 / 0.913 | 0.946 / 0.870 / 0.850 | +0.308 ± 0.114 | +0.142 ± 0.115 |
| 2025071511210734 | 0.1224 / 0.1483 | 1.094 / 1.327 | 1.300 / 1.195 / 1.794 | +1.788 ± 0.274 | +1.082 ± 0.277 |
| 2025071511271934 | 0.0823 / 0.0892 | 0.960 / 1.057 | 0.932 / 0.857 / 1.139 | +0.857 ± 0.205 | +0.438 ± 0.207 |
| 2025071511271974 | 0.0896 / 0.0794 | 1.066 / 0.941 | 1.455 / 1.337 / 0.901 | +0.886 ± 0.206 | +0.500 ± 0.209 |

The Julia O₂ scale reached its zero lower bound for soundings 2025071511105374
and 2025071511271974. The four-sounding comparison tests the historical
model and current native data path. These results use different spectroscopy
and detector coverage from the official operational fit.

The ABSCO v5.2 variant also converged for all four soundings. Relative to
HITRAN2024, the maximum change was 0.0089 mW m⁻² sr⁻¹ nm⁻¹ in apparent SIF
and 0.012 in reduced χ².

### Detector range sensitivity

Refitting the same four HITRAN2024 spectra with `pixels = [38, 89]` isolates
the impact of using the official 52-detector interval. All four fits converged.
Over the shared pixels, Julia's median noise-weighted RMS decreased from 1.013
to 0.963 times the L1B noise, and p95 decreased from 1.090 to 1.046. The IDP
median and p95 on those same pixels were 0.999 and 1.286. Re-expressing both
Julia estimates at detector 61, changing the range shifted SIF by −0.026 to
+0.104 mW m⁻² sr⁻¹ nm⁻¹. The narrower range retained positive Julia–IDP
differences for all four soundings. The comparison script accepts these two
specific detector ranges, validates the corresponding continuum references
and reports SIF at detector 61 for the range comparison.

### Larger native ABSCO batches

All fits converged in two overlapping 58704a ABSCO v5.2 batches. The
64-sounding batch used frames 5298–5305 and all 8 footprints. The
512-sounding batch used frames 5270–5333. Every Julia fit used 63 detectors
and shared 52 with IDP. Two of the 512 fits exceed the reduced χ² ceiling of
10 and report no SIF, so the SIF statistics use 510 pairs.

| Soundings | Julia RMS / L1B σ, median / p95 | IDP RMS / L1B σ, median / p95 | Julia − IDP SIF, median / p95 (mW m⁻² sr⁻¹ nm⁻¹) |
| ---: | ---: | ---: | ---: |
| 64 | 1.107 / 1.444 | 1.089 / 1.310 | +0.452 / +0.569 |
| 512 | 1.095 / 1.467 | 1.105 / 1.386 | +0.461 / +0.714 |

The comparison writes `summary.csv` with these statistics and solver status
counts by footprint. In the 512-sounding batch, each footprint had 64
converged fits and a median SIF difference between +0.430 and +0.503 mW m⁻²
sr⁻¹ nm⁻¹.

On those 512 soundings Julia's median reduced χ² was 1.294 using effective
degrees of freedom, or 1.189 with the N−1 convention. The median reported
B11.2 reduced χ² was 1.245. The Julia and B11.2 spectra use different
detector counts. Use the common-pixel RMS above for a comparison with
identical support and noise.

### Sensitivity to the solar reference

The optional `[solar]` source `"tabulated"` reads a file with vacuum wavelength
in nm and dimensionless solar transmission. To replay the 2012 archived solar
input, use `sun_transmission_wl_band1_simulator.dat` from `static_input/solarSpec`.
The product records the SHA-256 of the spectrum used.

On the same 512 ABSCO soundings, that solar file yielded 510 converged fits
and two iteration limits. On the 508 common fits with SIF the median Julia minus
IDP apparent SIF was +0.461 with the Toon spectrum and −0.084 with the archived
spectrum, in mW m⁻² sr⁻¹ nm⁻¹. Their median residual RMS values were 1.095 and
1.191 times L1B noise, respectively (official IDP 1.104). Switching solar spectra alone accounts for the magnitude and direction of
the median offset in this sample. Keep the newer Toon spectrum for the
science recipe. For an IDP algorithm comparison, match the solar spectrum
before comparing raw SIF. B11.2 names a 2021 table, and the 2012 table here
is a sensitivity control. Its SHA-256 is
`cdcb08103d72c0db4e18cbc45623299972e81a7a6c9948ade89b1b53a34d28fb`.

### Sampling the same Toon 2024 disk-integrated spectrum

JPL distributes the 2024 solar pseudo-transmittance at 0.01 cm⁻¹ spacing
(about 0.00058 nm here). We synthesized the same line list at disk fraction
one on 0.01, 0.0025 and 0.00125 cm⁻¹ grids. All runs used the same measured
detectors, noise, ILS and gas fields within each comparison. The radiance
fits use four OCO-2 granules and include H₂O in the 757 nm window. For each
row the baseline is the 0.00125 cm⁻¹ synthesis. The table reports the change
from substituting the published JPL spectrum.

| Retrieval | Paired soundings | Median ΔSIF | p95 absolute ΔSIF | p95 in posterior σ |
|---|---:|---:|---:|---:|
| Historical 757 nm, log radiance | 512 | −0.00239 | 0.00458 | 0.0177 |
| Modern 757 nm, radiance | 117 | −0.00157 | 0.00423 | 0.0165 |
| Modern 771 nm, radiance | 117 | −0.00180 | 0.00485 | 0.0263 |

SIF changes are in mW m⁻² sr⁻¹ nm⁻¹. All pairs converged. On the historical
cases, p95 absolute Δχ² was 0.00178. Generating the spectrum at JPL's exact
knots reduced p95 absolute ΔSIF versus JPL to 0.000092. On eight soundings,
refining the common ILS and gas integration grid from 0.001 to 0.000125 nm
changed the median absolute JPL–fine difference from 0.00238 to 0.00241.
The usual on-demand synthesis follows the scene grid. For the 0.001 nm
historical run its median spacing was 0.01736 cm⁻¹, coarser than the JPL
table. Its p95 absolute SIF difference from the finest table was 0.0154.

For the 512-sounding job on eight CPU threads, median end-to-end times over
three warm runs were 6.50 s with the JPL table, 6.66 s with on-demand Toon
synthesis, and 6.90 s with the 0.00125 cm⁻¹ table. These timings include
reading the recipe, hashing inputs, fitting and writing HDF5. The generated
tables were staged once before timing.

For reproduction, obtain the 2024 disk-integrated spectrum and compressed
line list from [JPL Solar Reference Spectra](https://mark4sun.jpl.nasa.gov/toon/solar/solar_spectrum.html).
Stage them in a local directory outside the checkout. The [staging script](toon_resolution.jl)
checks the JPL files' SHA-256 and writes the common wavelength tables and
provenance. Select each table with `source = "tabulated"` in the recipe.

```sh
julia --project=. examples/oco2/legacy/toon_resolution.jl /data/toon-2024 /data/toon-oco-tables
```

### Operational throughput

The timings and full-orbit statistics of this section were measured before the
air columns used local gravity and have not been repeated.

With Julia 1.12.6 on an Intel Xeon Platinum 8462Y+, the native ABSCO v5.2
757 nm run took 14.44 s on one CPU thread and 6.65 s on eight for the same
512 soundings (35.5 and 77.0 soundings/s). Timings start after compilation
and include input hashing, L1B/Met reads, solar and gas preparation, fitting
and the product write. All 512 fits converged. Before parallelizing the
fits across footprints, the eight-thread run took 9.20 s and produced
bitwise-identical science datasets.

With per-state prior tracing enabled, the same 512-sounding run took 7.05 s on eight threads (72.6 soundings/s). All 24,064 pre-existing science datasets and 8,192 sounding and fit attributes matched the earlier output bit for bit. The product grew from 14.02 to 14.35 MB (2.3%).

The complete 6,702-frame, eight-footprint granule (53,616 input soundings)
took 283.30 s, or 189.3 input soundings/s. Peak resident memory was 2.43 GiB.
This measures the 757 nm window with the Toon solar spectrum and ABSCO O₂.
Raw input quality or meteorology excluded 452 soundings, 53,057 fits converged,
73 reached the iteration limit, and 34 found no descent step. All 53,616
records were written in acquisition order.

Across 52,978 pairs with a converged Julia fit and IDP processing flag zero,
the median reduced χ² was 1.112 for Julia (1.023 using N−1) and 1.045 for
IDP. Median raw Julia minus IDP SIF was +0.252 mW m⁻² sr⁻¹ nm⁻¹. Using the
L1B land percentage, the median difference was +0.630 over land (≥99.9%,
26,241 pairs), +0.050 over water (≤0.1%, 25,345 pairs), and +0.308 over the
remaining mixed surfaces (1,392 pairs). On the same 52 physical detectors
per sounding, median/p95 residual RMS was 1.015/1.504 times the nominal L1B
noise for Julia and 1.013/1.526 for IDP. IDP stored measurements and noise
verified the detector IDs for three water soundings where a large fitted
wavelength shift otherwise mapped to the neighboring pixel.

Across 64 measured Float64 fits, CPU and NVIDIA L40S converged with identical
iterations and masks. The largest CPU/GPU SIF difference was 4.34 × 10⁻⁸
mW m⁻² sr⁻¹ nm⁻¹ (measured on Float64 products of an earlier version; the
columnar product stores SIF in Float32, about 10⁻⁷ at 1 mW m⁻² sr⁻¹ nm⁻¹). The [native benchmark](../native/README.md#Measure-native-processing-speed)
can be used with either backend.

## Native 771 nm log-radiance example

The [771 nm recipe](recipe_771.toml) uses O₂-band detector pixels 780–833, a
quadratic log continuum centered at pixel 807, and signed relative SIF.
These are the archived v42_4 settings. In orbit 58704a, the selected detector
centers for footprint 4 span 769.604–770.296 nm. The historical name refers
to the nominal reporting wavelength. All 54 static L1B detector flags are
zero for each footprint on this orbit, so the run uses strict masking.
B11.2 IDP has the same 54-detector interval.

In this window the archived C++ code also fits `I₀(sλ)`, where `s` is a
dimensionless solar stretch about zero wavelength. The recipe uses the
archived prior `s = 1 ± 0.001` and finite bounds [0.99985, 1.00015] to
declare interpolation support. Julia applies the stretch to the absolute
solar rest-frame wavelength after its fixed native Doppler transformation.
Increasing `s` moves solar features toward shorter detector wavelengths.
The stretch leaves the O₂ grid unchanged. The common shift is fitted in
picometers and acts on both spectra. The archive fits three native
dispersion coefficients, with the higher two effectively fixed by the
v42_4 parameter prior widths. It uses its own velocity, solar table,
spectroscopy and ILS implementation. The B11.2 IDP file supplies the fixed
solar relative velocity and fitted spectra. Its fields omit the fitted
solar stretch. The archived runtime's native spectroscopy files and
matching raw v42_4 output remain unavailable for an exact replay.

The staging command uses the local mission files, all broadener nodes in
the public ABSCO v5.2 O₂ HDF table, and a local Toon 2024 line list. Use the
`--tabulated` option and an archived wavelength/transmission table for the
frozen solar-reference control.

```sh
julia --project=examples/oco2/native examples/oco2/legacy/stage_771.jl L1B.h5 L2Met.nc4 o2_v52.hdf solar_merged.108.gz ./historical-771
julia -t 8 --project=examples/oco2/native bin/imap-doas run ./historical-771/run_771.toml
julia --project=. examples/oco2/legacy/compare_771.jl ./historical-771/result_771.nc L1B.h5 IDP.h5 ./historical-771/official
python examples/oco2/legacy/plot_757.py ./historical-771/official/spectra.csv 2025071511271934 ./historical-771/fit.png --nominal-nm 771
```

`compare_771.jl` checks the full native sounding ID and the detector
association against the fitted IDP wavelengths. When a fitted wavelength
moves more than half a pixel, it also checks the ordered IDP measurements
against L1B. It scores both modeled spectra against the same measured L1B
radiance and noise. Use `--no-spectra` for an orbit-sized comparison. This
omits the detector CSV and counts official grids that cannot be verified.
The comparison uses raw signed IDP SIF and Julia's corresponding legacy
uncertainty. Set a fresh output filename and omit `oco.frames` and
`oco.footprints` to run the full orbit.

### Measured 771 nm comparison

All four pilot fits converged and shared all 54 detectors with IDP. Both
SIF columns are in mW m⁻² sr⁻¹ nm⁻¹.

| Sounding ID | RMS in L1B σ, Julia / IDP | Reduced χ², Julia / IDP | Julia SIF ± legacy 1σ | IDP SIF ± 1σ |
| --- | ---: | ---: | ---: | ---: |
| 2025071511105374 | 0.856 / 0.894 | 0.842 / 0.813 | +0.167 ± 0.086 | +0.045 ± 0.086 |
| 2025071511210734 | 0.967 / 1.080 | 1.074 / 1.190 | +1.883 ± 0.206 | +1.181 ± 0.207 |
| 2025071511271934 | 0.859 / 0.892 | 0.848 / 0.810 | +1.187 ± 0.156 | +0.795 ± 0.156 |
| 2025071511271974 | 0.912 / 0.890 | 0.955 / 0.807 | +1.097 ± 0.157 | +0.691 ± 0.157 |

All 512 fits in frames 5270–5333 converged and matched 54 official detectors.
Median noise-normalized RMS was 0.949 for Julia and 1.001 for IDP. Median
reduced χ² was 1.033 for Julia and 1.021 for IDP. Julia's N−1 diagnostic
was 0.916. The median Julia–IDP raw SIF difference was +0.397 mW m⁻² sr⁻¹
nm⁻¹, and the 95th percentile of the absolute difference was 0.645.

### Solar-reference controls

The same 512 measurements and O₂/ILS settings were rerun with the archived
`trunk/static_input/solarSpec/sun_transmission_wl_band1_simulator.dat`
wavelength/transmission table. This table is distributed with the original
code. The B11.2 IDP metadata name a later solar file,
`sun_transmission_wl_band1_simulator_210615153404.dat`. In a second control,
the solar source remained Toon and the stretch was fixed at unity by
removing `solar_stretch` from the window's state list and recipe.

| Solar source | Stretch | Median RMS in L1B σ | Median reduced χ² | Median raw SIF difference from IDP | p95 absolute difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Toon 2024 | Fitted | 0.949 | 1.033 | +0.397 | 0.645 |
| Archived table | Fitted | 0.998 | 1.145 | −0.013 | 0.019 |
| Toon 2024 | Unity | 0.963 | 1.043 | +0.393 | 0.635 |

Differences use mW m⁻² sr⁻¹ nm⁻¹. All runs converged on all 512 soundings.
The sample contains 510 land soundings (at least 99.9% L1B land fraction)
and two mixed soundings.
Changing the solar spectrum substantially reduced the SIF difference from
IDP, while fixing the stretch at unity had little effect on that difference.
The archived table gave larger spectral residuals than Toon on this sample.
With unit continuum, zero O₂ and SIF, and common shift zero and stretch one,
the old and new sources differed by 0.00091–0.00092 RMS transmission after ILS
convolution on the four pilot soundings. The maximum difference was 0.00349
near 770.102 nm. Toon gave smaller residuals for this radiance model, while
the archived table gave closer agreement with the official raw SIF product.
This comparison changes the solar input in the local model and cannot
identify the exact contribution of the operational solar table.

The 512-sounding Toon run took 6.97 s on eight CPU threads and 13.13 s on an
NVIDIA L40S. Each backend first processed the four-sounding pilot in its
session. Both used Float64 and produced identical masks and convergence
statuses. The largest modeled-spectrum difference was 4.94 × 10⁻⁷ of the
L1B noise. These are single warmed timings with concurrent jobs on the host.

### Full orbit 58704a

This orbit was run before the air columns used local gravity and has not been repeated.

On eight threads of an Intel Xeon Platinum 8462Y+, the warmed Toon/ABSCO
run took 305.73 s end to end (175.4 input soundings/s), including L1B/Met
reads, spectroscopy, fitting and product writing. Of 53,616 slots, 53,141
fits converged, 11 reached the iteration limit, and 12 found no descent
step. Native L1B quality excluded 373 soundings and invalid Met excluded
79. Each input slot is recorded in acquisition order.

There were 53,060 converged Julia/IDP pairs with all 54 physical detectors
in common. Nine flag-zero IDP grids needed the additional measurement
check and six of those were among the converged pairs. The largest IDP
measurement discrepancy in those checks was 0.000432 times the L1B noise.
Across the paired sample, median/p95 noise-normalized residual RMS was
0.941/1.234 for Julia and 0.963/1.296 for IDP. Median reduced χ² was 1.017
and 0.941, respectively, and the Julia N−1 diagnostic was 0.902. The median
Julia–IDP raw SIF difference was +0.224 mW m⁻² sr⁻¹ nm⁻¹, with p95 absolute
difference 0.966. The median legacy 1σ was 0.121 mW m⁻² sr⁻¹ nm⁻¹ in both
products. These results are for an operational product comparison on
matched measurements.

The median raw SIF difference was +0.547 over land (26,278 pairs, at least
99.9% L1B land fraction), +0.043 over water (25,388 pairs, at most 0.1%),
and +0.261 on mixed surfaces (1,394 pairs).
