# GOSAT A-band red-wing smoke fit

This example fits calibrated GOSAT TANSO-FTS P and S radiances for five
soundings of the ACOS `tccon_small_set` fixture. The files named `B2900`
are `acos_L1bB2900_tccon_5_good_qual.h5` and
`acos_EcmB2900_tccon_5_good_qual.h5` from the upstream
`RtRetrievalFramework` checkout at `e17a23e337c4e7242534e39e29373470119ffded`.
The L1B metadata reports `B2.07.00.x`. The ECM companion lacks a sounding-ID
field. Staging matches it by exposure order from `unit_test_data/gosat.config`
and verifies the archived checksums of both files and the ACOS calibration
file. The fixture's first L1B polarization slot is P and the second is S,
following `Level1B_GOSAT_handler_v29.cpp` in the C++ IMAP archive and
`AcosSoundingId` in the ACOS reader. Each true sounding ID has one scene
with separate `a_band_p` and `a_band_s` fit windows and independent states.

From the IMAP-DOAS repository root, point to an existing `RtRetrievalFramework`
checkout and local O₂ ABSCO v5.2 and Toon solar inputs. The native OCO
example environment also supplies the instrument and HDF5 dependencies for GOSAT.

```sh
ACOS="$PWD/../RtRetrievalFramework"
FIXTURE="$ACOS/test/tccon_small_set"
STATIC="$ACOS/input/gosat/input/l2_gosat_static_input.h5"
ABSCO=/kiwi-data/Data/Spectroscopy/ABSCO_CS_Database/v5.2_final/o2_v52.hdf
TOON=/path/to/solar_merged.108.gz
WORK=$(mktemp -d)
julia --project=examples/oco2/native -e 'using Pkg; Pkg.instantiate()'

julia --project=examples/oco2/native examples/gosat/stage.jl "$WORK" \
  "$FIXTURE/acos_L1bB2900_tccon_5_good_qual.h5" \
  "$FIXTURE/acos_EcmB2900_tccon_5_good_qual.h5" "$STATIC" "$ABSCO" "$TOON"
julia --project=examples/oco2/native bin/imap-doas run "$WORK/run.toml"
python examples/gosat/compare.py "$FIXTURE/acos_L1bB2900_tccon_5_good_qual.h5" \
  "$STATIC" "$WORK/scene.h5" "$WORK/fit.nc" "$FIXTURE/expected" "$WORK/validation"
```

Staging writes the retained O₂ ABSCO slice, a prepared scene, the run and
science TOMLs, and `inputs.toml` with path and SHA-256 for every external input.
The Julia run uses the ordinary IMAP `prepare` and `retrieve` path. The Python
comparison requires h5py, netCDF4, NumPy and Matplotlib. It writes per-fit statistics,
the calibrated measurements and residuals at each original ACOS detector,
and a two-polarization radiance and ±1σ residual figure in PNG and PDF.

## Measurements and model

- The 71 ACOS pixels 557–627 are fixed in both polarizations and every
  exposure. Evaluating the one-based L1B dispersion polynomial reproduces
  the 12,981–12,995 cm⁻¹ selection. The prepared scene stores these original
  IDs in `acos_detector_pixel`. It reverses the rows and the fine grid for
  ascending vacuum wavelength, so the model's increasing `detector_pixel`
  uses `N + 1 − acos_detector_pixel` for the full A-band detector count
  `N = 1805`. Both IDs appear in `validation/spectra.csv`. Spectral radiance
  retains its native density per wavenumber through that coordinate change.
- The signed FTS ILS is interpolated in detector wavenumber from the ACOS
  static `Instrument/ILS/ILS_1` curves. The integration uses those curves in
  wavenumber space, the ACOS standard ±20 cm⁻¹ half-width, and a 0.005 cm⁻¹
  quadrature grid. `InstrumentOperator` normalizes each signed row to
  preserve a constant. The comparison reconstructs three kernels directly
  from the static source to check their support and signed weights.
- The radiance is in W cm⁻² sr⁻¹ per cm⁻¹. Nominal per-pixel 1σ uncertainty is
  the gain-specific `cnv_coef_*_o2` times `noise_o2_l1b`, matching
  `GosatNoiseModel::uncertainty` before its optional empirical term. Each
  modeled residual uses that same uncertainty. Upstream Level 2 measured
  spectra with `sample_indexes` give a separate exact check on the mean of
  the two measured polarizations.
- Band-1, polarization-specific ECM pressure, temperature, surface pressure
  and humidity enter midpoint-interface hydrostatic dry columns, with gravity
  at the footprint latitude and each layer's height, and the
  ABSCO water broadeners. The O₂ dry mole fraction comes from the ACOS
  static `Gas/O2/average_mole_fraction` field (0.20935). Both air masses use
  the L1B zenith angles and the Kasten–Young formula used by the C++ handler.
  The L1B relative velocity shifts telluric and solar coordinates together.
  Solar–Earth motion uses the ACOS solar-distance polynomial and Earth
  rotation, evaluated at the sounding ID's UTC time with the L1B A-band
  solar geometry. Staging checks the prepared forward-model factors for all
  ten P/S inputs by transforming a selected detector wavenumber into the
  Earth frame with ACOS `InstrumentDoppler`, then into the Sun frame with
  `SolarDopplerShiftPolynomial`.
- The fit uses direct reflected sunlight and O₂ absorption with an
  independently fitted quadratic continuum and apparent emission in each
  polarization. The reported emission is a fitted radiance offset in this
  model. Operational SIF or O₂ validation would require polarized scattering,
  sensor waveform and empirical corrections, and an independent science
  retrieval with compatible spectroscopy and detector intervals.

## Measured comparison

All ten fits converged. Across the five soundings, the residual RMS is
0.814–1.038 times the native nominal 1σ noise, and the fitted O₂ column scales
range from 0.945 to 1.064. The fitted detector shifts range from +21.71 to
+23.03 pm. The three independently archived Level 2 wavelength arrays with
detector indices shift the same L1B channels by +22.72 to +27.77 pm at the
median. The Level 2 processor fits coadded P and S data with different physics.

All 710 recorded measurements and uncertainties agree exactly with the
respective ACOS L1B polarization and noise calibration. For the three Level 2
files retaining detector indices, all 213 reported measured radiances equal
the arithmetic mean of the corresponding L1B P and S radiances exactly. The
representative figure shows exposure `20100417193547` and retains the original
ACOS detector wavenumber at each point.
