# MethaneSAT Band 1 gas-column retrieval

These two single-sounding examples fit CO₂, CH₄ and H₂O in simulated MethaneSAT spectra at 1598–1683 nm. The independent reference is the full-state Levenberg–Marquardt fit in `msat-xgas-retrieval` at commit `9cff1241ef35e2d39e39595ab9b372e5f27d1aa4`. The prepared HDF5 includes the measured MethaneSAT spectral response and the original simulation’s noisy detector radiance from across-track row 485 and along-track row 143 of `MSAT_sim14_001_sulfate_tau0.0010_rep1.nc`. The simulated sulfate aerosol optical depth at 1606 nm is 0.001. The second example, `band1_aod025.h5`, uses the same sensor pixel of `MSAT_sim14_041_sulfate_tau0.2500_rep1.nc` at optical depth 0.25. Its geometry, layer temperatures, humidity and gas priors are independently prepared from that scene. The comparison samples two regimes with different atmospheric and illumination conditions.

The recipe retrieves one positive scale per gas in each of three pressure regions. Its pressure boundaries are 192 and 800 hPa. Preparation sums the original 34 layers’ prior optical depths, preserving the pressure- and temperature-dependent line shapes at each wavelength. Each stored group has its dry-air-weighted mean pressure and prior dry mole fraction. The Legendre continuum, including the constant surface reflectance, multiplies the convolved spectrum on the detector grid.

The incident solar spectrum includes the Lambertian factor cos(SZA)/π and the irradiance unit conversion. A common radiance normalizer scales solar, radiance and measurement noise. Multiply the stored radiance by the file’s `radiance_normalizer` attribute to recover photons s⁻¹ cm⁻² nm⁻¹ sr⁻¹. Dry-air and gas columns have units of molecules cm⁻². The sparse response uses one-based Julia CSC indexing with detectors as rows.

The `reference` group stores the independent fitted state, modeled radiance, Jacobian, posterior covariance and averaging kernel. The reference fit orders the nine gas scales before the four continuum coefficients. For each gas it includes the dry column average, standard deviation, vertical column, three group averaging-kernel values and the independently calculated averaging-kernel-smoothed truth. Use the smoothed truth to interpret gas retrieval error in the presence of prior information. Benchmark solver parity against the reference fitted quantities.

| Sulfate AOD at 1606 nm | Reduced χ² | Fitted XCO₂ ± σ (ppm) | AK-smoothed XCO₂ (ppm) | Fitted XCH₄ ± σ (ppb) | AK-smoothed XCH₄ (ppb) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 0.972 | 422.817 ± 2.418 | 427.041 | 1912.658 ± 8.785 | 1911.337 |
| 0.250 | 0.999 | 432.060 ± 2.306 | 427.386 | 1933.151 ± 8.321 | 1911.655 |

Reduced χ² uses detector count minus degrees of freedom for signal. In the higher-aerosol sounding the XCH₄ difference from smoothed truth is 21.5 ppb, or 2.6 posterior standard deviations, at reduced χ² of 0.999.

From the package root, run the reference comparisons for both aerosol cases.

```sh
julia --project=. examples/methanesat/verify.jl
```

Use `bin/imap-doas run examples/methanesat/run.toml` for the low-aerosol case and `run_aod025.toml` for the higher aerosol case. For CUDA select `run_nvidia.toml` in an environment containing both CUDA and IMAPDOAS.

To regenerate either fixture with the original inputs, run `prepare.jl` in the pinned reference project with HDF5.jl available on `JULIA_LOAD_PATH`. The reference reader resolves the simulator ancillary files using `MSAT_AUX`, `MSAT_SIM_YAML`, `MSAT_ISRF_PATH`, `MSAT_SOLAR_MODEL_PATH` and `VSMARTMOM_SOLAR_FILE` (the Toon 2016 disk-integrated table). The HDF5 attributes record SHA-256 digests for the scene, instrument calibration, solar continuum table, simulation configuration and ancillary Julia scripts.

```sh
julia --project=/path/to/msat-xgas-retrieval prepare.jl \
    /path/to/msat-xgas-retrieval /path/to/MSAT_sim14_001_sulfate_tau0.0010_rep1.nc band1.h5
```
