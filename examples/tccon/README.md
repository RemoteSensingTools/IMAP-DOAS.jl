# Park Falls direct-Sun CO₂ fit

Fit a 10 cm⁻¹ interval centered on 6220 cm⁻¹ in a real Park Falls solar
absorption spectrum from 22 December 2004. The example uses the corrected OPUS
spectrum `pa20041222saaaaa.001` and the matching GGG atmospheric profile and ray
path for `pa20041222saaaaa.019`. The GGG installer renames `.001` to `.019`
before running GFIT. Its full-window CO₂ scale is 0.99859, with a spectral RMS
of 0.2112% of continuum. [GGG benchmark installer](https://github.com/TCCON/GGG/blob/c00c09d28e934f3702611daad0e0fff29b0e9108/install/run_i2s_test.sh#L55-L67)

## Run the example

Download and unpack the pinned GGG source snapshot. The runner reads the OPUS
spectrum and its `.hdr` in
`src/i2s/spectra/benchmark`, and the `.mav`, `.ray`, and 6220 cm⁻¹ `.col`
files in `install/benchmark_results`. It also needs the uncompressed GGG2020
Voigt telluric list `atm.161` and the 2024 TOON list `solar_merged.108.gz`.
[GGG source](https://codeload.github.com/TCCON/GGG/tar.gz/c00c09d28e934f3702611daad0e0fff29b0e9108),
[GGG2020 Voigt list](https://doi.org/10.14291/tccon.ggg2020.atm.R0),
[TOON 2024 line list](https://mark4sun.jpl.nasa.gov/toon/solar/solar_merged.108.gz)

From the IMAP-DOAS.jl checkout, pass those input locations and an empty output
directory.

```sh
julia --project=. examples/tccon/run.jl /path/to/GGG \
    /path/to/atm.161 /path/to/solar_merged.108.gz /path/to/output
```

The output directory contains the generated scene and recipe, the run TOML,
and the netCDF product `result.nc` with states, detector wavelengths, modeled
spectrum, residual, and input provenance.

## Model and reference

- The fit scales the GGG a priori CO₂ profile, with fixed H₂O and CH₄, and
  retrieves a small common wavelength shift. The example applies a quadratic
  multiplicative continuum before convolution.
- The prepared atmospheric optical depths include the GGG refracted, one-way
  ray lengths for each atmospheric level. The `direct_sun` window uses
  incident air mass one and viewing air mass zero. A separate vertical
  integral of the profile supplies the diagnostic dry-air column and mole
  fractions. The layer spectrum uses Voigt profiles and the nominal
  isotopic composition of the telluric line list. The laboratory HCl cell
  levels are excluded from this CO₂ interval.
- TOON contributes pseudo-transmittance, with the solar disk diameter fraction
  set by the GGG external field of view divided by 9.2 mrad. The fixed solar
  Doppler factor comes from the GGG `zenaz` Earth–Sun and site velocity
  calculation evaluated at the OPUS timestamp. [GGG Doppler calculation](https://github.com/TCCON/GGG/blob/c00c09d28e934f3702611daad0e0fff29b0e9108/src/create_runlog/create_runlog.f#L176-L186)
- The example builds a signed, detector-centered sinc in wavenumber using the
  OPUS maximum optical path difference of 44.9878 cm. It approximates
  aperture broadening with a symmetric boxcar, truncates the wings at
  ±0.45 cm⁻¹ with a Connes taper, and normalizes each response row. The
  measured spectrum retains its original sampling and its OPUS SNR sets a
  uniform nominal fit weight. The OPUS spectrum is zero-filled, so adjacent
  channels can have correlated errors. Interpret the diagonal-noise posterior
  uncertainties as nominal.

The example is a direct-Sun spectral fit. The GGG comparison spans its full
80 cm⁻¹ window and uses GFIT spectroscopy and instrument treatment, including
line-shape refinements used for the calibrated network product.
[TCCON GGG2020 methods](https://doi.org/10.5194/essd-16-2197-2024)

## Result for the benchmark observation

The fit converged over 1,328 detector samples. It returned a CO₂ profile
scale of **0.99341**, equivalent to **379.27 ppm** for the example's
**381.79 ppm** prior. The residual RMS was **0.210%** of the peak measured
radiance in the example interval. With the same prepared scene, Float64 CPU
and NVIDIA results agreed to within 3.7 × 10⁻¹⁴ in every fitted state.
