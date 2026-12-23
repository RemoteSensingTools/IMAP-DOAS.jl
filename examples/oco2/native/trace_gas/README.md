# Continuum degree in the OCO-2 trace-gas windows

The archived B11.2 IDP spectra for orbit 58704a, footprint 4, span 245 detector centers at 1597.944–1605.918 nm (weak CO₂) and 283 at 2047.663–2059.883 nm (strong CO₂). The [one-nanometer example](../README.md) checks native ingestion. This example uses the wider IDP intervals for three land soundings, frames 2348, 4189 and 5305. All three have 241 usable weak-band channels and 280 usable strong-band channels after masking.

From the package root, stage the native files with the original AER ABSCO 5.2 directory and Toon solar list, then run the two degree scans.

```sh
julia --project=examples/oco2/native -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/oco2/native examples/oco2/native/trace_gas/stage.jl \
    "$L1B" "$MET" "$ABSCO_DIR" "$TOON_FILE" my-trace-gas
for band in weak strong; do
    julia --project=examples/oco2/native examples/oco2/native/trace_gas/check_degree.jl \
        "my-trace-gas/$band/native_run.toml" "my-trace-gas/$band/degree-study"
done
```

The model fits independent CO₂ and H₂O profile scales and a common wavelength offset in each band. It uses the measured ILS, Met humidity and wet-broadened ABSCO tables. The uniform dry CO₂ prior is 379.01358 ppm, the archived prior column divided by the dry-air column for frame 5305. Each trial prepares the soundings with its own recipe and uses the same priors, masks and 0.002 nm fine grid. The multiplicative reflectance continuum is a degree 0–6 Legendre series applied before ILS convolution. Degree 2 has three free coefficients.

For each degree, the script fits all usable channels, then refits five times with alternating eight-pixel blocks withheld. Each usable pixel is scored once by a fit that excluded its block. The validation statistic is the RMS of (measurement − prediction)/σ over these pixels. Failed folds yield an unavailable RMS. The per-sounding `degrees.tsv` also reports reduced χ², gas columns expressed as dry mole fractions, and the formal XCO₂ uncertainty. Per-degree spectra include the measurement, full-fit spectrum and held-out predictions.

The historical prelaunch IMAP-DOAS description specifies quadratic reflectance, wavelength calibration and a separate solar-relative shift. This test only varies the continuum and uses one wavelength offset. The archived product identifies the operational parameter filenames, but its outputs alone do not establish the exact B11.2 polynomial basis. [Historical IMAP-DOAS ATBD, §2.1](https://docserver.gesdisc.eosdis.nasa.gov/public/project/OCO/IMAP_OCO2_ATBD_prelaunch.pdf#page=5)

## Results on three soundings

All 42 full fits and 210 validation fits converged. Frame 4189 has the brightest weak- and strong-band continua and the largest noise-normalized prediction errors. Pooling all held-out channels within each band gives the following RMS in channel σ.

| Legendre degree | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weak CO₂ | 3.156 | 2.470 | **2.426** | 2.470 | 2.486 | 2.536 | 2.495 |
| Strong CO₂ | 3.539 | 2.955 | 2.862 | 2.883 | 2.806 | **2.760** | 2.766 |

Changing the weak-band continuum from linear to quadratic raises XCO₂ by 1.44–1.79 ppm across these scenes. In the strong band, changing degree 2 to 5 lowers the pooled prediction RMS by 3.6% and changes XCO₂ by less than 0.12 ppm. Degree 2 is the weak-band baseline; degree 5 is worth testing in strong CO₂ over independent orbits and scene types. Neither band reaches the nominal channel noise in this sample.

## Surface check on four orbits

The [surface sample](surface_sample.csv) lists 39 additional nadir soundings, all footprint 4 and 100% land in L1B. Group labels come from a 2018 MODIS IGBP fractional cover grid (1/12°) with at least 60% cover in the group. The groups are forest (IGBP 1–5), shrubland (6–7), savanna/grassland (8–10), cropland and cropland mosaics (12, 14), and barren land (16). Selection required probably or very clear IDP cloud flags, successful archived fits in both bands, valid meteorology and usable native radiances. Soundings were sampled from geographically separated map cells where available. No fitted continuum score entered selection. To repeat the scan, set the L1B, Met and frame list for each orbit in its run TOML. Keep the two staged ABSCO tables per band, priors and detector configuration fixed.

Orbits 50142a, 56244a and 57394a supply 28 soundings independent of the original orbit. There are six per group except forest (four). Comparing degree 5 with degree 2 separately within each sounding, median held-out RMS **fell by 2.29% in strong CO₂** (24 of 28 improved) and **rose by 1.83% in weak CO₂**. For the 18 soundings where the IDP categorical label also belongs to the MODIS group, the corresponding changes were −2.29% and +1.76%. The median absolute change in strong-band XCO₂ was 0.11 ppm, with a maximum of 0.83 ppm. The 11 additional soundings from the original orbit gave the same direction in both bands. All 546 full fits and 2,730 validation fits converged. These tests measure spectral prediction on clear nadir land; XCO₂ accuracy requires a separate reference.

Both gases use the original `co2_v52.hdf` and `h2o_v52.hdf` distribution with all three H₂O broadener nodes (0, 3 and 6% moist-air mole fraction). The B11.2 IDP metadata for 58704a identifies v5.2.0 band-specific IMAP lookup files. The local HDF interpolation has not been benchmarked against the archived processor’s binary tables.

## Compare weak-CO₂ profile parameterizations

Stage the weak window as above. Set `oco.frames = [2101, 3836, 4972, 6062]`
and `oco.footprints = [4]` in the staged weak run TOML for orbit 58704a.
These are savanna/grassland, barren, cropland and forest soundings from
the [surface sample](surface_sample.csv). Run the comparison from the
package root, with the staged inputs and new output directory outside the
checkout.

```sh
julia -t 8 --project=examples/oco2/native examples/oco2/native/trace_gas/compare_profiles.jl \
    my-trace-gas/weak/native_run.toml my-trace-gas/weak/profile-comparison
python examples/oco2/native/trace_gas/plot_profiles.py \
    my-trace-gas/weak/profile-comparison/spectra.csv 2025071511093134 \
    my-trace-gas/weak/profile-comparison/weak-co2-spectra.png
python examples/oco2/native/trace_gas/plot_vertical_profiles.py \
    my-trace-gas/weak/profile-comparison/vertical_profiles.csv 2025071511093134 \
    my-trace-gas/weak/profile-comparison/weak-co2-vertical.png
```

The public `compare_models` API fits the same radiances, masks, ABSCO,
Toon, ILS, Met geometry, H₂O and shift settings, and quadratic Legendre
continuum with three choices for CO₂. The layer model uses pressure edges
at 0, 350, 700 and 1100 hPa and an illustrative covariance of fractional
VMR perturbations. All models share a 10% standard deviation for the
uniform perturbation. The three-layer covariance adds pressure-bin tilt
and curvature modes with 4% and 1.5% standard deviations. The two-EOF fit
retains the leading uniform and tilt modes.

All 12 fits converged with the same 241 usable detectors per sounding.
The largest reduction in noise-normalized RMS from column to layers was
0.0043 (0.24%). Layers changed XCO₂ by −0.45 to +1.11 ppm on these four
soundings. The table summarizes posterior quantities by model.

| CO₂ parameterization | Total DOFS | CO₂ DOFS | Formal XCO₂ 1σ (ppm) |
| --- | ---: | ---: | ---: |
| Uniform column | 6.00 | 1.00 | 0.27–0.64 |
| Three correlated layers | 6.63–6.94 | 1.63–1.94 | 0.50–1.08 |
| Two leading EOFs | 6.62–6.90 | 1.62–1.90 | 0.46–1.05 |

`summary.csv` gives per-sounding RMS, χ², degrees of freedom and
XCO₂. `spectra.csv` gives measured and modeled radiances, residuals,
noise and masks in detector order. `vertical_profiles.csv` gives dry
reference and posterior VMR in ppm on the common native pressure grid.
Its 1σ values are the square roots of the diagonal of the propagated
profile covariance. This is an in-sample comparison
under one prior covariance and one orbit. There is no independent
vertical-profile or XCO₂ reference in the study.

### Surface and prior-covariance check

Use one staged weak-band run TOML for each orbit in
[surface_sample.csv](surface_sample.csv). Point each run at the same staged
weak recipe and its orbit's L1B/Met files. Set `oco.frames` to the listed
frames for that orbit and keep footprint 4, the 210–454 detector interval,
and the quadratic continuum. The sensitivity run fits the three models
above and two alternatives that halve the shape-mode prior standard
deviations to 2% for tilt and 0.75% for curvature. The uniform 10% prior
standard deviation is shared across all models, so only one column fit
is needed per sounding.

```sh
example=examples/oco2/native/trace_gas
julia -t 6 --project=examples/oco2/native "$example/compare_profiles.jl" \
    --shape-sensitivity "$RESULT" "$RUN_50142" "$RUN_56244" "$RUN_57394" "$RUN_58704"
python "$example/summarize_surface_profiles.py" "$RESULT" "$example/surface_sample.csv"
```

The second command checks the sounding IDs, frames and footprints against
the catalog, then writes `paired.csv`, `surface_summary.csv`,
`surface_contrasts.png`, `example_spectra.png` and `example_profiles.png`.
The example figures use the sounding whose baseline three-layer fit shifts
XCO₂ furthest from the uniform-column fit.

All 195 fits converged across the 39 soundings. Every fit used the same 241
channels, with pixels 229, 242, 271 and 313 masked. Median column-fit residual
RMS was 1.95 times the reported channel noise. Three layers lowered paired
RMS by a median of 0.08% and two EOFs by 0.07%. The median improvement with
either tighter prior was 0.05%.

| CO₂ model | Median total DOFS | Median CO₂ DOFS | Median formal XCO₂ 1σ (ppm) |
| --- | ---: | ---: | ---: |
| Uniform column | 6.000 | 1.000 | 0.416 |
| Three layers | 6.820 | 1.820 | 0.728 |
| Two EOFs | 6.803 | 1.803 | 0.703 |
| Three layers, tighter | 6.510 | 1.510 | 0.622 |
| Two EOFs, tighter | 6.504 | 1.505 | 0.609 |

The baseline three-layer fit changed XCO₂ by −1.33 to +2.23 ppm relative to
the column fit. The following values are medians of within-sounding changes.
Barren soundings added the most CO₂ information, and forest soundings had
the largest median increase in formal column uncertainty.

| Surface | Soundings | RMS change (%) | CO₂ DOFS added | XCO₂ change (ppm) | 1σ change (ppm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 6 | −0.063 | +0.624 | +0.385 | +0.546 |
| Shrubland | 6 | −0.087 | +0.824 | +0.565 | +0.315 |
| Savanna/grassland | 9 | −0.131 | +0.750 | +0.472 | +0.363 |
| Cropland | 9 | −0.075 | +0.820 | +0.310 | +0.310 |
| Barren | 9 | −0.022 | +0.938 | +0.121 | +0.233 |

Tightening the shape prior moved XCO₂ by a median absolute 0.22 ppm for
three layers and 0.21 ppm for two EOFs. The median per-sounding maximum
absolute change on the native pressure grid was 2.11 and 1.87 ppm,
respectively. The example figures use cropland sounding 2025041612091604.
These are in-sample fits with nominal L1B noise and unequal surface samples
across dates and orbits. Independent vertical-profile or XCO₂ measurements
would be needed to evaluate accuracy.
