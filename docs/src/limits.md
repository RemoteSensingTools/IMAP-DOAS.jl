# Known limits and biases

Read this page before you interpret fluorescence (SIF) or the fitted reflector pressure, or compare them with another product. The formal posterior errors include none of these effects.

| Limit | Size of the effect | Most important for |
|---|---|---|
| [SIF is fitted as if nothing absorbed it](#Fluorescence-is-not-re-absorbed) | Per 1 % of real SIF: pressure +4 hPa, 771 nm SIF 1 % too low | Vegetation |
| [No Rayleigh scattering](#Rayleigh-scattering-is-missing) | Pressure −27 hPa at albedo 0.10 to +4 hPa at 0.50 | Dark surfaces |
| [O₂ table read linearly in temperature](#The-oxygen-absorption-table) | Pressure 0.9–1.4 hPa too low | Every sounding |
| [O₂ table without NASA's empirical factor](#The-oxygen-absorption-table) | Pressure 1.7 hPa higher than with the factor | Comparison with NASA's Level 2 |
| [Plane-parallel air mass](#Air-mass-at-low-sun) | Solar path 3 % too long at 80°, 11 % at 85°; pressure −9 hPa at 80° | Low sun |
| [Labels 757 and 771 nm](#The-labels-757-and-771-nm) | SIF refers to 758.7 and 769.95 nm | Comparison of SIF products |
| [SIF zero level](retrieval.md#Fitted-continuum) | Offset of 1.5–2.2 % of the continuum | Every SIF value |
| [Detector noise is correlated](#Posterior-errors-are-too-small) | Real random error 10–20 % above the posterior σ | Averages and significance tests |

SIF in percent means percent of the continuum radiance. "Pressure" is the reflector pressure fitted near 770 nm by the [modern SIF recipe](../../examples/oco2/native/modern_sif_recipe.toml). Unless a section says otherwise, the numbers come from clear land soundings of OCO-2 orbit 58704a (15 July 2025) at solar zenith angles of 17° to 33°, viewed near nadir. They show the size and sign of each effect. They are not corrections.

## Fluorescence is not re-absorbed

The recipes use `emission = "apparent"`: SIF is a constant added at the sensor. This is a deliberate choice for now. Real SIF leaves the surface, and O₂ and H₂O absorb part of it on the way up. Less SIF therefore reaches the sensor inside the O₂ lines than the fit adds there. The fit raises the pressure to deepen the lines again.

We added absorbed surface SIF to a simulated spectrum and retrieved it.

| True SIF | Change of the fitted pressure | Fitted 771 nm SIF |
|---:|---:|---:|
| 0.5 % | +1.9 to +2.0 hPa | 0.495–0.496 % |
| 1 % | +3.7 to +4.0 hPa | 0.989–0.992 % |
| 2 % | +7.5 to +8.0 hPa | 1.978–1.984 % |

The range covers two soundings (frame 4181 footprint 7 and frame 5590 footprint 8). At 757 nm, where O₂ absorbs little, the loss is about 0.4 %. A constant offset without absorption, such as the zero level, changes the pressure by less than 0.001 hPa.

`emission = "surface"` includes the absorption on the way up. It works in radiance-space windows. The 757 and 771 nm windows of the modern recipe fit log radiance and do not accept it.

## Rayleigh scattering is missing

The model follows direct sunlight only. Air molecules also scatter light, about 2.4 % of a vertical beam at 770 nm. Some photons return before they reach the surface and cross less O₂. This lowers the fitted pressure, most over dark surfaces. Others bounce between surface and air and cross more O₂. This raises it, most over bright surfaces.

| Surface albedo | Pressure, sun at 17° | Pressure, sun at 33° | 771 nm SIF |
|---:|---:|---:|---:|
| 0.05 | −56 hPa | −55 hPa | +0.07 to +0.09 % |
| 0.10 | −27 hPa | −26 hPa | +0.05 to +0.06 % |
| 0.20 | −10 hPa | −9 hPa | +0.04 to +0.05 % |
| 0.30 | −3 hPa | −3 hPa | +0.04 % |
| 0.40 | +1 hPa | +2 hPa | +0.04 to +0.05 % |
| 0.50 | +4 hPa | +5 hPa | +0.04 to +0.05 % |

The simulated spectra contain single Rayleigh scattering over a Lambertian surface, without polarization and aerosol, for the same two soundings. A cruder treatment of the diffuse light moves the pressure by up to 6 hPa at albedo 0.50, so trust the trend more than the sign at high albedo. Aerosol and thin cloud scatter too, and the model omits them as well.

## The oxygen absorption table

Two properties of the ABSCO v5.2 O₂ table affect every fitted pressure. For scale, a 1 % larger O₂ optical depth lowers the pressure by 3.2–3.8 hPa.

- **Temperature.** The table has a node every 10 K, and the model interpolates linearly between them. Compared with a cubic interpolation this makes the O₂ optical depth 0.2–0.3 % too large and the pressure 0.9–1.4 hPa too low (five soundings, independent forward model).
- **Empirical factor.** NASA's own Level 2 retrieval multiplies the O₂ table by 1.0048. This is an empirical tuning that reduces the bias of its surface pressure, documented for the B10 retrievals with table v5.1. The v5.2 O₂ table is identical to v5.1, so it does not contain the factor. IMAP-DOAS uses the table as distributed, without the factor. With it, the pressure of four measured soundings falls by 1.5–1.8 hPa and SIF stays the same. Whether to apply it is undecided. (OCO-2 and OCO-3 Level 2 Full Physics ATBD, OCO D-55207, Version 2.0 Rev 3, p. 19.)

## Air mass at low sun

The default `[oco] geometry = "plane_parallel"` uses 1/cos of the zenith angle for each leg and accepts all solar zenith angles below 90°. The atmosphere is curved, so the real path is shorter. Compared with the Kasten–Young formula, which describes a curved, refracting atmosphere, the solar leg is too long and the fitted pressure too low.

| Solar zenith angle | 60° | 70° | 75° | 80° | 84.5° |
|---|---:|---:|---:|---:|---:|
| Excess of 1/cos | 0.3 % | 0.7 % | 1.3 % | 3.1 % | 9.6 % |
| Change of the fitted pressure | −0.6 hPa | −2.2 hPa | −4.0 hPa | −8.8 hPa | −23 hPa |

The pressures are medians of 64 measured soundings of orbit 58704a per column, fitted with both formulas. The excess reaches 11 % at 85° and 47 % at 88°. The fits still converge and are accepted. SIF changes by less than 0.01 %. `geometry = "oco_v42_4"` uses Kasten–Young and rejects solar zenith angles of 85° and more. The [modern run template](../../examples/oco2/native/modern_sif_run.toml) selects it.

## The labels 757 and 771 nm

`757` and `771` are names of windows, inherited from the operational product. In the modern and historical recipes, SIF is the fitted fraction times the continuum at the middle detector pixel of the window.

| Label | Window | Reported pixel | Its wavelength, footprints 1–8 of orbit 58704a |
|---|---|---:|---|
| 757 nm | 758.12–759.25 nm | 64 | 758.72–758.75 nm |
| 771 nm | 769.55–770.35 nm | 807 | 769.94–769.97 nm |

The historical 757 nm recipe reports pixel 61, which lies 0.05 nm lower. The third window of the modern recipe (771.08–772.30 nm) reports at 771.405 nm, inside its range.

Use 758.7 and 769.95 nm when you compare with a product, a model or a ground instrument that reports SIF at a stated wavelength, or when you scale SIF to 740 nm. For example, if SIF falls by a factor of 1.5 from 757 to 771 nm, the value at 757 nm is 5 % higher than the one reported under that label, and the value at 771 nm is 3 % lower. The operational IDP and Lite products use the same labels for the same windows, so no such step is needed there. For a polarization factor of two and the photon energy of the conversion to mW, see the [product guide](products.md#Columnar-products).

## Posterior errors are too small

The fit treats the noise of the detector pixels as independent. In the L1B, neighbouring pixels share part of their noise: their correlation is 0.17–0.19 in the three SIF windows. SIF and pressure depend on groups of neighbouring pixels, so their real random error is larger than the posterior σ.

We compared the scatter between successive frames with the posterior σ in the most uniform tenth of the scenes of two orbits.

| Scatter divided by posterior σ | 757 nm SIF | 771 nm SIF | Pressure |
|---|---:|---:|---:|
| 58704a, 2025 | 1.10 | 1.11 | 1.15 |
| 34792a, 2021 | 1.17 | 1.17 | 1.20 |

A synthetic orbit with independent noise gives 1.00, so the solver's σ is right for the noise it assumes. Increase σ by 10–20 % when you need the random error of a sounding.
