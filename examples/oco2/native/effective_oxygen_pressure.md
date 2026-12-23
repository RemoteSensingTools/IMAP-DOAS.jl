# Effective O₂ reflecting pressure for the 770 nm radiance fit

The ordinary `reflector_pressure` state integrates the fixed gas profiles
down to the fitted reflecting boundary at or above the measured Met
surface. The optional `effective_oxygen_path_pressure` state also permits
an excess dry O₂ optical path at the surface. This reproduces the
golden model's extra absorption coordinate while keeping the reference
atmosphere, Met pressure and physical gas columns intact.

The fitted pressure carries known biases of several hPa, for example from
surface fluorescence, Rayleigh scattering and the O₂ table. Read
[known limits and biases](../../../docs/src/limits.md) before you compare it with a
surface pressure.

Add `--effective-oxygen-path` to the [mission staging command](README.md)
to configure the option. The stager writes the following `pressure770`
state. The corresponding Julia policy is
`ReflectorPressure(EffectiveOxygenPath(1.3))`.

```toml
[states.pressure770]
kind = "effective_oxygen_path_pressure"
unit = "hPa"
lower = 100.0
maximum_pressure_factor = 1.3
step = 1.0

[states.pressure770.prior]
kind = "gaussian"
center = { source = "scene_field", path = "prior_mean/pressure770", unit = "hPa" }
uncertainty = { source = "specified", value = 300.0 }
reason = "Use the measured Met surface as the reference for the extra optical path."
```

The upper fit bound is the smaller of the configured absolute state
upper bound and `maximum_pressure_factor × Met surface pressure`. With
the recipe above the factor sets the bound, and the measured surface
sets the prior center. The opt-in applies to a non-scattering window
with fixed O₂ from an ABSCO table with a zero foreign-broadener node.
It also accepts fixed H₂O in the [modern SIF recipe](modern_sif_recipe.toml).
The slab continues the deepest Met layer below the surface: it has that
layer's dry air per hPa, and with it the layer's humidity and local gravity.
It uses the ABSCO cross section at the
measured surface pressure and the layer's temperature, with the foreign broadener
set to zero. Its optical depth at pressures higher than Met is proportional
to the pressure increment. Fixed H₂O is
integrated to the reflector within the physical atmosphere and stays at the
full Met column for trial pressures higher than the surface pressure. The
integration applies the same reflected
incident and viewing air masses as the physical profile. A configured
surface emitter, including a surface potassium line, uses the full physical
Met gas column on the viewing leg. This holds whether the effective
reflector is above or below the Met pressure. This models gas attenuation
only. A fitted pressure below Met does not characterize the transmission
of the intervening cloud or smoke. Slab calculation requires the surface
pressure and temperature to be within
the corresponding ABSCO axes. The run records rejected slots with
`effective_oxygen_spectroscopy_outside_table`.

The fitting group keeps `surface_pressure_hpa` as measured Met pressure.
It records `reflector_pressure_policy`, fitted
`effective_oxygen_pressure_hpa`, nonnegative
`effective_oxygen_excess_pressure_hpa` and
`effective_oxygen_pressure_upper_hpa` separately. The recipe snapshot
records the requested factor, and the prior trace records the measured
center and realized bound. Effective pressure is a spectroscopic path
coordinate. The mission L2H bridge accepts the audited effective state
in the native 770 nm recipe, carries measured Met pressure separately,
and applies its configured Raman pressure validity and quality flags.
An effective O₂ window with a surface emitter records the additional
`effective_oxygen_surface_emission_path` value `physical_met`. The L2H
bridge checks this value before publishing the surface D1 diagnostics.

For the 128 land slots of the [April seasonal trial](mission_seasonal.md),
the two native fits retained identical 758 nm output, measured detector
channels, masks and Met pressures. With 116 joint good 770 nm fits, the
95th-percentile absolute SIF difference from golden was 0.40880
mW m⁻² sr⁻¹ nm⁻¹ with the physical cap and 0.09046 mW m⁻² sr⁻¹ nm⁻¹ with
the effective coordinate. For the 88 capped native fits whose golden
reflectors exceeded Met, the median signed SIF difference changed from
−0.18790 to +0.01908 mW m⁻² sr⁻¹ nm⁻¹. The 24 paired interior controls
had essentially the same differences under both policies. These SIF
values use equivalent unpolarized radiance.

The provisional L2H trial retained finite 740 nm values for all 128 land
slots under both pressure policies. Among 114 joint corrected 771 nm
pairs, the 95th-percentile absolute native-minus-golden SIF difference
was 0.43520 mW m⁻² sr⁻¹ nm⁻¹ with the physical cap and 0.08190 mW m⁻² sr⁻¹
nm⁻¹ with the effective oxygen path.

The April water block at frames 7467–7470 checks the Raman limit on
32 measured slots. The physical fit yields 32 finite 740 nm values.
The effective fit retrieves 10 pressures above 1050 hPa. All 10
receive the Raman-unavailable flag and fill 740 nm, leaving 22 finite.
The golden product has 19 pressures above 1050 hPa and three missing
pressures in these slots, with 10 finite 740 nm values.

## Full orbit 37333a

The July 8, 2021 run used all 9,432 L1B slots with the effective
pressure policy and fixed golden detector selections. The native reader
admitted 7,540 slots, limited 1,883 by solar zenith angle, and recorded
nine L1 quality exclusions. The physical pressures of all admitted
slots matched the cited Met record. Measured radiance matched exactly
and the golden wavelength labels agreed within 0.083 pm.

For paired quality-zero measurements, the native-minus-golden SIF was
as follows. Radiances are equivalent unpolarized mW m⁻² sr⁻¹ nm⁻¹.

| Window | Raw pairs | Raw median | Raw absolute p95 | Corrected pairs | Corrected median | Corrected absolute p95 |
|---|---:|---:|---:|---:|---:|---:|
| 758 nm | 7,289 | +0.00138 | 0.04507 | 6,058 | +0.00163 | 0.04680 |
| 770 nm | 7,241 | +0.00402 | 0.05958 | 6,096 | +0.00471 | 0.06241 |

Native/golden median reduced χ² was 1.072/1.069 at 758 nm and
1.083/1.075 at 770 nm. Median native–golden model RMS was
0.028 and 0.065 times the measured detector noise, respectively.
Among the 7,241 paired 770 nm fits, 419 native and 999 golden
reflector estimates exceeded the physical Met pressure. The native
effective pressure was 11.70 hPa lower at the median.

Reading the same native orbit through the Level 2H writer took 42 min 50 s
before dataset and attribute handles were closed at each read. The
updated writer took 88.89 s, including startup and product validation.
Peak process memory fell from 2.87 to 1.50 GiB. All 44 output datasets and
their missing-value masks were identical.

The provisional L2H replay used the same golden-trained bias tables
for both retrievals. Finite 740 nm SIF was available on 6,201 native
and 7,016 golden soundings, with 6,146 in common. Of the 870
golden-only soundings, 448 were at solar zenith angles of at least
85°, 112 failed one native band’s retrieval quality gate, and 310 passed
both native bands with a reflector pressure below the Raman LUT’s
450 hPa limit. The one native quality-zero reflector above 1,050 hPa
set the Raman-unavailable flag and had missing corrected 740 nm SIF.

For source- and backend-matched zero-level tables, see the mission
development and holdout workflow under “Native zero-level development and holdout” in the separate `OCO2-SIF-Retrieval/docs/l2h_product.md` checkout.

The [bright-land calibration coverage check](barren_support.md) measures how far the Sahara and ocean glint holdout radiances fall outside the supported range for each footprint.
