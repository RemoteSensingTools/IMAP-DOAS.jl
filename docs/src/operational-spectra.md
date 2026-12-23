# Persistent solar and gas tables

Keep Julia packages and the setup Git repository under `~/code/gitHub`. The setup repository holds a science recipe, a run template, build settings and a checksum manifest. Put local source bindings in its ignored `sources.local.toml`. Raw ABSCO distributions live under `~/data/absco`. The setup places observation pairs under `~/data/imap-doas/inputs`, reusable tables under `artifacts`, and retrieval outputs under `products`.

## Solar spectrum

Use AtmosphericAbsorption to synthesize an atlas at installation time. For example, this builds the 771 nm band of the local four-window setup. All wavelengths below are vacuum nm. The disk parameter is the observed fraction of the solar diameter.

```julia
using AtmosphericAbsorption
atlas = generate_solar_transmission("20240731", 768.5, 771.5, 1.0;
    coordinate=:wavelength_nm, spacing=0.00025, linelist="solar_merged.108.gz")
save_solar_transmission("solar771.tsv", atlas)
s = load_solar_transmission("solar771.tsv")
s(770.0)
```

Give the retrieval recipe one file per band. Each file must cover the full fine instrument grid at every allowed Doppler shift, detector calibration and solar stretch. Files can use either native wavenumber or wavelength. IMAP-DOAS checks coverage and source identity and records the file digests in the product.

```toml
[solar]
source = "solar_spline"
files = ["../artifacts/solar/fluorescence_757nm.tsv",
         "../artifacts/solar/fluorescence_771nm.tsv",
         "../artifacts/solar/weak_co2_band.tsv",
         "../artifacts/solar/strong_co2_band.tsv"]
```

The retrieval evaluates the saved cubic spline on the scene's solar rest grid. The high-resolution radiance still resolves the solar–telluric product before applying the line-spread function. Solar knot spacing and radiance integration spacing control different errors.

## Gas cross sections

Stage one multi-state ABSCO slice for each gas and set `source = "absco"` and `file` under `[spectroscopy.GAS]`. Read the slice with `read_absco(…; exact_wavenumbers=true)`, as the staging scripts under `examples/` do. The default rounds the node wavenumbers to Float32, which shifts the lines. IMAP-DOAS loads the saved pressure, temperature and broadener tables once per run. Each sounding supplies its own thermodynamic interpolation weights, gas columns, Doppler correction and path geometry.

For a standalone calculation, select a continuous band from the persisted LUT. This example assumes a table with weak-band CO₂ coverage and H₂O broadening. The broadener coordinate is the wet H₂O mole fraction.

```julia
using AtmosphericAbsorption
lut = load_absco_lut("CO2.jls")
co2 = generate_absorption_cross_section(lut, 1597.0, 1606.0)
σ = co2(800.0, 280.0; vmr=0.01)  # hPa, K
σ([1600.3, 1600.4])               # cm² molecule⁻¹
```

Regenerate the affected tables when the source data or preparation settings change. To reopen the pinned reference setup, run `setup.jl verify` with the setup directory as its second argument. The setup README gives the build and retrieval commands.

## Footprints and precision

The native OCO reader uses the granule's dispersion and measured ILS for each footprint and window. Multiple frames share that calibration. Sounding-specific masks, wavelength shifts and along-track prior history still follow acquisition order. A new granule loads its own calibration.

Use Float64 for four-window cloud screening. In a 512-slot replay of OCO-2 orbit 58704a the CPU and CUDA Float64 fits agreed on every cloud category. Working Float32 changed 42 categories on CPU and 69 on CUDA. Keep each sounding's atmospheric interpolation weights as well. On the same orbit, substituting a neighboring footprint's pressure and temperature changed some strong-band modeled spectra by more than one detector-noise standard deviation RMS.

### Float32 on the L40S

Stage the fine CO₂ and H₂O tables once from their original wavenumbers. Absolute Float32 wavenumbers around 6,250 cm⁻¹ introduce errors comparable to a fraction of the fine table spacing. AtmosphericAbsorption can retain the original coordinates on the host and send each spectral interval and interpolation fraction to the GPU as `Int32` and `Float32`. The cross sections, pressure and temperature interpolation, forward model and solver then use Float32 on the device.

```julia
using AtmosphericAbsorption
lut = load_absco_lut("CO2-reference.jls"; FT=Float32, exact_wavenumbers=true)
save_absco_lut("CO2-l40s.jls", lut)
```

The conversion needs a table saved with Float64 wavenumbers. Point the existing `[spectroscopy.CO2]` file setting at this saved table and repeat for H₂O. In the run TOML, use `backend = "cuda"` and `precision = "Float32"`. An input whose original wavenumbers were already rounded cannot recover them by conversion to Float64. The heritage O₂ table retains its native sampling.

On 111 weak-band OCO-2 fits that converged with CPU Float64 and with both GPU table variants, retaining the original coordinates reduced the 95th-percentile absolute XCO₂ difference from 0.258 to 0.027 ppm. The corresponding modeled-radiance RMS difference fell from 0.137 to 0.0053 detector noise standard deviations. The corrected weak-band retrieval still reported `no_descent` on 14 of 128 attempted fits. Carry the fit status into downstream screening.

### Archived ABSCO subcolumn optics

Native OCO-2 runs can request direct device accumulation of the archived
subcolumn optical depths using the following top-level run TOML settings.

```toml
backend = "cuda"
precision = "Float32"
layer_optics = "archived_absco_subcolumns"
```

For a composed recipe, pass `layer_optics=ArchivedAbscoSubcolumnOptics()` to
`Run`. The default is `"full_layers"` (`FullLayerOptics()`). The opt-in mode
uses the same sounding pressure, temperature, humidity, gas columns, subcolumn
masks, and buffered rest-frame wavelength grid, then transfers the summed
optical depths to the host. The forward model still applies the sounding's
telluric and solar Doppler offsets. Prepared profile diagnostics retain the
physical layer data.

The device path applies only to native archived OCO atmospheres, non-scattering
windows with archived gas subcolumn and optional gasless shift states, and
continuous banded ABSCO tables with Float64 host wavenumbers and Float32 device
cross sections. Windows with fixed gases and incompatible tables use full layer
optics. Runs with previous-accepted priors use full layer optics for the entire
sequence. The product global attribute `layer_optics_requested` records the requested
mode. The direct sum changes Float32 rounding, so fits near a convergence or
science threshold can differ between modes.

### Batched layer sums on CUDA

```toml
backend = "cuda"
precision = "Float32"
layer_optics = "batched_layer_sums"
```

For a composed recipe, pass `layer_optics=BatchedLayerOptics()` to `Run`. With
`sounding_batch_size` above one, an eligible window skips the layer
spectroscopy during preparation. Each sounding still reads and validates its
own pressure, temperature, broadener and gas-column profiles, and its own
Doppler-shifted absorption grid. Rejections raised on the host, such as an
empty archived subcolumn, still reject only that sounding with the same status. For each gas, preparation keeps the
per-layer columns weighted by each state's layers or mode, and the layers no
state claims for the fixed depth. Each sounding's ABSCO interpolation weights
are summed over its layers at the table's (p, T, broadener) nodes. Each
absorption sample's spectral stencil (the recipe's `absco_interpolation`:
two node weights for linear lookup, four for Catmull–Rom) is computed from
Float64 wavenumbers on the host and stored in the table's value type. The
stacked solve then evaluates every sounding in one kernel per
gas, writes the fixed and per-state optical depths straight into the design,
and fails like the host path if one is not finite.

Under a fitted reflecting boundary (`reflector_pressure`, also as an
effective O₂ path) every Met layer of a fixed gas becomes a column of its own,
weighted by its layer column, and the effective path adds its dry O₂ slab
below the surface as one more O₂ layer: at surface pressure, the lowest Met
temperature and zero foreign broadener, with the column of the path between
the surface and the slab bottom. The device builds each full layer depth
`τ_k` once per batch from the same inputs, table and spectral scheme as the
host builds it layer by layer, equal to Float32 rounding (about 10⁻⁷), and the
forward model cuts them at the fitted pressure at every iteration (see
`add_optical_depth` for `PressureTerm`). The edges and the layer curvature
(`optical_depth_quadratic/<gas>`) are read on the host as before. A slab that
is negative anywhere rejects its sounding as
`negative_effective_oxygen_optical_depth`, as in host preparation. The batch
evaluates all slabs once before fitting (`screen_deferred_scenes`) and
replaces only the failing scenes. The check uses the Float32 device value, so
a slab within rounding of zero can be rejected by one path and kept by the
other.

Eligible windows are non-scattering, fit one spectrum per sounding, and take
every gas from an ABSCO table (`batched_layer_provider`). Other windows, CPU runs and runs fitted one
sounding at a time (batch size one or `previous_accepted` states) keep full
host layers. A scene fitted outside a stacked solve
evaluates its sums for that one sounding first. A new provider or layer
optics joins by adding methods for `batched_layer_provider`, `layer_sum_gas`
and `accumulate_layer_sums!`, or for `defers_layer_sums`. Another state kind
that moves a pressure boundary joins with a `deferred_reflector` method, and
a layer beyond the Met surface with `virtual_reflector_layer`,
`virtual_layer_count`, `add_virtual_layer!` (deferred sums) and
`add_virtual_layer_depth!` (host layers) methods for its layer type; the
host fill currently writes a single virtual layer.
