# Products

A run writes one columnar product per output path: one variable per
quantity, one row per acquisition slot. `run_retrieval` returns its path. The
run TOML `[product]` table chooses its format and content; without it the run
writes an uncompressed netCDF classic file in the CDF-5 variant, without
spectra or per-row prior trace (`IMAPDOAS.default_product()`).

```toml
[product]
format = "netcdf"            # netcdf (CDF-5, default) | netcdf4 | zarr
compression = "none"         # none | deflate1 | deflate1_shuffle (netcdf4); zstd1 | zstd1_noshuffle | lz4 | lz4_bitshuffle (zarr)
spectra = "none"             # none (default) | sampled | all
spectra_every_nth_frame = 100
spectra_chi2_threshold = 2.0 # reduced chi2
spectra_triggered_cap = 1000 # sampled: failed / high-chi2 spectra kept per product
batch_rows = 256
writer_tasks = 4
omit = ["prior_trace"]       # optional content to leave out (default shown; [] keeps everything)
covariance = "packed"        # packed (lower triangle) | full (diagnostic products)
violation_soundings = false  # debugging: also record the rows and sounding IDs behind schema violations
[product.pixel_capacity]     # detector pixels per window, where the input does not fix them
# red = 120
```

The choices are parsed once into types (`ColumnarOutput{F,P}` with a
`RetrievalIO` format `F` and a spectra policy `P`). In Julia, pass one to
`Run`: `Run(model; scene, output, product=ColumnarOutput(IMAPDOAS.RetrievalIO.CDF5(); omit=()))`
writes CDF-5 and keeps the prior trace. An unsupported combination fails when
the run file is read: CDF-5 has no compression, netCDF-4 cannot store Blosc
codecs, and the zstd filter is used only if netCDF-C has the HDF5 plugin.

## Exit status of a run

`bin/imap-doas run FILE.toml` prints the path of the product on standard output and the number of
soundings, of soundings with a fit and of soundings with an accepted fit on standard error. A batch job can read
the outcome from the exit status:

| Exit status | Meaning |
|---|---|
| 0 | The product is written and holds at least one accepted fit. Rejected soundings are normal. |
| 1 | Error. After a schema violation (see below) the product is kept, after any other error there is none. |
| 2 | The product is written, but no fit in it was accepted. `status` and `<group>__status` say why. |

An error in the input, such as a wrong key or a missing file, prints its message only. To see where such an error arose,
run the command with `IMAPDOAS_STACK_TRACE=1` in the environment. Any other error prints its stack trace.

`product_qa` answers another question: `passed` says that every value fits its declared variable. A product
without a single accepted fit can pass.

## Products of earlier versions

Earlier versions wrote a per-sounding HDF5 product (`format = "hdf5_soundings"`);
it has been removed, and the columnar product, CDF-5 by default, is the only
product. `explain_prior`, `oco.continue_from` and `continuum_model` take a
format and read the columnar product, whose layout has schema version 2.0.0.
IMAP-DOAS no longer reads the earlier HDF5 products.

## Columnar products

A columnar product has one variable per quantity with a `sounding` dimension
(the slowest axis: last in Julia, first in C/NumPy). Row `i` (0-based
`i - 1` in NumPy) is the `i`-th acquisition slot of the run in delivery order;
`read_fit`, `continuum_model` and the `sounding_index` of `explain_prior` count
rows from 1. A row holds the fit of one spectrum; a scene file with several
observation columns in one sounding is an error before the first fit. The number of rows
is known before the run (frames × footprints of the L1B selection, or the
soundings of a scene file), so the file is preallocated and rows are written
in batches while the retrieval goes on.

### Declared before the first sounding

The whole product (every variable, its axes, element type, units, long name,
fill and encoding) is declared from the recipe, the input and the
`[product]` options by `describe_product(run, output)` before the first
sounding is fitted. Nothing is inferred from values or lengths, so products
of the same recipe and options have identical headers whatever the orbit
holds, including an orbit with no fitted sounding or no rows at all. The
global attribute `schema_sha256` (`RetrievalIO.schema_fingerprint`) identifies
the exact schema and `schema_version` its layout version.

* **Fit groups.** Every group a sounding can fit (windows linked by shared
  states, for ordinary and for fire soundings) is declared with its maximal
  state: each window's generated linear terms (continuum, SIF, potassium
  area), then the recipe states in solver order. A fire sounding that fits
  `red.potassium_area` instead of `red.sif` uses the same group and leaves
  fill at the state it did not fit; `<group>__state_fitted` (0/1 over
  `<group>__states`) says which states a row fitted. A group that a sounding
  did not fit at all has `<group>__fit_present = 0` and fill everywhere.
* **Bounds and acceptance.** `<group>__nonlinear_at_bound` over
  `<group>__nonlinear_states` is the retrieval's own bound flag
  (`flag_values` 0…3: `interior`,
  `lower`, `upper`, `undefined`; global attributes
  `nonlinear_at_bound_meanings` and `nonlinear_at_bound_margin_fraction`).
  At a bound the posterior σ, covariance and averaging kernel are local
  linearisations without meaning. `accepted` is the recipe's fit acceptance
  (`fit_acceptance_*` attributes, including `fit_acceptance_reduced_chi2_ceiling`);
  `sif_reason` says `not_accepted` where it withheld the SIF.
* **Radiance units.** Spectra, SIF amplitudes and continuum levels are in fit
  radiance units: physical radiance = stored value ×
  `<group>__continuum_radiance_scale` (the scene's `radiance_scale_photons`,
  1 when the scene has none). `<group>__radiance_scale_photons` holds the
  scale itself for soundings with detector pixels (NaN where the scene gives
  none); a scene file gives it only for photon radiance (scene contract).
  Native OCO fits and the normalized OCO-2 example use a scale in
  photons s⁻¹ m⁻² sr⁻¹ µm⁻¹. Use the continuum scale for both. SIF in
  mW m⁻² sr⁻¹ nm⁻¹ is `sif_amplitude × continuum_radiance_scale × h c / λ_ref`
  (`IMAPDOAS.sif_mw_m2_sr_nm`). Each group stores, on its window axis, the
  reference wavelength `<group>__sif_reference_nm` and the factor
  `<group>__sif_to_mw_m2_sr_nm_per_photon_radiance` = h c / λ_ref, in which
  the W → mW and µm⁻¹ → nm⁻¹ factors cancel; the `sif_amplitude` column's
  `comment` states the formula. The factor table is written only for a
  group with a window that has emission and whose input declares photon
  radiance (`radiance_units`: native OCO, or a scene file that gives the
  window `radiance_scale_photons` in every sounding); it is NaN for a window
  without emission. These are tables, not attributes: a classic
  netCDF attribute with one value reads back as a scalar, so a per-window
  attribute of a one-window group would not round-trip.
* **Polarization.** SIF in mW m⁻² sr⁻¹ nm⁻¹ and the K I line radiance
  (`potassium_area_mw_m2_sr`) are in the polarization the scene radiance
  represents (OCO L1B: one linear polarization; the total intensity of
  unpolarized SIF is twice this). Double them before comparing with a
  total-intensity product. The `sif_amplitude` comment, the conversion
  table's `long_name` and the K I `long_name` say so.
* **SIF reference wavelength.** In a radiance-space window SIF is at
  `sif_reference_nm` under the window's SIF shape. In a `log_radiance` window
  the amplitude is the continuum times the relative SIF at the reported
  detector pixel (`sif_reference_pixel`), and `sif_reference_nm` only labels
  it and sets the photon energy h c / λ of the conversion (heritage label
  convention; 757.0 and 771.0 nm in the heritage recipes lie outside their
  windows, whose centres differ in photon energy by 0.2 % and 0.1 %). The
  reported pixels lie at 758.7 and 769.95 nm on OCO-2: use those wavelengths
  when you compare with a product that states one. See
  [known limits and biases](limits.md) for this and for the biases of SIF,
  pressure and their posterior errors.
* **Names.** `<group>__<field>` for fit fields, where `<group>` is the fit
  group's window IDs joined with `+` (`fluorescence_771nm__state`,
  `weak_co2_band+strong_co2_band__chi2` for a joint group),
  `column_ratios__<id>__<field>` and `cloud_screen__<field>` for sounding
  products, plain names for sounding fields (`sounding_id`, `frame`,
  `footprint`, `status`, `quality_flag`, `is_fire`). The separator is two
  underscores; recipe IDs may contain `.`, `+` and single underscores but not
  `__` (rejected when the product is declared).
* **Axes and coordinates.** `<group>__states` (state names),
  `<group>__states_true` (second axis of averaging kernels),
  `<group>__state_pairs` (packed covariance), `<group>__nonlinear_states`,
  `<group>__windows`, `<group>__pixels` and `<group>__column_products`, each
  with a text coordinate variable of the same name. Static per-group
  variables give `<group>__state_units`, `<group>__state_kind`,
  `<group>__state_window`, `<group>__polynomial_basis`,
  `<group>__polynomial_degree`, `<group>__fit_space`,
  `<group>__sif_reference_nm`, `<group>__sif_to_mw_m2_sr_nm_per_photon_radiance`
  (where SIF converts to mW, see above) and `<group>__window_pixel_start` (0-based start of each window's pixel block).
* **Per-pixel arrays.** Each window owns a fixed block of `<group>__pixels`
  as long as its pixel capacity: the detector pixel map or `oco.pixel_ranges`
  for native OCO, the longest detector grid of the scene file, or
  `product.pixel_capacity.<window>`. `<group>__window_channel_count` gives
  the pixels a row used; the rest of the block is fill.
* **Types.** Retrieved states, priors, nonlinear values and continuum levels
  are Float64; derived values (posterior σ, covariance, averaging kernels, χ²,
  SIF σ, continuum σ, column σ) Float32; per-pixel spectra (radiance, modelled
  radiance, residual, noise) Float32 and detector wavelengths Float64; counts
  Int16/Int32; flags UInt8 0/1 with
  `flag_values`/`flag_meanings`. Labels (fit status, stop criterion, SIF
  reason, screen and ratio outcomes, scene status) are enumerations: UInt8
  codes `0…n-1` with CF `flag_values`/`flag_meanings`, 255 is fill. Text is
  static (coordinates, units, kinds) and never repeated per row.
* **Fill.** NaN for floats, the netCDF default fill for integers, 255 for
  flags and enumerations, with `_FillValue`. Identifiers (`sounding_id`,
  `frame`, `footprint`) and `row_written` have no `_FillValue`, so readers do
  not mask them; `row_written` is 0 for rows not yet written and 1 after.
* **Matrices.** `<group>__averaging_kernel` has Julia dimensions
  `(<group>__states_true, <group>__states, sounding)`, so C/NumPy reads
  `A[sounding, i, j] = ∂x̂ᵢ/∂xⱼ` (the variable's `comment` says so).
  `<group>__covariance` is the packed lower triangle in NumPy
  `tril_indices` order over `<group>__state_pairs`; `covariance = "full"`
  stores the full matrix like the averaging kernel. The global
  `matrix_convention` attribute states this. In Julia, `read_averaging_kernel`,
  `read_covariance` and `read_fit` return `M[i, j]` per row.
* **Self-description.** Every variable has `units` and `long_name`; χ² is the
  reduced χ² of the fit (`chi2`, with `dof`); global attributes follow CF-1.10
  and ACDD-1.3 (`Conventions`, `title`, `product_version`, `schema_version`,
  `schema_sha256`, `date_created`, `product_layout`, `index_convention`,
  `matrix_convention`), plus the run's provenance (recipe and source
  SHA-256s, recipe text, input hashes, the prior audit, `rows_written`, the
  spectra policy and, for walking-prior runs, the native sequence
  checkpoint). Input paths are reduced to file names; their SHA-256s identify
  the content.
* **Optional content.** `product.omit` drops whole optional content:
  `averaging_kernel`, `column_averaging_kernel`, `prior_trace`, `spike_eof`,
  `potassium_screen`, `continuum`, `detector`. Omitted content is absent from
  the schema (and the schema hash), not filled. The default omits the
  per-row prior trace (`COLUMNAR_DEFAULT_OMIT`): it is provenance derived from
  the recipe (base prior, source codes, predecessor of walking priors,
  warm-start flags), while the effective prior mean and σ, the nonlinear
  first guess, the bounds (`prior_lower`, `prior_upper`: the upper bound of a
  reflector-pressure state depends on the scene) and `nonlinear_at_bound`
  stay in the core content. Prior correlations are in the recipe
  (`recipe_toml`). `omit = []` keeps the trace.

### Quick potassium screen

With the run option `detect_potassium_emission = true`, the main table
writes one K I D1 diagnostic per sounding even with `spectra = "none"`.

| Variable | Meaning |
| --- | --- |
| `detect_potassium_emission` | 1 for a weak or strong candidate, 0 for a screened nondetection, fill for insufficient data |
| `potassium_quick_status` | 0 insufficient data, 1 not detected, 2 weak candidate, 3 candidate |
| `potassium_quick_snr` | Signed matched-filter score (area divided by its local formal uncertainty) |
| `potassium_quick_area`, `potassium_quick_area_sigma` | Apparent integrated line amplitude and formal uncertainty in fit radiance units × nm |
| `potassium_quick_lorentz_hwhm_pm` | Intrinsic Lorentz half-width of the selected template (pm, a value of the run attribute `potassium_quick_lorentz_hwhm_pm`) |
| `potassium_quick_core_pixels` | Number of usable detector channels in the line core |

The product carries every screen parameter
used as a run attribute `potassium_quick_<name>` (line center, template
widths, detector support and both threshold tiers; the two leave-one-out
thresholds keep their earlier names `potassium_quick_leave_one_out_snr` and
`potassium_quick_weak_leave_one_out_snr`; see the
[run option](recipes.md#Quick-potassium-emission-diagnostic)).

**Values that do not fit their declaration are errors.** A state the group
does not declare, more pixels than a window's capacity, an integer out of
range or an unknown status label leave fill at
that place and are counted. The run completes, writes
`schema_violation_count`, `schema_violations` (per variable counts and
examples, TOML) and `product_qa = "failed: schema violations"`, moves the
product into place and then throws `ProductSchemaViolation`;
`schema_violation_rows` counts the affected rows. With
`violation_soundings = true` the product also records the 0-based rows
(`schema_violation_row_index`) and sounding IDs
(`schema_violation_sounding_id`) of the first `VIOLATION_SOUNDINGS_CAP`
affected rows, to rerun them.

**L1B fields.** A native OCO run declares the L1B time, position and
viewing geometry of each sounding as CF variables: `time` (UTC seconds since
1970-01-01 from `sounding_time_string`, or from `time_tai93` and the leap
seconds when the L1B has no time strings; `standard_name = "time"`),
`time_tai93` (the L1B TAI seconds since 1993, leap seconds counted),
`latitude` and `longitude` with `bounds`, `latitude_bounds` and
`longitude_bounds` (the four band-1 footprint vertices along `vertices`,
counterclockwise seen from above as CF requires), `surface_altitude` (above
the geoid), `solar_zenith_angle`, `solar_azimuth_angle`,
`sensor_zenith_angle`, `sensor_azimuth_angle` (degrees, azimuths clockwise
from local north, checked against the solar position), `land_fraction`
(percent), `land_water_indicator` (`land`, `water`, `unused`,
`mixed_land_water`) and `operation_mode` (the two-letter acquisition modes
`OCO_OPERATION_MODES`; `GL` and `ND` are the ordinary science modes). For converted L1B files with a character
axis, the writer decodes each sounding code and uses the validated granule
code when the sounding entry is undecodable. That code is only a guess for
such a sounding (wrong wherever the sounding's own mode differs from the
granule's), so `operation_mode_substituted` is 1 for each of them and 0
otherwise; filter on it to keep only soundings with their own mode. The mode
affects only the `operation_mode` label and which sampled spectra are kept
(a special mode sets the `selection_reason` mask 8 and keeps the spectrum); the
retrieval, the geometry and the air mass do not use it. The
global attribute `l1b_operation_mode_substituted_soundings` counts those
soundings in the input L1B granule (0 when every entry decoded). The L1B orders the footprint vertices by instrument corner, so their handedness
on the ground flips when the nadir-mode yaw passes −90° and the slit turns
parallel to the ground track (a quarter of the footprints of orbit 58704a);
the product reverses those to counterclockwise. `latitude` and `longitude`
are the mean of the three band footprint centres, the bounds are band 1's
(band co-registration about 0.1 km). A leap-second time is stored as the
following second (POSIX time has none); `time_tai93` keeps the L1B value. Every other per-sounding variable
of the main table names `time latitude longitude` as its `coordinates`, and
`quality_flag` carries `flag_masks`/`flag_meanings` of the L1B legend
(`OCO_L1B_QUALITY_BITS`). The values are read once per orbit; the L1B fill
(−999999) is stored as fill, a dataset the L1B lacks leaves fill throughout
and is listed in `l1b_missing_datasets`, and the global `orbit` is the L1B
`StartOrbitNumber`. Scene files declare none of these variables. The L1B
fields of another instrument are a new `L1BFields` type with its
`l1b_columns` and `read_l1b` methods (`src/io/writers/l1b.jl`).

**Continuum.** Each window's fitted continuum at its reference without and
with SIF (`<group>__continuum_{no_sif,with_sif}_{radiance,normalized}` and
their σ, `continuum_wavelength_nm`, `continuum_radiance_scale`), and what
reconstructs it elsewhere: the global `continuum_windows_toml` (one TOML
table per window: polynomial basis, degree, fit space, coordinate, frame and
SIF shape) and, for detector
polynomials, `<group>__continuum_detector_reference_id` with the detector
samples `continuum_detector_nm` and `continuum_detector_id` (per pixel, so
stored with the spectra). `continuum_model(format, path, row, window)` (or
a vector of rows) rebuilds the `ContinuumModel` that `continuum_model(fit, window)`
gives for the fit in memory: a tabulated SIF shape is interpolated with the
recorded `spectral_interpolation`, and a scheme defined outside IMAPDOAS must
be passed as `spectral_interpolant` (its name must match). Uncertainties
agree to Float32 precision (the covariance is Float32). A detector polynomial
needs the row's spectra (`all`, or a `sampled` row); at the reference
wavelength prefer the stored σ (computed from the run-precision covariance); a SIF shape taken from
the scene input is not stored (`<group>__continuum_scene_sif_shape` flags it;
rebuild that model from the fit in memory). In both cases the reader throws
and says why.

**Catalog.** `catalog_entry(format, path)` summarises a finished product in
one row: file names and SHA-256 (of a Zarr store, of its sorted files),
`orbit`, `time_start`/`time_end`, latitude extremes and the western and
eastern longitude limits of the footprint vertices and sounding coordinates
(`longitude_min > longitude_max` across the antimeridian, as in ACDD), rows, written rows, rows with a fit and with an accepted
fit, `product_qa`, schema version and hash, and the software and input
SHA-256s. `write_catalog(format, path, entries)` writes the rows of many
orbits as a table along `product` in any product format.

**Derived products.** Column ratios and the IDP cloud screen are evaluated
once per sounding (`sounding_products`, `src/diagnostics/sounding_products.jl`) in the
run's write loop and passed to the product writer; the product holds the
first measurement column, as it holds the first spectrum of a scene. `cloud_screen__category` stores one class per code
(`flag_values`/`flag_meanings`: `fit_failed`, `solar_zenith_limit`,
`unavailable`, `cloudy_by_oxygen_ratio`, `idp_category_1` to
`idp_category_3`, 3 the clearest, and `on_category_threshold`); its
`idp_category_values` attribute gives the IDP cloud category of
each code, where −2 stands for both the threshold edge and the solar zenith
limit.

**Adding content.** A new field is one `column(...)` entry in
`fit_columns` or `sounding_columns` (`src/io/writers/columns.jl`): name, element
type, placement (`Scalar`, `OnStates`, `OnNonlinear`, `PackedStates`,
`StateMatrix`, `OnWindows`, `OnPixels`, `OnColumns`, `ColumnKernels`, `OnVertices`), getter,
units and long name. Its
`content` is a `Content` type (default `CoreContent()`): new optional content
is a new `OptionalContent` subtype with a `content_name` (its name in
`product.omit`) listed in `OPTIONAL_CONTENT`; which table a column goes to is
chosen by dispatch on its content (`in_main_table`, `in_spectra_table`).
Content that only some soundings produce returns `nothing` from its getter
and stays fill. A new
axis is a new `Placement` with its `placement_dims` and `place!` methods.
`test/product_checks.jl` reads the products of the tests back with `read_fit`,
placed by the product's own state names and fit groups, and compares them with
the fits the run delivered at the stored precision. The columnar layout
has a version, `COLUMNAR_SCHEMA_VERSION` in `src/io/writers/constants.jl`,
written as the `schema_version` attribute next to the schema's SHA-256;
change it with any change of the variables or dimensions a reader relies on.
Version 1.2.0 added `operation_mode_substituted`; 1.3.0 added the per-window
tables `<group>__sif_reference_nm` and
`<group>__sif_to_mw_m2_sr_nm_per_photon_radiance`.

### Spectra

Per-pixel arrays (radiance, modelled radiance, residual, noise, masks,
detector maps, spike diagnostics) are about 90 % of a diagnostic product.
The spectra policy decides where they go:

* `none`: not written (the default for columnar products). Per-fit scalars,
  states with names, priors, posterior σ, covariance, averaging kernel,
  continuum, SIF and derived columns, identifiers and provenance remain.
* `sampled`: a separate spectra table `<stem>.spectra.<ext>` with its own
  `spectrum` dimension, the 0-based main-product row in `sounding_row`,
  `sounding_id`, `frame` and `footprint` repeated, and a `selection_reason`
  bitmask (`flag_masks`): 1 systematic, 2 fit not accepted, 4 reduced χ²
  above `spectra_chi2_threshold`, 8 special operation mode (target and
  calibration modes: an L1B `operation_mode` other than `GL` and `ND`). It keeps every
  `spectra_every_nth_frame`-th frame of each footprint (footprints staggered
  along track by N ÷ 8 frames; in scene files without L1B frames, frame 0,
  the rows whose SplitMix64 hash of row and footprint is a multiple of N, so
  that no row period aliases with interleaved footprints) and every
  special-mode sounding; of the
  soundings kept only for failed acceptance or χ², at most
  `spectra_triggered_cap` per product, those with the smallest SplitMix64
  hash of the sounding ID (of the product row where the ID is 0), a
  deterministic subsample independent of the delivery order. The policy and
  the number of triggered candidates (`spectra_triggered_candidates`: the
  inclusion probability of a triggered spectrum is kept / candidates) are in
  the global attributes.
* `all`: every per-pixel array in the main product (the diagnostic product). Measured radiance and noise
  are stored for every input; the detector pixel, flag and SpikeEOF arrays are fill where a scene file gives none.

### Formats

| `format` | File | Writes | Compression | Readers |
|---|---|---|---|---|
| `netcdf` | netCDF classic CDF-5, one contiguous block per variable | parallel `pwrite` at offsets fixed by the header | none | netCDF-C ≥ 4.4: ncdump, NCDatasets, netCDF4-python, xarray (netcdf4 engine) |
| `zarr` | Zarr v2 directory, chunked along `sounding`, consolidated metadata | parallel; each chunk written once when complete | Blosc zstd / lz4 with byte or bit shuffle | Zarr.jl, zarr-python, xarray |
| `netcdf4` | netCDF-4/HDF5, contiguous or row-chunked | serialised (the library is not thread safe) | deflate ± shuffle | everything that reads netCDF-4 |

`netcdf` is the fastest, needs no codec and is read by the most tools;
`zarr` with `zstd1` is the compact choice. The file formats and their
guarantees are described in `lib/RetrievalIO/README.md`.

### Archive workflow

Write CDF-5 during processing (fastest, crash-readable, no codec), then
convert each orbit once for the archive:

```sh
nccopy -k nc4 -d1 -s orbit.nc orbit.nc4          # netCDF-4, deflate 1 + shuffle
nccopy -k nc4 -d1 -s orbit.spectra.nc orbit.spectra.nc4
```

or write `format = "zarr"`, `compression = "zstd1"` directly. Keep the
spectra table next to its main product (`main_product_file` names it), and
check `product_qa`, `rows_written` and `schema_sha256` before archiving: all
orbits of one processing version must share one `schema_sha256`.

### Reading

Start with the five [bundled OCO-2 spectra](fluorescence.md). The same code
works for the modern orbit product by setting `file` to the orbit path and
`group` to `"fluorescence_771nm"`. Both groups contain one window. Check the
file first, then apply the SIF flag for each observation. A finite estimate can
still fail the retrieval's acceptance criteria.

Use `sif_amplitude` for conversion to radiance. The raw `sif_771` state in
the modern log-radiance fit is a dimensionless fraction of the continuum,
also available as `sif_relative_amplitude`. Reading the dedicated columns
avoids matching state labels, which some readers return as bytes.

#### Julia

```julia
using IMAPDOAS
rio = IMAPDOAS.RetrievalIO
format = rio.CDF5()
file = "examples/oco2/result_cpu.nc"
group = "w758"
@assert rio.read_attributes(format, file)["product_qa"] == "passed"
column(name) = rio.read_variable(format, file, group * "__" * name)
usable = vec(column("sif_usable")) .== 1
scale = vec(column("continuum_radiance_scale")) .* only(column("sif_to_mw_m2_sr_nm_per_photon_radiance"))
sif = ifelse.(usable, vec(column("sif_amplitude")) .* scale, NaN)
sigma = ifelse.(usable, vec(column("sif_sigma")) .* scale, NaN)
```

#### Python

Use xarray with the netCDF4 engine for CDF-5. For Zarr, open the store
with `xr.open_zarr` instead. The sounding dimension comes first.

```python
import numpy as np
import xarray as xr

file = "examples/oco2/result_cpu.nc"
group = "w758"
ds = xr.open_dataset(file, engine="netcdf4")
assert ds.attrs["product_qa"] == "passed"
p = group + "__"
usable = ds[p + "sif_usable"] == 1
scale = ds[p + "continuum_radiance_scale"] * ds[p + "sif_to_mw_m2_sr_nm_per_photon_radiance"]
sif = (ds[p + "sif_amplitude"] * scale).where(usable)
sigma = (ds[p + "sif_sigma"] * scale).where(usable)
print(sif.values[0, 0], sigma.values[0, 0])
```

Both examples return one linear polarization in mW m⁻² sr⁻¹ nm⁻¹.
The first bundled sounding gives **0.914 ± 0.202**. For a total-intensity
comparison assuming unpolarized emission, double both numbers.
Keep the mask when taking averages. The flag screens the fit, and additional
cloud, geometry or bias checks depend on the scientific application.

#### Covariance and averaging kernels

In Julia, `read_covariance(format, file, group)` and
`read_averaging_kernel(format, file, group)` return matrices indexed by
`[i, j, sounding]` when the corresponding diagnostics are present.
Use `read_fit(format, file, row, group)` for a single one-based row.

For a product with packed covariance, continue the Python example by
mirroring the lower triangle. The averaging kernel need not be symmetric.

```python
n = ds.sizes[p + "states"]
rows, cols = np.tril_indices(n)
packed = ds[p + "covariance"].values
S = np.empty((ds.sizes["sounding"], n, n), dtype=packed.dtype)
S[:, rows, cols] = packed
S[:, cols, rows] = packed
if p + "averaging_kernel" in ds:
    A = ds[p + "averaging_kernel"].values
ds.close()
```

### Interrupted runs and two runs with one output

A columnar product, or a catalog, is written to a hidden name (`.orbit.nc.partial-…`) and moved into
place when it is complete. It never replaces an existing file, and a failed run removes the hidden file. The CDF-5 format itself stays readable when a process dies: rows
written so far have `row_written = 1`, and `RetrievalIO.reopen` can continue
it. A killed run leaves its hidden file behind. No later run uses it, so delete it when you do not need it.

While a run writes `orbit.nc` it holds the lock file `.orbit.nc.lock` beside it. A second run with the same
output stops at once instead of after its fits, also when it runs on another computer that shares the
directory. The lock file of a killed run stops counting by itself: after one minute on the same computer,
after five minutes on another one. To rerun earlier, delete the lock file.

### Measured cost

Replay of a four-window recipe on OCO-2 orbit 58704a (`fluorescence_757nm`,
`fluorescence_771nm`, weak and strong CO₂ bands: four fit groups, 33 states,
two column ratios plus the O₂ reference ratio and the IDP cloud screen) with
`benchmarks/writer/replay.jl`: 256 soundings (32 frames × 8 footprints) were
retrieved on the CPU and cycled to the 53,616 slots of the orbit, every
floating-point value of each fit perturbed by a relative 10⁻⁴ normal jitter so
that repeats do not compress better than real soundings. Products on the NFS
volume (`~/data`), 8 threads. Sizes per orbit; 10 years = 14.57 orbits per
day.

| Product (main table + spectra table) | Bytes per sounding | Per orbit | 10 years |
|---|---:|---:|---:|
| CDF-5, no spectra, default `omit` (prior trace left out) | 4,507 | 242 MB | 12.9 TB |
| CDF-5, no spectra, everything kept | 5,178 | 278 MB | 14.8 TB |
| CDF-5 → `nccopy -k nc4 -d1 -s` | 2,255 | 121 MB | 6.4 TB |
| CDF-5 without averaging kernels (`omit`) | 3,826 | 205 MB | 10.9 TB |
| same → `nccopy -d1 -s` | 1,571 | 84 MB | 4.5 TB |
| Zarr zstd1 + byte shuffle, no spectra | 2,816 | 151 MB | 8.0 TB |
| CDF-5 + sampled spectra (default policy) | 5,909 | 278 + 39 MB | 16.9 TB |
| CDF-5 + sampled spectra → `nccopy -d1 -s` | 2,443 | 121 + 10 MB | 7.0 TB |
| Zarr zstd1 + sampled spectra | 3,045 | 151 + 12 MB | 8.7 TB |

Of the 5,156 row bytes per sounding, the averaging kernels take 22 %, the
optional prior trace 20 %, states with prior mean and σ 15 %, the packed
covariances 12 %, the nonlinear-state priors and first guesses 9 % and the
column averaging kernels 4 %; `omit = ["averaging_kernel",
"column_averaging_kernel", "prior_trace"]` halves the product. Floating-point
values carry full-entropy mantissas, so lossless codecs gain only a factor of
about 2.3. The spectra sizes are lower bounds: the replayed scenes repeat
their measured spectra.

Apart from its first line, the size table was measured with everything kept
(`omit = []`); the default leaves out the prior trace and keeps the prior
bounds in the core content.

The calling task keeps only light records of each sounding (identifiers,
status, per-window spectra and flags, the fit results, about 81 kB per
sounding instead of the 10 MB scene) and evaluates the derived products
(column ratios, cloud screen) once, for every product writer. Row assembly
runs on the writer tasks, one batch per task: the declared columns are
concretely typed tuples, each column's getter a typed callable, so filling a
row is straight-line code that writes into preallocated batch buffers and
allocates nothing (`COLUMNAR_ROW_ALLOCATION_BOUND_BYTES`, checked in the tests
together with JET). `benchmarks/writer/stages.jl` times each stage alone
(warm, 53,616 rows, μs per row):

| Stage (task) | Four groups, local | Four groups, NFS | One group, local | One group, NFS |
|---|---:|---:|---:|---:|
| derived products (caller) | 6.8 | 5.9 | 0.6 | 1.8 |
| records, prior-audit codes, queue (caller) | 3.8 | 3.8 | 1.1 | 1.2 |
| row assembly (writer task) | 34.3 | 33.4 | 5.3 | 5.6 |
| `pwrite` (writer task) | 3.7 | 59.6 | 0.7 | 13.5 |

and the whole pipeline (`write_sounding!` and `finish_product!` per orbit,
in-memory soundings, so the writer runs at its own throughput limit):

| Writer tasks | Four groups, local: caller / wall | Four groups, NFS | One group, local | One group, NFS |
|---|---:|---:|---:|---:|
| 1 | 2.2 / 2.3 s | 5.1 / 5.1 s | 0.37 / 0.37 s | 1.1 / 1.1 s |
| 4 | 0.61 / 0.65 s | 3.4 / 3.5 s | 0.12 / 0.12 s | 0.78 / 0.79 s |
| 8 | 0.64 / 0.68 s | 3.3 / 3.4 s | 0.08 / 0.09 s | 0.78 / 0.79 s |

On NFS the writer is bound by the volume's bandwidth (about 75 MB/s: 242 MB
per orbit in 3.2 s) and the caller time is backpressure from the full queue.
A retrieval that takes longer than that per orbit never waits, and its
writer cost on the calling task is the 10 μs per row (0.6 s per orbit) of
the first two stages. The products of 1, 4 and 8 writer tasks are
byte-identical apart from the digits of `date_created`. Before this layout
the row was assembled on the calling task by per-column dynamic dispatch,
about 1.1 ms per row (61 s per orbit). The `nccopy` post-pass takes 3–4 s
per orbit.

An independent NumPy check of the replayed product confirms the
orientation: for every accepted row, `A[s, i, j]` equals `I − Ŝ Sa⁻¹` built
from the unpacked covariance and `prior_sigma` to within 1.1 × 10⁻³ (jitter
and Float32), while the transposed reading differs by up to 1.
