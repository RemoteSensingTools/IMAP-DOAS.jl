# Recipe and run files

A science recipe specifies the spectral model, fitted states, and solver. A run file selects observations, output, and execution settings. Both use version 1 TOML. Relative paths resolve against the file that declares them.

## Science recipe

Set `recipe_version = 1` and declare at least one `[windows.ID]` table. Window and state IDs are user-defined. This recipe fits a methane scale for layers with pressure greater than 800 hPa.

```toml
recipe_version = 1

[windows.swir]
range_nm = [1598, 1683]
continuum_degree = 3
continuum = "post_ils"
states = ["methane_boundary_layer"]
fixed_gases = ["H2O", "CO2"]

[states.methane_boundary_layer]
kind = "scale"
species = "CH4"
pressure_hpa = [800, inf]
mean = 1.0
sigma = 0.05
```

### Spectral windows

| Field | Choices and defaults |
|---|---|
| `range_nm` or `range_cm1` | Supply one increasing, positive interval in vacuum nm or cm⁻¹. Scene wavelength axes always increase in nm. |
| `reference_nm` | Continuum and emission reference wavelength. Defaults to the wavelength midpoint, including for a wavenumber interval. |
| `continuum_degree` | Nonnegative polynomial degree. Defaults to `0`, a constant. |
| `continuum` | `"pre_ils"` (default) evaluates the continuum before the instrument response. `"post_ils"` evaluates it at detector wavelengths. |
| `emission` | `"none"` (default), `"apparent"` for an additive radiance at the sensor, or `"surface"` for emission attenuated on the viewing leg. Normalize supplied SIF shapes at `reference_nm`. |
| `path` | `"reflected_sun"` (default) uses incident and viewing legs. `"direct_sun"` uses only the incident leg and requires `emission = "none"`. |
| `instrument` | `"prepared"` (default) reads an integrated response matrix. `"measured"` uses sampled instrument line shapes with InstrumentOperator.jl. |
| `states`, `fixed_gases` | Lists of fitted state IDs and fixed gas species. Each defaults to `[]`. |

### Fitted states and priors

Each `[states.ID]` declares a `kind`. Use the [prior guide](priors.md) to specify a source, uncertainty and optional previous-frame policy. The original flat fields `mean` and `sigma` remain supported, including prepared-scene overrides. Set `sigma = inf` for zero prior precision. Optional `lower` and `upper` bounds must contain the mean. The upper bound defaults to `inf`. The absolute finite-difference `step` must be positive and finite. If supplied, `unit` must match the table.

| `kind` | Quantity | `unit` | Default `lower` | Default `step` |
|---|---|---|---:|---:|
| `"scale"` | Multiplier on a gas profile | `"1"` | `0` | `0.001` |
| `"log_scale"` | Natural log of the multiplier | `"1"` | `-inf` | `0.001` |
| `"shift"` | Residual wavelength shift | `"pm"` | `-inf` | `0.05` |
| `"solar_stretch"` | Multiplier of solar rest wavelength | `"1"` | Required positive bound | `1e-6` |
| `"residual_solar_velocity"` | Additional solar-only recession | `"m/s"` | Required finite bound above `-c` | `299.792458` |
| `"wavelength_calibration"` | One positive-order term in the detector wavelength correction | `"pm"` | Required finite bound | `0.05` |
| `"reflector_pressure"` | Effective reflecting pressure with fixed gas profiles | `"hPa"` | `0` | `1.0` |

Gas scales require `species`. The [absorber guide](absorbers.md) describes whole-molecule and isotope selections for `species`, `fixed_gases` and spectroscopy. The optional `pressure_hpa = [top, bottom]` defaults to `[0, inf]` and selects layer pressures in `(top, bottom]`. Other layers retain their prior amounts. A window may contain disjoint pressure groups for the same gas. List a gas under `fixed_gases` only when the window has no fitted state for it. Each window allows at most one shift and one reflecting pressure state. Reflecting pressure requires a reflected-sun window and fixed gas profiles.

Reference the same state ID from several windows to fit it jointly with one prior. Use a separate ID per window for independent fits. Every declared state must appear in a window. `inspect` lists the resulting groups and the linear-then-nonlinear state order used in covariance matrices and averaging kernels.

For a detector squeeze, declare a state with `kind = "wavelength_calibration"` and `order = 1`. Orders 2 and higher add nonlinear terms on the normalized nominal wavelength coordinate. List each term in the window's `states` and give it finite `lower` and `upper` bounds in pm. A window accepts each order once. Use `kind = "shift"` for the constant term and give it finite bounds when fitting higher orders. The [retrieval model](retrieval.md#Detector-calibration-and-Doppler) gives the pivot and the order of the Doppler transforms.

Set a finite `walk_sigma` in pm on a shift state to carry its prior between consecutive frames of the same footprint. The next prior uses the accepted posterior shift and adds `walk_sigma^2` to its variance. To carry forward, a fit must converge and its reduced chi-square must be at most `accept_chi2`. With two finite solver bounds, the fitted shift must lie strictly inside the central 95% of the effective interval. With an unbounded side, the shift must be strictly inside any finite bound. Both walk settings default to `inf`. Frame gaps and rejected fits reset the prior. For native OCO, specify finite shift bounds to define the spectral padding.

When an accepted fit initializes other states in the window, a whole-column H₂O log scale (`pressure_hpa = [0, inf]`) is re-expressed at the new sounding's slant-column anchor. A pressure-subcolumn H₂O state carries its previous log-scale coordinate directly. In both cases the H₂O statistical prior comes from the current sounding. Windows that share a whole-column H₂O state and the same walking shift must agree on one positive slant-column anchor per sounding.

### Solver and spectral sources

| Table | Fields |
|---|---|
| `[solver]` | `algorithm` is `"safeguarded_gauss_newton"` (default) or `"gauss_newton"`. Defaults are `max_iter = 20` and `tolerance = 1e-4`. |
| `[spectroscopy.GAS]` | Omit the table or use `source = "prepared"` to read layer optical depths. Use `"cross_section"` to read per-layer cross sections combined with the scene's gas columns. The file-backed choices are `"absco"`, `"interpolation_lut"`, and `"hitran"`. Each requires `file`. HITRAN also requires `edition` and selects the named species from that file. |
| `[solar]` | `source = "prepared"` (default) reads a spectrum from the scene. `source = "tabulated"` loads a fixed spectrum from `file` or disjoint bands from `files = ["band1.dat", "band2.dat"]`. `source = "solar_spline"` reopens AtmosphericAbsorption cubic solar files with the same `file` or `files` syntax. Every buffered fit interval must lie inside one table. `source = "toon"` synthesizes the spectrum from the specified `file`, for example `"solar_merged.108.gz"`. For Toon, `disk_fraction` is the fraction of the solar diameter viewed, from 0 to 1, and defaults to 1. `line_margin_cm1` defaults to `inf`. Set it to `90` for GGG-style window-level line selection on the same synthesis grid. |

A tabulated solar file has two whitespace-separated columns, vacuum wavelength in nm and dimensionless disk-integrated transmission. Wavelengths must be finite, positive, and strictly increasing. Transmission must be finite and nonnegative. Blank lines and comments starting with `#` are accepted. The path is relative to the recipe, and the output records the file's SHA-256. The samples must cover every window's fine ILS grid over its Doppler factors and finite wavelength shift bounds. IMAP-DOAS interpolates between the supplied samples.

The [scene format](scene.md) lists the input arrays, units, and instrument response conventions.

## Run file

Set `run_version = 1`, `recipe`, `output`, and exactly one of `scene` or `[oco]`. `backend` is `"cpu"` (default) or `"cuda"` for NVIDIA. `precision` is `"Float64"` (default) or `"Float32"`.

```toml
run_version = 1
recipe = "recipe.toml"
scene = "scene.h5"
output = "result.h5"
```

For native OCO, use `[oco]` in place of `scene`. The recipe needs reflected-sun windows within the available detector bands, a Toon, tabulated or solar spline source, and file-backed spectroscopy for every fitted or fixed gas.

```toml
run_version = 1
recipe = "oco_recipe.toml"
output = "oco_result.h5"

[oco]
l1b = "oco_l1b.h5"
met = "oco_met.nc4"
frames = [5305, 5306]
footprints = [4]

[oco.gas_vmr]
CO2 = 0.000420
```

| Native OCO field | Interpretation |
|---|---|
| `l1b`, `met` | Required files from the same granule. Meteorology is joined by exact sounding ID. |
| `frames`, `footprints` | Optional lists of distinct one-based indices. Omission uses all available indices. Processing uses ascending frame and footprint order. |
| `grid_step_nm` | Positive fine-grid spacing in nm, default `0.002`. |
| `[oco.window_grid_step_nm]` | Per-window overrides, e.g. `weak_co2_band = 0.001`. This changes fine-grid quadrature and keeps the detector selection fixed. |
| `workers` | Maximum simultaneous native soundings, capped by the Julia thread count and by distinct footprints for a walking prior. Defaults to the CPU thread count or one CUDA worker. |
| `[oco.pixel_ranges]` | Optional inclusive `window_ID = [first, last]` detector pixel bounds, using one-based indices. The recipe wavelength interval still applies. |
| `oco.detector_pixel_map` | A TOML file relative to the run file, or an inline table with the same structure. Fixed one-based pixel ranges override wavelength selection for the named windows. A window may use one of the two pixel selection options. |
| `[oco.gas_vmr]` | Dry-air mole fractions between 0 and 1, keyed by species. O₂ defaults to `0.2095`. Supply values for other gases used in the recipe. H₂O comes from Met specific humidity. |


A fixed detector map links the window ID to the nominal science interval and to the physical detector pixels. Set `detector_pixel_map = "pixels.toml"` inside `[oco]`. The following `pixels.toml` uses pixels 38–89 by default and overrides footprint 2. The optional `range_nm` is checked against the recipe. A footprint-only map must cover every selected footprint.

```toml
[windows.w758]
range_nm = [758.293, 759.169]
pixels = [38, 89]

[windows.w758.footprints]
"2" = [39, 90]
```

Calibration determines each pixel’s wavelength and ILS. The fixed selection retains edge pixels as those wavelengths vary by footprint. The recipe interval still defines the continuum coordinate. L1B quality flags and measurement uncertainties determine which retained pixels receive weight.


### SpikeEOF noise weights

For native OCO or prepared scenes with pre-inflation noise and raw SpikeEOF scores, enable signed-score weighting in a science window. Each entry below is an individual one-based native detector ID. The same IDs apply at every frame. An optional footprint list replaces the default for that footprint.

```toml
[windows.w770.spike_eof]
protected_pixels = [818, 819]

[windows.w770.spike_eof.footprints]
"4" = [818, 819]
```

A signed score above 6 multiplies the nominal standard deviation by 10⁶. Protected, otherwise usable pixels retain nominal noise. Nonpositive or nonfinite radiance, saturation and hard rejections remain unusable. Static flags prevent protection. Without this table, the retrieval uses the supplied noise unchanged. An empty protection list applies ordinary signed-score downweighting everywhere. Missing SpikeEOF diagnostics retain the supplied weights.

### Potassium candidates and confirmed fires

Place exact integer L1B sounding IDs from an external fire classification in the run TOML.

```toml
[fire]
sounding_ids = [2020090720562104]
```

The OCO example `examples/oco2/potassium_detection.toml` also screens spectra independently of the catalog. Add a `potassium_width` state to the window's `states` list and configure the search in pm. The nonlinear state fits the intrinsic Lorentz half-width. The Gaussian half-width is fixed in the potassium table.

```toml
[windows.w770.potassium.detection]
lorentz_hwhm_pm = [7.5, 15, 30, 45]
min_snr = 3.0
min_core_pixels = 2

[states.width770]
kind = "potassium_width"
unit = "pm"
mean = 30.0
sigma = inf
lower = 1.0
upper = 100.0
step = 0.2
```

The detection table defaults to conditional line fitting (`fire_only = true`). Set it explicitly to false for a study that fits the line even on nondetections. A qualifying spectral candidate or an external fire flag then activates the line. Set `fire_only = true` independently in the SpikeEOF table to limit pixel restoration to catalogued fires. The spectral search always uses ordinary spike weights. Without the detection table, external fire flags alone govern the fire-only fit.

## Continuum and additive shapes

Use a polynomial family and degree together. Orders zero through the declared
degree are fitted. For example, this radiance window uses a quadratic Chebyshev
continuum on the fine wavelength grid and fits a signed detector correction.

```toml
[windows.red]
range_nm = [769.6, 770.3]
continuum = "pre_ils"
polynomial = { basis = "chebyshev", degree = 2 }
emission = "apparent"
reference_nm = 770.0
sif_shape = { kind = "tabulated", wavelength_nm = [769.0, 770.0, 771.0], values = [1.1, 1.0, 0.9] }

[[windows.red.detector_offsets]]
id = "straylight"
shape = { kind = "tabulated", wavelength_nm = [769.0, 770.0, 771.0], values = [0.0, 0.2, 1.0] }
```

`legendre`, `monomial` and `chebyshev` use the window midpoint and half-span to
normalize wavelength. With `post_ils`, they act at detector centers. The
historical `detector` basis uses offsets in native detector IDs from the
upper-middle selected pixel and requires `post_ils`. Existing `continuum_degree`
recipes select Legendre for radiance and the detector polynomial for log
radiance. In a log fit with other families, absolute SIF and its covariance
use the complete polynomial at the reporting pixel.

A SIF template is dimensionless and equals one at `reference_nm`. It is
sampled in the terrestrial frame before the ILS. Tabulate its full span
including Doppler, calibration bounds and instrument wings. A detector
offset is sampled on nominal detector wavelengths after the ILS. Its
coefficient has the radiance units of the scene. Align a template with known
instrument or emission physics. A flat apparent SIF and a flat detector offset
give identical columns.

The 771 nm historical solar state uses `kind = "solar_stretch"`, a
dimensionless multiplier on absolute solar wavelength after the fixed solar
Doppler transform. It leaves atmospheric line positions unchanged. Its archive
prior is 1 ± 0.001. Specify finite positive trial bounds, with a solar table
wide enough to cover them.

Use `kind = "residual_solar_velocity"` to fit the same solar-only shift in m/s.
Specify finite lower and upper bounds, leaving room in the solar table for the
full allowed Doppler, calibration and ILS interval. To use the velocity in a
771 nm recipe, replace the solar-stretch state with this state and include
the new ID in the window's `states` list.

```toml
[states.solar_velocity_771]
kind = "residual_solar_velocity"
unit = "m/s"
mean = 0.0
sigma = 299792.458
lower = -45000.0
upper = 45000.0
step = 29.9792458
```

The [Doppler guide](retrieval.md#detector-calibration-and-doppler) gives the
sign, parameter conversion and covariance transform.

## Compare gas columns across windows

A ratio names the two independently configured windows and the gas to compare.
Both windows must retrieve that gas. Use `reference = true` to divide by the
reference column of the same window. The Julia constructors are
`ColumnRatio(:carbon, :CO2, :weak, :strong)` and `ColumnRatio(:oxygen, :O2, :red)`.

```toml
[column_ratios.carbon]
species = "CO2"
numerator = "weak"
denominator = "strong"
```

`column_ratio(component, retrieve(model, scene))` returns the ratio, its
formal posterior standard deviation and both operands in molecules cm⁻².
A joint fit propagates the cross-covariance. Independent fits use separate
posterior covariance blocks. The prescribed reference is treated as fixed.
A negative numerator, nonpositive denominator or unavailable fit yields a status and a NaN ratio. A converged zero numerator gives a ratio of zero.

The four-window OCO recipe in `examples/oco2/legacy/four_window_recipe.toml` combines O₂/reference
at 771 nm with weak/strong CO₂ and H₂O in the archived IDP cloud decision.
Per-sounding HDF5 datasets under `column_ratios/<id>/` and `cloud_screen/` have
one entry per measurement column. Cloud categories run from 0 (clearly
cloudy) to 3 (very clear), with −1 for a failed fit, −2 for the archived solar-zenith exclusion or an unassigned threshold
boundary, and −127 for unavailable physical ratios or rejected inputs. See the ratio and cloud status fields when inspecting exclusions.

Native OCO run TOML selects `[oco] geometry = "oco_v42_4"` for an archived
IDP comparison. It applies the Kasten–Young air mass to both zenith angles
and accepts 0° < solar zenith < 85°. The default `"plane_parallel"` uses a
secant for each leg and accepts daylight through solar zenith < 90°.

The four-window run also selects `detector_quality = "oco_v42_4"`. It retains
finite signed radiance in the two CO₂ bands when fitting in radiance space.
Noise and detector flags still determine which samples enter the fit. This
matters in deep absorption lines over dark surfaces. The two log-SIF windows
require positive radiance. The archived early-O₂ spatial flag exception applies
to both `"early_o2_spatial"` and `"oco_v42_4"`.
