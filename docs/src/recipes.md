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
| `reference_nm` | Continuum and emission reference wavelength. Defaults to the wavelength midpoint, including for a wavenumber interval. It may lie up to 10 nm outside the window, or anywhere a tabulated `sif_shape` covers. |
| `continuum_degree` | Nonnegative polynomial degree. Defaults to `0`, a constant. |
| `continuum` | `"pre_ils"` (default) evaluates the continuum before the instrument response. `"post_ils"` evaluates it at detector wavelengths. |
| `emission` | `"none"` (default), `"apparent"` for an additive radiance at the sensor, or `"surface"` for emission attenuated on the viewing leg. Normalize supplied SIF shapes at `reference_nm`. |
| `path` | `"reflected_sun"` (default) uses incident and viewing legs. `"direct_sun"` uses only the incident leg and requires `emission = "none"`. |
| `instrument` | `"prepared"` (default) reads an integrated response matrix. `"measured"` uses sampled instrument line shapes with InstrumentOperator.jl. |
| `states`, `fixed_gases` | Lists of fitted state IDs and fixed gas species. Each defaults to `[]`. |

### Fitted states and priors

`solver.jacobian = "analytic"` differentiates the non-scattering forward model in the same kernel pass that evaluates it, for every state kind: gas scales, log-scales, subcolumns and profile modes, `shift`, wavelength calibration, solar stretch and residual solar velocity, reflector pressure, potassium width and the relative SIF offset. The state `step` values are then unused. A recipe with a component that has no analytic derivative, such as a prepared radiative-transfer model or a state kind added without one, fits every window with finite differences instead and never mixes the two methods. Products record `nonlinear_jacobian_requested`, the method used as `nonlinear_jacobian`, and the reason for a fallback as `nonlinear_jacobian_finite_difference_reason`. On a reflecting-layer edge the pressure derivative is the mean of both one-sided slopes, as central differences see it. In log-radiance space the derivative is divided by the modeled reflected radiance. A nonfinite derivative at a measured channel, for example where that radiance is zero, fails only its sounding: a batched solve reports `invalid_model` and leaves the other soundings unchanged. Its buffers add about one fine-grid spectrum per fitted state and sounding to a batched solve.

`spectral_interpolation` selects how the optical depths, the solar spectrum, the emission shape and the surface optical depth are interpolated from their tabulated grids to the shifted or stretched fine-grid wavelengths. `"catmull_rom"` (the default) is a local cubic through every node. Its tangent at a node is the slope of the parabola through that node and its two neighbours, which is the Catmull–Rom tangent on a uniform grid. It is continuously differentiable on any increasing grid, and the analytic Jacobian uses its exact derivative. `"linear"` interpolates between adjacent nodes, as the original solver did; it is a non-default comparison scheme, which the finite-difference golden reference uses. Its cost has kinks at the grid nodes, where the Newton decrement need not shrink, so a fit there can end `no_descent` at its lowest-cost state under the batched solver's best-cost acceptance (see the [retrieval guide](retrieval.md#Interpreting-a-fit)). Its slope jumps at every node, so the analytic Jacobian of a shift, wavelength calibration, solar stretch or solar velocity uses the slope of the interpolant smoothed over one node spacing. That slope is continuous and equals the mean of both adjacent slopes on a node. Between nodes it differs from finite differences of the linear model, by 1.5–15 % in the review fixtures. Beyond the first or last node both schemes hold the end value and have zero slope. Preparation requires the absorption, solar and emission-shape grids to extend the nodes each scheme reads beyond its support (see `stencil_reach` in the [API](api.md)), so no sample uses a held value, and rejects grids with near-duplicate nodes. Native OCO runs pad their absorption grid by those nodes at its own spacing, which leaves the interior nodes in place. The generated solar grid is padded before its node count is fixed, so its spacing and nodes move slightly. With finite differences and linear interpolation the padded grids change the operational fits of orbit 58704a by at most 1.8 × 10⁻⁵ σ (771 nm O₂ scale of the pair) and XCO₂ by at most 5 × 10⁻⁹ ppm, with no status change; the golden fixture is unchanged.

Catmull–Rom needs the tabulated features to be resolved by their nodes. Interpolating a Gaussian line sampled with node spacing `h` equal to its half width `w` errs by 8 % of the peak and undershoots zero by 0.6 % of the peak; at `h = w/2` the error is 0.7 % and the undershoot 7 × 10⁻⁶; from `h = w/3` there is no undershoot and the error is 0.16 % (linear interpolation: 16 %, 4.2 % and 1.9 %). A Lorentz line does not undershoot, but errs by 14 %, 2.1 % and 0.5 % at the same spacings. Keep at least about three nodes per feature half width when coarsening `grid_step_nm` or a prepared grid. The operational 0.125 pm absorption grid has more than six nodes per Doppler half width, the narrowest line width (about 0.8 pm for O₂ at 770 nm and 1.4 pm for CO₂ at 1.6 µm, near 250 K).

The native absorption grid spans the shifted detector support divided by the telluric Doppler factor `D` and has `ceil(L/Δ) + 1` nodes for support length `L` and requested spacing `Δ` (`ext/oco/windows.jl`, `native_window_input`). Its actual spacing therefore depends on the sign of the Doppler shift. When `D > 1` (the spacecraft recedes from the footprint) and the support is a whole number of fine-grid steps, `L/Δ` falls just below an integer, so the spacing is `Δ/D`, the fine-grid step in the rest frame, and every sample sits on an absorption node at zero shift. When `D < 1` the node count rounds up by one, so samples and nodes drift through all relative phases across the window. In the 58704a comparisons 38 % of the soundings (49 of 128 CO₂, 386 of 997 pair and 387 of 999 wider-SIF soundings) had `D > 1` and coincident nodes. A shift then sets one node fraction, the shift in units of the node spacing, for all samples of the window. A tabulated SIF shape must equal one at `reference_nm` under the selected scheme. Products record the scheme as `spectral_interpolation`.

The scheme acts only on the step from the tabulated grids to the sample wavelengths. On the golden fixture, whose prepared optical depths are sampled directly, linear interpolation adds absorption at line cores (the transmittance is convex in τ) and lowers the 770 nm reflector pressure by about 0.5σ (2 hPa); Catmull–Rom removes most of this bias.

Native OCO runs first fill their absorption grid (0.125 pm in the operational runs) from the ABSCO tables. `absco_interpolation` selects how that lookup interpolates the tables in wavenumber, separately from `spectral_interpolation`. `"catmull_rom"` (the default) is AtmosphericAbsorption's `CatmullRomSpectralInterpolation`: a cubic on each table interval through its two nodes, with the same parabola tangents as above, so it reads one more table node on each side. `"linear"` is the previous lookup, two nodes per query. Both are linear in the table values, so the weighted layer sums are interpolated once per gas instead of every layer, with the same result to rounding (10⁻¹² relative on the host). A Catmull–Rom query in the first or last table interval, or one that would read across a gap in the table's wavenumber axis, is an error, never a held value; the ABSCO band read for a window is the node range the scheme's stencil reads. Each table must cover a window's absorption grid together with the nodes the scheme reads beyond it (one on each side for Catmull–Rom); a table saved in `wavenumber_ranges_cm1` slices must hold the grid in one slice shrunk by those nodes. Native OCO runs check this once per footprint and window before the first sounding, against the widest grid of the selected soundings over their Doppler factors, and report the gas and window of a table that is too narrow. Products record the choice as `absco_interpolation`. Functions that evaluate a table directly (`optical_depth`, `depth_from`) take the scheme as the required keyword `absco_interpolation`; there is no default lookup.

The linear lookup was the larger error source. The O₂ table nodes are 0.01 cm⁻¹ (about 0.6 pm) apart and the CO₂ and H₂O nodes 0.002 cm⁻¹, so linear lookup left the optical depth piecewise linear between table nodes whichever `spectral_interpolation` was selected. Against tables computed line by line on a 16-times finer wavenumber grid (HITRAN 2020 Voigt lines, one broadener, no line mixing or collision-induced absorption), with every coarse node kept, the RMS relative optical-depth error at the absorption grid falls from 1.1 × 10⁻⁴ to 2.8 × 10⁻⁵ at 757 nm, from 1.7 × 10⁻² to 3.8 × 10⁻³ at 771 nm, and from 2.4 × 10⁻³ and 3.4 × 10⁻³ to 2.3 × 10⁻⁴ and 4.8 × 10⁻⁴ in the weak and strong CO₂ bands. At the detector the RMS modelled-radiance error falls from 0.060 to 0.0015 noise units at 771 nm (maximum 0.52 with linear lookup), from 0.014 to 7.5 × 10⁻⁵ in the weak and from 0.011 to 1.1 × 10⁻⁴ in the strong CO₂ band; at 757 nm both are below 3 × 10⁻⁶. Fitting the same measured L1B radiances on CPU Float64 (246 pair and 128 CO₂ soundings of orbit 58704a) once with the fine tables and once with the operational tables and each lookup, linear lookup moves the 771 nm O₂ scale from the fine-table fit by −0.33σ on average (standard deviation 0.23σ, at most 0.82σ), weak-band XCO₂ by −0.091 ppm and strong-band XCO₂ by −0.045 ppm; Catmull–Rom lookup by −0.0086σ, −0.0005 ppm and −0.0006 ppm. On all 997 pair fits of the orbit, switching the lookup from linear to Catmull–Rom moves the 771 nm O₂ scale by +0.336σ on average (standard deviation 0.21σ), a relative change of +0.51 ± 0.09 %, and weak- and strong-band XCO₂ by +0.094 and +0.047 ppm, matching the removed bias, and lowers the 771 nm χ² by 0.5 % on average; no status changes. Read as a surface pressure, the O₂ change would be about 2.5–5 hPa. The 771 nm SIF changes by −0.22 % of its mean (−0.013σ); 757 nm SIF is unchanged (its mean moves by less than 10⁻³ %) and the wider-window SIF moves by −0.06 % of its mean.

An independent check used the native 0.002 cm⁻¹ O₂ v5.2 table, of which the public 0.01 cm⁻¹ table holds every fifth node, as the reference. Against fits with that table and Catmull–Rom lookup, the 771 nm O₂ scale with the public table moves by −0.343σ with linear lookup and by −0.0088σ with Catmull–Rom lookup; the native table with linear lookup moves it by −0.014σ. Runs keep the public table with Catmull–Rom lookup: it is within 0.009σ of the native table at a fifth of the nodes.

χ² does not choose the lookup. In the strong CO₂ band Catmull–Rom lookup raises χ² by 0.108 % on average against linear lookup, yet linear lookup also fits better than the fine tables themselves (−0.088 %): the remaining residual is a mismatch between the tabulated model and the measured spectrum, not an interpolation error, and the lower χ² of a coarser model there is not evidence of a better optical depth.

Catmull–Rom lookup is not positivity-preserving. On the operational O₂ table at 771 nm, 0.097 % of the layer and query points are negative, on line flanks in the uppermost layers; the most negative is −5.8 % of the local four-node maximum, in the top layer. No column optical depth is negative in any window or precision; the most negative partial column, above 1–10 hPa of O₂, is −5.5 × 10⁻⁴, a transmittance change below 7 × 10⁻⁶. Interpolated column optical depths exceed the largest of their four table nodes by at most 3 % for O₂, 1 % for CO₂ and 1.5 % for H₂O (7 % in single O₂ layers): the cubic restores part of a line peak between nodes that the linear lookup cuts off. The effective O₂ path slab is a single layer; if its lookup were negative the sounding would be rejected as `negative_effective_oxygen_optical_depth` rather than fitted.

The lookup applies no clamp and is neither monotone nor logarithmic, because every scheme must stay linear in the table values: the layer sums are formed at the table nodes before the lookup (see the [API](api.md) requirement of `AbstractSpectralInterpolation`). A clamp would make the lookup depend on the summed values. Against the native 0.002 cm⁻¹ table, a monotone cubic (PCHIP) has an RMS relative optical-depth error of 8.6 × 10⁻³ against 4.1 × 10⁻³ for Catmull–Rom, and Catmull–Rom applied to log τ is nonlinear and biases the total optical depth by −2.5 × 10⁻⁴.

Each `[states.ID]` declares a `kind`. Use the [prior guide](priors.md) to specify a source, uncertainty and optional previous-frame policy. The original flat fields `mean` and `sigma` remain supported, including prepared-scene overrides. Set `sigma = inf` for zero prior precision. Optional `lower` and `upper` bounds must contain the mean. The upper bound defaults to `inf`. The absolute finite-difference `step` must be positive and finite. If supplied, `unit` must match the table.

| `kind` | Quantity | `unit` | Default `lower` | Default `step` |
|---|---|---|---:|---:|
| `"scale"` | Multiplier on a gas profile | `"1"` | `0` | `0.001` |
| `"log_scale"` | Natural log of the multiplier | `"1"` | `-inf` | `0.001` |
| `"relative_sif"` | Apparent fluorescence relative to the log-continuum radiance (log-radiance windows; prior N(0, 1) unless given) | `"1"` | `-inf` | `0.001` |
| `"shift"` | Residual wavelength shift | `"pm"` | `-inf` | `0.05` |
| `"solar_stretch"` | Multiplier of solar rest wavelength | `"1"` | Required positive bound | `1e-6` |
| `"residual_solar_velocity"` | Additional solar-only recession | `"m/s"` | Required finite bound above `-c` | `299.792458` |
| `"residual_atmospheric_velocity"` | Additional recession of the absorbing atmosphere, moving the gas lines only (prior N(0, 10 m/s) unless given) | `"m/s"` | Required finite bound above `-c` | `20` |
| `"wavelength_calibration"` | One positive-order term in the detector wavelength correction | `"pm"` | Required finite bound | `0.05` |
| `"potassium_width"` | Intrinsic Lorentz half-width at half maximum of the K I line (windows with a `potassium` line; see [potassium candidates](#Potassium-candidates-and-confirmed-fires)) | `"pm"` | `0` | `0.1` |
| `"reflector_pressure"` | Reflecting pressure with fixed gas profiles, capped at the Met surface in native runs | `"hPa"` | `0` | `1.0` |
| `"effective_oxygen_path_pressure"` | Reflecting pressure with fixed O₂ and optional fixed H₂O, allowing a dry O₂ path extension | `"hPa"` | `0` | `1.0` |

Gas scales require `species`. The [absorber guide](absorbers.md) describes whole-molecule and isotope selections for `species`, `fixed_gases` and spectroscopy. The optional `pressure_hpa = [top, bottom]` defaults to `[0, inf]` and selects layer pressures in `(top, bottom]`. Other layers retain their prior amounts. A window may contain disjoint pressure groups for the same gas. List a gas under `fixed_gases` only when the window has no fitted state for it. Each window allows at most one shift and one reflecting pressure state. Reflecting pressure requires a reflected-sun window and fixed gas profiles.

Reference the same state ID from several windows to fit it jointly with one prior. Use a separate ID per window for independent fits. Every declared state must appear in a window. `inspect` lists the resulting groups and the linear-then-nonlinear state order used in covariance matrices and averaging kernels.

For a detector squeeze, declare a state with `kind = "wavelength_calibration"` and `order = 1`. Orders 2 and higher add nonlinear terms on the normalized nominal wavelength coordinate. List each term in the window's `states` and give it finite `lower` and `upper` bounds in pm. A window accepts each order once. Use `kind = "shift"` for the constant term and give it finite bounds when fitting higher orders. The [retrieval model](retrieval.md#Detector-calibration-and-Doppler) gives the pivot and the order of the Doppler transforms.

Set a finite `walk_sigma` in pm on a shift state to carry its prior between consecutive frames of the same footprint. The next prior uses the accepted posterior shift and adds `walk_sigma^2` to its variance. To carry forward, a fit must converge and its reduced chi-square must be at most `accept_chi2`. With two finite solver bounds, the fitted shift must lie strictly inside the central 95% of the effective interval. With an unbounded side, the shift must be strictly inside any finite bound. Both walk settings default to `inf`. `accept_chi2` without `walk_sigma` is an error, because only the walk reads it. Frame gaps and rejected fits reset the prior. For native OCO, specify finite shift bounds to define the spectral padding.

When an accepted fit initializes other states in the window, a whole-column H₂O log scale (`pressure_hpa = [0, inf]`) is re-expressed at the new sounding's slant-column anchor. A pressure-subcolumn H₂O state carries its previous log-scale coordinate directly. In both cases the H₂O statistical prior comes from the current sounding. Windows that share a whole-column H₂O state and the same walking shift must agree on one positive slant-column anchor per sounding.

`first_guess` selects where a state's solver iteration starts. It is off by default: `"recipe"` starts at the recipe value, the prior mean or the initial value of an uninformative prior. `"previous_footprint_median"`, or the table form

```toml
[states.shift771.first_guess]
kind = "previous_footprint_median"
max_frame_gap = 40     # frames; default: no limit
accept_chi2 = 3.0      # default: inf
```

starts at the median of the state over the accepted fits (see the [retrieval guide](retrieval.md#Fit-acceptance)) of the same footprint in the most recently completed batch that had any, in the fitted coordinate and clamped to the state's bounds. As for a walking prior, a fit contributes only if its reduced χ² is at most `accept_chi2` and it ends more than 2.5 % of the interval width from a finite bound, so a fit pinned at a bound does not start the next soundings on it. The value is stored with the latest frame that contributed to it and expires once a sounding is more than `max_frame_gap` frames from that frame; an expired or missing value starts at the recipe value. Only `shift`, `wavelength_calibration` and `solar_stretch` states take it, offsets that drift slowly along a footprint; other kinds are rejected when the recipe is parsed. Fire soundings and potassium candidates share their footprint's value.

The first guess changes only the initial value. The prior mean, its uncertainty and the bounds stay the recipe's, every sounding is still fitted on its own and batched fits stay batched, so the optimum is the same within the stopping tolerance; only the path to it changes. Each fit records the start in `nonlinear_initial` and its source in the prior trace's `initial_source` (`previous_footprint_median`, `base` for the recipe value, or `previous_posterior` for a walking warm start). A walking shift (`previous_accepted`) warm-starts every state of the windows it walks with from the previous accepted posterior, so on those states it overrides a carried first guess; a carried first guess cannot be set on the walking shift itself. Only `run` (and `retrieve_chunk`, which `run` uses) carries values: `retrieve` and `retrieve_batch` start every state at its recipe value. The fits of one footprint are batched in acquisition order and fitted by one task, one batch after another, so the start values depend on that order and on `sounding_batch_size`, not on thread scheduling: without batching, each footprint has at most one sounding in flight. Within a batch, all soundings start from the values left by earlier batches. The carried values are not part of a sequence checkpoint: a continued run starts each footprint at the recipe value until its first batch completes.

Keep it off unless a study needs it. On orbit 58704a, carrying the shift states of the capped 771 nm, heritage 757/771 nm and CO₂ recipes changed the mean iteration count by at most 1.1 % (full orbit on CUDA: 3.153 to 3.121 per fit). It moved CPU Float64 fits by at most 0.005 posterior standard deviations (Mahalanobis distance). On the device it made more fits stop without descent (471 to 572 on the full orbit; 1 to 8 in the CO₂ recipe at a batch size of 4) and made the states depend on the processing history: accepted device fits moved by up to their Newton decrement, at most 0.05σ (99th percentile 0.015σ), and the largest move of a rejected fit was 0.065σ. Fits that stall can lie farther from the optimum than they move between runs: two strong-band CO₂ device fits stopped 0.13σ and 0.26σ from it, and the default acceptance rejected both. Starting every shift 5 pm away from the carried value cost 0.3 to 0.8 extra iterations per fit and moved CPU fits by at most 0.005σ. The gain is small: 98 % of the fitted shifts lie within 2 pm (capped and heritage) or 3 pm (CO₂) of the recipe start of zero, and confirming convergence takes two to three iterations from any start. The operational and golden recipes keep the recipe value.

### Solver and spectral sources

| Table | Fields |
|---|---|
| `spectral_interpolation` | Top-level key. `"catmull_rom"` (default) or `"linear"`; see below. |
| `absco_interpolation` | Top-level key. Wavenumber interpolation of ABSCO tables onto the absorption grid: `"catmull_rom"` (default) or `"linear"`; see below. |
| `[solver]` | `algorithm` is `"safeguarded_gauss_newton"` (default) or `"gauss_newton"`. Defaults are `max_iter = 20` and `tolerance = 1e-4`. `jacobian` is `"analytic"` (default) or `"finite_difference"`; see below. `acceptance` decides which finished fits downstream products use: `"decrement_bounded"` (default) accepts converged fits and `no_descent` fits whose Newton decrement √d² is at most `acceptance_decrement_bound` posterior standard deviations (default 0.05); `"converged_only"` accepts converged fits only. See the [retrieval guide](retrieval.md#Fit-acceptance). |
| `[spectroscopy.GAS]` | Omit the table or use `source = "prepared"` to read layer optical depths. Use `"cross_section"` to read per-layer cross sections combined with the scene's gas columns. The file-backed choices are `"absco"`, `"interpolation_lut"`, and `"hitran"`. Each requires `file`. HITRAN also requires `edition` and selects the named species from that file. The file must hold a line of the species whose wings reach each window that uses it. |
| `[solar]` | `source = "prepared"` (default) reads a spectrum from the scene. `source = "tabulated"` loads a fixed spectrum from `file` or disjoint bands from `files = ["band1.dat", "band2.dat"]`. `source = "solar_spline"` reopens AtmosphericAbsorption cubic solar files with the same `file` or `files` syntax. Every buffered fit interval must lie inside one table. `source = "toon"` synthesizes the spectrum from the specified `file`, for example `"solar_merged.108.gz"`. For Toon, `disk_fraction` is the fraction of the solar diameter viewed, from 0 to 1, and defaults to 1. `line_margin_cm1` defaults to `inf`. Set it to `90` for GGG-style window-level line selection on the same synthesis grid. |

A tabulated solar file has two whitespace-separated columns, vacuum wavelength in nm and dimensionless disk-integrated transmission. Wavelengths must be finite, positive, and strictly increasing. Transmission must be finite and nonnegative. Blank lines and comments starting with `#` are accepted. The path is relative to the recipe, and the output records the file's SHA-256. The samples must cover every window's fine ILS grid over its Doppler factors and finite wavelength shift bounds. IMAP-DOAS interpolates between the supplied samples.

The [scene format](../scene.md) lists the input arrays, units, and instrument response conventions.

## Run file

Set `run_version = 1`, `recipe`, `output`, and exactly one of `scene` or `[oco]`. `backend` is `"cpu"` (default) or `"cuda"` for NVIDIA. `"cuda_footprint"` enables the measured-footprint convolution for eligible native FP32 batches (see the [performance guide](performance.md#Detector-convolution-on-CUDA)). `precision` is `"Float64"` (default) or `"Float32"`. `sounding_batch_size` is the largest number of independent soundings fitted by one batched solve. It defaults to 256 on CUDA and 1 on CPU, where one keeps the per-sounding solver. Soundings in one batch share a window layout and detector sampling, for example one OCO footprint. Each keeps its own atmosphere, geometry, priors, bounds, detector mask and products, and the output keeps acquisition order. Recipes with `previous_accepted` states always fit one sounding at a time in acquisition order. Screened potassium windows, prepared radiative-transfer models and CPU groups that use the dense per-sounding solver are also fitted scene by scene, so the solver choice never depends on the batch size. `layer_optics` is `"full_layers"` (default), `"archived_absco_subcolumns"` or `"batched_layer_sums"`. The last one evaluates the ABSCO layer optical depths of eligible CUDA windows for a whole batch on the device (see the [spectroscopy guide](operational-spectra.md)); everything else keeps full host layers. Only Float32 runs with Float32 ABSCO tables on the CUDA architecture are eligible. `float32_table_nodes` is `"warn"` (default), `"error"` or `"allow"`. It decides what happens when a Float64 run, or a run with batched device layer sums, reads ABSCO tables whose node wavenumbers are stored as Float32. Rounded nodes bias the layer optical depths (see the [performance guide](performance.md)). The optional `[product]` table chooses the product format and content; without it the run writes an uncompressed netCDF (CDF-5) file without spectra or prior trace (see [products](products.md)).

```toml
run_version = 1
recipe = "recipe.toml"
scene = "scene.h5"
output = "result.nc"
```

`imap-doas validate run.toml` checks what `run` would refuse, without fitting or writing: the keys, the input files, the output path (it exists, cannot be written, or another run is writing it), the declared product and the preparation of every selected sounding.

For native OCO, use `[oco]` in place of `scene`. The recipe needs reflected-sun windows within the available detector bands, a Toon, tabulated or solar spline source, and file-backed spectroscopy for every fitted or fixed gas.

```toml
run_version = 1
recipe = "oco_recipe.toml"
output = "oco_result.nc"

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
| `workers` | Maximum simultaneous native soundings, capped by the Julia thread count and by distinct footprints for a walking prior. Defaults to the CPU thread count, or one CUDA worker when soundings are fitted one at a time. With `sounding_batch_size` above one, CUDA workers only prepare soundings and default to eight (`NVIDIA_PREPARATION_WORKERS`), capped by the thread count. |
| `[oco.pixel_ranges]` | Optional inclusive `window_ID = [first, last]` detector pixel bounds, using one-based indices. The recipe wavelength interval still applies. |
| `oco.detector_pixel_map` | A TOML file relative to the run file, or an inline table with the same structure. Fixed one-based pixel ranges override wavelength selection for the named windows. A window may use one of the two pixel selection options. |
| `[oco.excluded_detector_pixels.BAND]` | Detector pixels that no fit uses, by band (`o2`, `weak_co2`, `strong_co2`) and footprint: `1 = [46]` excludes one-based pixel 46 of footprint 1. For pixels known to be bad that their L1B flag does not mark, or that `detector_quality` keeps. Default: none. The product records them in `oco_settings_toml`. |
| `[oco.gas_vmr]` | Dry-air mole fractions between 0 and 1, keyed by species. O₂ defaults to `0.2095`. Supply values for the other gases the recipe uses, and only for those. H₂O comes from Met specific humidity. |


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

### Quick potassium emission diagnostic

Set this top-level key in the **run** TOML, before the first table.

```toml
detect_potassium_emission = true
```

The quick screen tests the fitted detector radiance residuals of reflected-sun
windows for terrestrial K I D1 emission at 770.108 nm (vacuum). It uses the
measured instrument response, telluric Doppler factor and fitted wavelength
calibration of each sounding. It selects the first covering window with enough
usable channels in fit-group order. The standard 771 nm SIF window covers the
line. The diagnostic leaves the SIF fit and external fire label intact.
A run whose windows do not contain the line is an error.

The screen fits a signed apparent line area and a local linear baseline
using the supplied detector noise. The area uncertainty increases when the
local residual scatter exceeds that noise. It tries Lorentz half-widths of
7.5, 15, 30 and 45 pm. Both candidate tiers require usable support on both
sides of the line. A candidate needs a score of at least 5 and a score of at
least 2 after dropping the pixel with the strongest positive contribution.
A weak candidate needs scores of at least 2.5 and 1.5, respectively. The background fit
must meet the recipe's solver acceptance criterion. The screen bypasses the
global reduced χ² ceiling because real emission can raise that statistic.
The score is conditional on the fitted background and is sensitive to solar
and telluric model residuals. Weak candidates are useful for reviewing
unusually high SIF or poor residuals. Part of a weak line can be absorbed by
the SIF fit, and the two thresholds are nominal scores across the four
templates. For shift-only native fits, the screen caches convolved templates
by footprint at 0.5 pm intervals. It evaluates the exact profile for more
general wavelength calibration and near screening cutoffs.

The line position, template widths, detector support and thresholds above are
the defaults of `src/parameters/potassium.toml`, which names every
parameter. All thresholds and support limits are nominal: none has been
calibrated on real data yet. For Gaussian scores, one template exceeds the
candidate threshold of 5 with one-sided probability 2.87 × 10⁻⁷, the best of
the four widths at most 1.15 × 10⁻⁶ per sounding. That gives at most about
0.05 false candidates per granule (about 4.5 × 10⁴ soundings) and about 0.8
per day (about 6.6 × 10⁵ soundings in 14.6 orbits); a single template exceeds
the weak threshold of 2.5 with probability 6.2 × 10⁻³. Real residuals are not
Gaussian, and the actual rate has not been measured. A run overrides single values in a `[potassium_quick]` table; the
table needs `detect_potassium_emission = true`, and unknown keys are errors.
Its results are the `potassium_quick_*` columns; the `<group>__potassium_screen_*`
variables belong to the recipe's fitted potassium detection instead.
The product records the values used.

```toml
detect_potassium_emission = true

[potassium_quick]
min_snr = 6.0
lorentz_hwhm_pm = [7.5, 15, 30]
```

| Key | Default | Meaning |
| --- | --- | --- |
| `center_nm` | 770.108 | Vacuum rest wavelength of K I D1 (`POTASSIUM_D1_VACUUM_NM`) |
| `gaussian_hwhm_nm` | 0.002 | Gaussian (thermal) half-width of the emission template |
| `lorentz_hwhm_pm` | 7.5, 15, 30, 45 | Intrinsic Lorentz half-widths tried, one template each (the bank of the fitted detection below) |
| `half_window_nm` | 0.22 | Half-width of the detector interval fitted around the line |
| `flank_fraction` | 0.5 | Pixels farther from the line than this fraction of the half-window are flank pixels, which constrain the baseline |
| `min_flank_pixels` | 2 | Usable flank pixels required on each side |
| `min_detector_pixels` | 7 | Fewest detector pixels of a window for it to be screened |
| `core_sensitivity_fraction` | 0.25 | A pixel above the template's half maximum is a usable core pixel when its sensitivity (template over noise) reaches this fraction of the most sensitive core pixel |
| `min_core_pixels` | 2 | Usable core pixels required |
| `min_snr`, `min_leave_one_out_snr` | 5.0, 2.0 | Candidate: score, and score without the strongest positive pixel |
| `weak_min_snr`, `weak_min_leave_one_out_snr` | 2.5, 1.5 | Weak candidate: the same two scores |

Rejected scenes, scenes with multiple spectra in one row and scenes with
insufficient usable data or spectral coverage receive an `insufficient_data`
status. See the [product fields](products.md#Quick-potassium-screen).

### Potassium candidates and confirmed fires

Place exact integer L1B sounding IDs from an external fire classification in the run TOML.

```toml
[fire]
sounding_ids = [2020090720562104]
```

One list can serve many orbits. The product counts the run's soundings on the list in `fire_sounding_ids_matched`, and a run that contains none of them gives a warning.

The OCO example `examples/oco2/potassium_detection.toml` also screens spectra independently of the catalog. Add a `potassium_width` state to the window's `states` list and configure the search in pm. The nonlinear state fits the intrinsic Lorentz half-width. The Gaussian half-width is fixed in the potassium table. The detection keys default to the `[detection]` table and the shared `lorentz_hwhm_pm` of `src/parameters/potassium.toml`, the values shown below.

```toml
[windows.w770.potassium.detection]
lorentz_hwhm_pm = [7.5, 15, 30, 45]
min_snr = 3.0
min_core_pixels = 2
core_sensitivity_fraction = 0.25   # core channel: sensitivity ≥ this fraction of the largest
clean_noise_ratio = 1e5            # clean channel: noise below this multiple of the median noise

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
sampled in the telluric frame before the ILS. Tabulate its full span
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

The [Doppler guide](retrieval.md#Detector-calibration-and-Doppler) gives the
sign, parameter conversion and covariance transform.

Use `kind = "residual_atmospheric_velocity"` to fit the displacement of the
gas lines relative to the solar lines and the detector, as a velocity in m/s
of the absorbing air; it moves only the gas optical depths. Specify finite
lower and upper bounds; the gas grid of a native OCO window is widened by
them. Without `mean` and `sigma` or a `prior` table the state receives the
Gaussian prior of `src/parameters/atmospheric_velocity.toml`, 0 ± 10 m/s.
A window accepts one such state and needs a fixed or fitted gas.

```toml
[states.atmospheric_velocity_757]
kind = "residual_atmospheric_velocity"
unit = "m/s"
lower = -100.0
upper = 100.0
```

A window that already fits a `shift` and a `residual_solar_velocity` gains
almost no information from it: the three move the gas and solar lines in only
two independent ways (see [identifiability](retrieval.md#Detector-calibration-and-Doppler)).
`examples/oco2/native/modern_sif_atmospheric_velocity_recipe.toml` is the
modern SIF recipe with the state added to both SIF windows, for that comparison.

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
The product stores each ratio per sounding as `column_ratios__<id>__value`,
`column_ratios__<id>__sigma` and `column_ratios__<id>__status`, with the operand
columns and their statuses, and the cloud decision as `cloud_screen__category`
and `cloud_screen__status`, all for the first measurement column of the scene.
`cloud_screen__category` stores one code per class (`flag_meanings`); its
attribute `idp_category_values` gives the IDP category of each code. IDP
categories run from 0 (clearly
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
