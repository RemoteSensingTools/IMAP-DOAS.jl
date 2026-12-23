# Three-band OCO retrieval from native files

Run two consecutive frames across all eight footprints of OCO-2 granule 58704a with its matching L2Met. This example fits an apparent far-red SIF amplitude and O₂ scale in 771.08–771.73 nm, and independent CO₂ scales in weak and strong CO₂ windows. All three fits include Met water vapor. The 1 nm CO₂ intervals test the native data path. For trace-gas analysis, the [broad-window degree study](trace_gas/README.md) uses archived IDP channel intervals and tests the continuum against held-out spectra. The historical IDP and calibrated SIF products have additional requirements.

For the wider OCO-2/OCO-3 research retrieval, the `studies/longwave-sif` setup fits one apparent SIF amplitude over **771.08–772.30 nm**. Its [window comparison](../../../docs/red-window-study.md) gives the effective detector coverage and measured precision on both missions.

From the IMAP-DOAS.jl checkout, install the native example dependencies and run the retrieval.

```sh
julia --project=examples/oco2/native -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/oco2/native examples/oco2/native/stage.jl "$L1B" "$MET" my-orbit
julia --project=examples/oco2/native bin/imap-doas run my-orbit/run.toml
```

The staging step writes the example TOMLs to a new directory and obtains the Toon and HITRAN line lists through AtmosphericAbsorption.jl. It records paths to your existing mission files. Run one staging command at a time: they share the line-list cache of AtmosphericAbsorption.jl, and a second download at the same time can leave a list incomplete. To use already available spectroscopy, copy the two TOMLs and set their paths directly. The default selections refer to frames 5305 and 5306 of `oco2_L1bScND_58704a_250715_B11213r_250811204620.h5`. For other granules change or omit the frame selection.

For a result with native detector radiances, plot one sounding by its full ID.

```sh
python examples/oco2/legacy/plot_four_window.py my-orbit/native_result.nc SOUNDING_ID spectral_fit
```

The PNG and PDF show measured and modeled single-polarization radiance above the residual and ±1σ detector noise. A joint fit has one panel per window, with its own calibrated radiance scale. The example run keeps the spectra in its product (`[product] spectra = "all"`); the plotting script uses Python with netCDF4, NumPy and Matplotlib.

## Run settings

An `[oco]` table replaces the prepared `scene` file. All file paths are relative to their owning TOML. Omit `frames` or `footprints` to select all available indices along that axis. An explicit list contains individual one-based native indices. The runner processes frames in acquisition order and keeps each footprint's shift history across frames. The optional `[oco.pixel_ranges]` table maps window names to inclusive one-based pixel intervals. Those limits intersect the wavelength interval. The OCO-2 and OCO-3 science windows can therefore use identical wavelength bounds.

InstrumentOperator.jl opens the native variables and constructs the detector response. Each window selects a band by its calibrated wavelength range. The adapter supports grouped L1B with grouped or reduced (flat) OCO Met. It joins by the full sounding ID and checks for missing or duplicate matches. It uses `Metadata/MaxMS` in the photon/background noise model and excludes statically flagged pixels, nonpositive or nonfinite radiances, invalid noise, and samples at or above the reported saturation limit when available. Each band is normalized by its measured continuum photon radiance. Two separate velocity fields shift the atmospheric and solar spectra. The reflected path uses plane-parallel geometric air masses. The adapter infers pressure interfaces from the Met sampling levels and clips layers to the appropriate band's footprint surface pressure. The air mass of each layer is its pressure thickness over local gravity: WGS 84 normal gravity at the L1B sounding latitude, reduced to the height of the layer above the L1B sounding altitude (`hydrostatic_moist_masses` in [hydrostatic_layers.jl](../../../src/model/hydrostatic_layers.jl)). Compared with a constant 9.80665 m s⁻² this raises the air column by 0.50 % at the equator and 0.24 % at 45° for a surface at sea level, and lowers it by 0.03 % at the poles. Specific humidity supplies the H₂O column, and constant dry-air priors for other gases are supplied through `[oco.gas_vmr]` (O₂ defaults to 0.2095).

Select a file-backed gas provider and a Toon or tabulated solar spectrum in the recipe. Each fit uses the existing IMAP-DOAS model and OptimalEstimationRetrievals solver. `grid_step_nm` is the **fine-grid** spacing; the detector pixels and measured ILS retain their native sampling. The [grid convergence study](grid_convergence.md) compares speed, SIF, pressure and fit stability with fixed detector samples.

Set `[oco] atmosphere = "oco_v42_4"` to apply the archived IMAP layer
integration. It uses the original Met centers, recursive pressure interfaces,
the mean of the sounding's Met band surface pressures, and latitude- and
height-dependent gravity starting at the sounding's L1B altitude. Its hypsometric integration retains
signed weights where the recursive interfaces reverse. H₂O remains a
nonnegative dry-air mole ratio derived from the archival `1.6068q` wet mole
fraction. Other gases use their supplied dry-air profiles. The output records
the atmosphere mode in `oco_atmosphere` and `oco_settings_toml`. The default
`"hydrostatic"` uses the calculation above. Both modes require L1B latitude and
altitude. The archive mode cannot be combined with fitting a reflecting
pressure boundary.

### Modern SIF recipe with reflecting pressure

The [modern SIF recipe](modern_sif_recipe.toml) fits three independent
windows. The 757 nm window fits an H₂O scale and holds O₂ at its Met
column. The near-770 nm window (labelled 771 nm) fits a reflecting
pressure in hPa. It uses Met pressure, temperature and H₂O with a
prescribed dry-air O₂ mole fraction of 0.2095. The 771.405 nm far-red
window uses an O₂ scale and fixed Met H₂O. The
[run template](modern_sif_run.toml) uses the OCO-2 11.2r detector
selections, Float32 on CUDA, and the residual potassium screen near 770 nm.

Copy both TOMLs to a work directory. Set the L1B, matching Met, and output
paths in the run file. In the recipe, point the solar files to saved Toon
splines spanning the fine grids around 758 and 769.5–772.3 nm, including their
Doppler and ILS margins. Set the O₂ and H₂O files to the corresponding
[ABSCO tables](../../../docs/src/operational-spectra.md). The original
multi-broadener O₂ table works if it includes a zero foreign-broadener
node. Physical O₂ layers use Met broadening and the added O₂ path uses
the dry node. For a different granule, change or omit `frames`.

```sh
julia --project=examples/cuda -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/cuda bin/imap-doas run "$WORK/modern_sif_run.toml"
```

For CPU, set `backend = "cpu"` and `layer_optics = "full_layers"` and use
the same recipe. With CUDA and `layer_optics = "batched_layer_sums"`,
the host prepares the ABSCO interpolation weights and spectral stencils.
The GPU assembles the layer optical depths for the pressure fit, including
the extra dry O₂ path, and fits the soundings. See the
[batched layer sums](../../../docs/src/performance.md#Batched-layer-sums).

The default Met-centered prior has a 300 hPa standard deviation. The fit
may range from 100 hPa to 1.3 times the measured Met surface pressure.
Both gas columns are integrated to the trial pressure within the physical
atmosphere. At higher pressures, H₂O stays at its full physical column and
only the dry O₂ path increases. This reproduces the OCO Retrieval convention
for extra O₂ absorption without assuming water beneath the surface.
For a physical cap at the Met surface, use `kind = "reflector_pressure"`
and remove `maximum_pressure_factor`.

The labels 757 and 771 nm name windows: the SIF values refer to 758.7 and
769.95 nm. Read [known limits and biases](../../../docs/src/limits.md) before
you interpret SIF or pressure, or compare them with another product.

Read the fitted value and standard error from the `reflector_pressure_771`
state. The effective policy additionally reports
`fluorescence_771nm__effective_oxygen_pressure_hpa` in the NetCDF product.
The corresponding `surface_pressure_hpa` field still reports Met.
If the surface pressure or near-surface temperature lies outside the O₂
table, the native run marks the sounding
`effective_oxygen_spectroscopy_outside_table`.

This log-radiance NetCDF example uses the native IMAP-DOAS writer. Use
the pre-ILS radiance recipe in the mission trial below for the historical
Golden L2H adapter, which expects a dry near-770 nm fit.

The [atmospheric-velocity variant](modern_sif_atmospheric_velocity_recipe.toml)
adds a `residual_atmospheric_velocity` to both SIF windows and is otherwise
identical. In these windows the fit gains almost no information from it; see
[recipes](../../../docs/src/recipes.md) before using it.

## Results and checks

The netCDF product has one row per attempted sounding along its `sounding` dimension, carrying native sounding ID, frame, footprint, the L1B quality flag and processing status. A rejected sounding retains that row, including when a requested band lacks a valid continuum or atmospheric profile. Missing Met for a selected, otherwise usable sounding is an input-pair error. Each fit group stores `<group>__<field>` variables with its own convergence status and the usual state, covariance and averaging kernel; `read_fit` returns one row's fit. A native fit also stores the radiance scale for each window (`<group>__radiance_scale_photons`) and, with the spectra kept, normalized radiance and noise, residuals, one-based detector pixels and static detector flags. Multiply normalized radiance or a fitted apparent additive radiance by its window's scale to recover native photons s⁻¹ m⁻² sr⁻¹ µm⁻¹. A `<group>__column_*` entry along `<group>__column_products` corresponds to a retrieved gas-profile scale. An apparent SIF amplitude from this example precedes any Raman or radiometric correction.

Native fit groups also record the meteorological `surface_pressure_hpa` and
the `h2o_anchor_kg_m2` slant column per window. These provide the physical
coordinates for the optional mission L2H bridge documented in the sibling
checkout at `OCO2-SIF-Retrieval/docs/l2h_product.md`. The modern bridge
expects two nonlinear coordinates per window, a common shift with H₂O at
757 nm or with reflecting pressure at 771 nm. Recipes with an additional
solar-stretch, residual solar or atmospheric velocity state use the native
IMAP-DOAS product.

All 48 fits converged for the two example frames. The stored radiances and channel uncertainties matched an independent calculation from the L1B. For frame 5305, footprint 4, CPU and NVIDIA L40S state estimates agreed within 2 × 10⁻¹¹ posterior standard deviations. Reduced χ² was 1.60, 4.39 and 17.53 for the far-red, weak CO₂ and strong CO₂ fits, respectively. The strong CO₂ residuals exceed the channel noise in this example.

To run the native reader checks on the same real files alongside the offline test fixtures, use

```sh
IMAP_OCO_L1B="$L1B" IMAP_OCO_MET="$MET" \
    julia --project=. -e 'using Pkg; Pkg.test()'
```

For NVIDIA, instantiate `examples/cuda`, change the run's top-level `backend` to `"cuda"`, and invoke the same CLI under that environment. File I/O and metadata handling run on the CPU.

### Reproduce the 48-sounding mission trial

From the repository root, stage the native 758/770 nm run in a fresh directory.
The stager reuses the replay's radiance basis, fits H₂O at 758 nm, and binds
the reflecting-pressure prior to the native Met pressure. Its
[detector map](mission_detector.toml) fixes both windows, including their
758 nm footprint dependence and the common 770 nm pixels 780–833. Each
interval was checked against every available golden spectrum on orbit
37333a. Doppler and fitted wavelength shifts act inside the forward model.
This trial uses six frames of OCO-2 orbit
37333a, all eight footprints and one injected catalog-fire flag.

```sh
WORK=$(mktemp -d)
OCO=/kiwi-data/Data/satellite/OCO2
MISSION=$(realpath ../OCO2-SIF-Retrieval)
L1B="$OCO/L1bSc/11.2r/raw/2021/189/oco2_L1bScND_37333a_210708_B11006r_220323032831.h5"
MET="$OCO/IMAP-SIF/11.2r/met/raw/2021/189/oco2_L2MetND_37333a_210708_B11006r_220321234441.nc4"
IDP="$OCO/IMAP-SIF/11.2r/raw/2021/189/oco2_L2IDPND_37333a_210708_B11006r_220323051613.nc4"
TOON=/home/cfranken/data/solar/toon/o2a/toon_2024_disk_integrated_o2a.h5
GGG=/home/cfranken/data/spectroscopy/ggg2020/atm.161
O2="$MISSION/data/absco_v52/o2_v52_dry_757p8_772p8.jls"

julia --project=examples/oco2/native -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/oco2/native examples/oco2/native/stage_mission_l2h.jl "$WORK" \
    "$L1B" "$MET" "$TOON" "$GGG" "$O2" \
    --frames=1,210,419,622,832,1157 --fire-sounding-ids=2021070822490571
julia --project=examples/oco2/native -t 4 bin/imap-doas run "$WORK/run.toml"

GOLDEN="$OCO/SIF-Mechanistic/exact_golden_ggg758_dry770_deg3deg2_grid001_v2"
TABLES="$GOLDEN/bias_correction/repeat_cycle_20210707_20210722/tables_mechanistic_raman_nbhd_pol_reflp"
julia --project="$MISSION" "$MISSION/diagnostics/write_imap_l2h.jl" \
    --input="$WORK/native.nc" --output="$WORK/native_l2h.nc" \
    --configuration="$MISSION/config/products/oco2_golden_l2h.toml" \
    --tables-root="$TABLES" --operational-idp="$IDP" \
    --cross-calibration-note="Trial using native layer optics, the surface pressure bound, and a sparse Raman neighborhood."
```

The correction uses the July 2021 golden-trained bias tables and writes a
provisional L2H. Omit `--frames` to process the full orbit. Add
`--effective-oxygen-path` to the staging command to fit the optional
[effective O₂ optical path](effective_oxygen_pressure.md) at 770 nm.
Use the local paths to the same spectroscopy if their storage locations
differ.

For the broader 512-sounding trial, omit `--fire-sounding-ids` and use
`--frames="$FRAMES"` with the eight frame blocks below. Use a fresh `WORK`
and `-t 8` with `OPENBLAS_NUM_THREADS=1` for native fitting.

```sh
FRAMES=$(julia --startup-file=no -e \
    'print(join((s+k for s in floor.(Int,range(1,1172;length=8)) for k in 0:7),","))')
```

### Stage a potassium D1 run

Add `--potassium --footprints=4` to `stage_mission_l2h.jl` for the OCO-2
L1B Science 11r footprint-4 mode with O₂-band SpikeEOF data. When combined
with `--effective-oxygen-path`, the fitted effective pressure applies to
reflected light. Surface D1 emission uses the full physical Met viewing
column. The stager reuses
the [D1 recipe](../potassium_detection.toml), records its SHA-256 and keeps the
ordinary 758/770 nm detector map. The examples validate this mode on OCO-2
footprint 4. Population detection performance and protection on other
footprints or instruments require separate validation.

A blind run leaves out the fire IDs. For the Washington example, use the
OCO-2 XS granule 32905a for 7 September 2020 and `--frames=133,134,135,136,137,138,139`.
To run with the independently matched catalog, add
`--fire-sounding-ids=2020090720562074,2020090720562104,2020090720562134`.
Orbit 32902a GL, frames 2866–2868, is the South Atlantic spike control.
Run the same staged `run.toml` through the usual native retrieval and L2H
commands, using matching L1B, Met and optional IDP for each orbit.

The raw product distinguishes catalog fires, clean spectral candidates and
core-spike ambiguity. Only catalog fires may regain an otherwise eligible
FP4 detector weight. A clean candidate or catalog fire selects the line
fit and suppresses both SIF products. A core-spike ambiguity retains the
ordinary weighted fit and flags both SIF products as unusable. The L2H
product retains every attempted sounding and carries the same decisions.
It reports signed integrated D1 area, intrinsic Voigt FWHM, formal posterior
errors, area–width covariance and a width-identifiability flag. Width is an
effective line-shape parameter. Converting it to a temperature requires
independent broadening and atmospheric information.

On the Washington run the blind screen found all three catalogued fires and
two uncatalogued candidates at frames 133 and 137. Frame 135 gave an area of
0.732 ± 0.011 mW m⁻² sr⁻¹ and intrinsic FWHM of 75.6 ± 1.4 pm with the
physical reflector setting. Supplying the
catalog left the line fits unchanged in this sample. An injected catalog
flag on background frame 139 gave only a 2.17σ fitted area and a width at
its lower bound. The product flags this width as unidentifiable. The South
Atlantic frame 2867 was ambiguous, with all nine triggered pixels retaining
their downweights and no D1 fit. The two neighboring frames were nondetections.

The [four-period 2021 validation](mission_seasonal.md) compares the native
and golden fits on additional measured nadir orbits.

## Shared OCO-3 radiance windows

The OCO-3 B11069 test uses the same 758.293–759.169 and 769.55–770.38 nm
science intervals as the OCO-2 radiance recipe. Set `oco.detector_pixel_map`
to the [OCO-3 fixed-pixel TOML](oco3_b11_detector.toml) and
`oco.detector_quality = "strict"` in the run file. Each footprint keeps
the pixels within both sampled OCO-3 dispersion calibrations. The ILS,
measurement noise, meteorology and two Doppler factors come from the
corresponding OCO-3 observations. Other calibration periods need a detector
coverage check. For a strided L1B subset, set each shift state's
`sequence = { kind = "independent" }`, since adjacent rows in the subset
are separated in acquisition time.

| B11069 orbit | Sampled slots | Eligible L1B/Met | 758 / 770 nm converged | 758 / 770 nm pass retrieval quality |
|---|---:|---:|---:|---:|
| 30537a | 512 | 439 | 438 / 439 | 433 / 427 |
| 30538a | 864 | 794 | 788 / 794 | 162 / 773 |

The test fit GGG2020 H₂O at 758 nm and effective O₂ pressure at 770 nm.
On 30538a, 601 converged 758 nm fits passed the continuum and χ² gates
but lay within 0.25 pm of the inherited ±5 pm shift limit. Both official
and native quality flags passed for 87 (758 nm) and 82 (770 nm) soundings
in the September 25, 2024 OCO-3 Lite SIF overlap on 30537a. Median native
minus Lite **unadjusted** SIF was +1.18 and +1.19 mW m⁻² sr⁻¹ nm⁻¹
in equivalent unpolarized units. The two retrievals use different spectral
models. That daily Lite file contains orbits 30529–30537, so it provides no reference for 30538a.
In a sensitivity run, ±15 pm shift bounds and a wider solar input buffer
retained the detector pixels, masks and observations. On the 616 converged
30538a pairs with an original shift of at least 4.75 pm in magnitude, the
median fitted 758 nm shift was +5.03 pm (5th–95th percentile +4.78 to
+5.43 pm). Median reduced χ² fell from 1.080 to 1.025. The 95th percentile
absolute SIF change was 0.066 of the original posterior uncertainty.
This measures registration sensitivity for the sampled calibration.
An OCO-3 mission bias or Raman calibration still requires independent data.

## Measure native processing speed

For eight CPU workers, start Julia with `OPENBLAS_NUM_THREADS=1 julia -t 8`. This gives each small linear solve one BLAS thread. Native L1B and Met reads and product writes stay in acquisition order. Threads prepare spectra and fit independent soundings in memory. For a recipe with a walking shift prior, each footprint finishes a frame before fitting its next frame. Memory use for these spectra scales with the worker count.

Set `workers = 4` inside `[oco]` to process up to four soundings concurrently.
Julia’s thread count limits this setting. The defaults use the available CPU
threads for CPU fits and one worker for CUDA fits. Concurrent CUDA workers
share one device and each needs memory for its own fit. Walking priors also
limit concurrency to the number of selected footprints.

Use the same window, precision, spectroscopy and backend in the warmup and timed runs. Select one representative frame in the warmup TOML and give the timed run a fresh output path.

```sh
julia -t 8 --project=examples/oco2/native examples/oco2/native/benchmark.jl --stream warm.toml orbit.toml
```

This measures the public run from input hashing through the final product write after Julia compilation. Omit `--stream` for small samples to measure preparation and the median of three in-memory solves separately. This diagnostic holds the selected scenes in memory. The [historical 757 nm example](../legacy/README.md) reports measured science and throughput on the same granule.

### Time the native processing stages

Run the same science recipe on a small warm-up selection and on the target
selection. Both run files are read normally. The benchmark writes temporary
products beside the requested output and removes them after recording their sizes.
Pass `--keep` before the two run files to keep the last measured product at
the configured destination for a CPU/GPU comparison. The path must be new.

```sh
OPENBLAS_NUM_THREADS=1 julia -t 8 --project=examples/oco2/native \
    examples/oco2/native/profile_pipeline.jl WARM.toml RUN.toml
```

Use `--project=examples/cuda` for CUDA runs. The two run files must use the
same backend and precision. Each retains its configured product format, batch
size and layer-optics policy.

The first time includes loading and compilation. The warmed result is the
median of three complete, uninstrumented runs. A fourth run measures L1B/Met
input, scene preparation, retrieval and sounding output. Layer spectroscopy,
solar synthesis and instrument-response preparation are also reported within
scene preparation. These nested times overlap their enclosing stage. When
several CPU workers run together, their elapsed times add across workers.
Use one CPU thread to attribute wall time and the production thread count to
measure throughput. CUDA timing includes data movement and synchronization
performed by retrieval and product construction.

On orbit 37333a, 192 measured land, water and mixed slots were fitted at
758 nm (GGG2020 water lines) and 770 nm (ABSCO O₂). Batching the layers in
AtmosphericAbsorption.jl cut the warm median on one L40S with eight workers
from 24.90 to 12.33 s. The cumulative worker time in layer spectroscopy fell
from 173.49 to 13.27 s, and fitting took 42.80 s in the batched run. The
eight-worker CPU medians were 27.91 and 28.24 s. These timings include product
output on a shared host. All 384 window statuses matched. Across 381 paired
converged fits, the largest GPU model RMS change was 2.39 × 10⁻¹¹ detector
noise standard deviations. Each layer retains its own pressure, temperature
and water broadening.

The full 37333a replay on one warmed L40S with eight workers took **239.50 s**
for all 9,432 slots (39.4 slots/s), including 7,540 usable input scenes
and a 366 MB raw product. Fitting took 899 cumulative worker-seconds,
scene preparation 520 (including 461 for spectroscopy), and writing 87.
The original eight-worker CPU run took 1,051 s including first-call work.
All 15,080 window statuses, detector masks and SIF usability decisions matched
the CPU orbit. Across 15,006 paired converged fits, the largest modeled
spectral RMS difference was 1.10 × 10⁻⁷ detector-noise standard deviations,
and the largest state difference was 4.91 × 10⁻⁷ posterior standard deviations.
These runs include the full atmospheric and detector preparation. Mission
Raman and bias correction run separately. The provisional CPU and GPU L2H
products had identical validity masks across all 44 datasets and 6,201 finite
740 nm SIF values. The largest 740 nm SIF difference was 3.58 × 10⁻⁷
mW m⁻² sr⁻¹ nm⁻¹.

On OCO-2 orbit 58704a, 512 soundings spaced across the orbit took 91.6 s
in the instrumented one-thread run of the four-window IDP comparison.
Scene preparation took 39.6 s, including 24.6 s in layer spectroscopy and
7.7 s in solar synthesis. Fitting took 35.3 s. Reading native inputs took
3.7 s, writing soundings 5.5 s, hashing inputs 5.4 s and loading sources
1.7 s. This includes spectra, covariance and diagnostic products for all
attempts. Timing on other hosts depends on the spectroscopy, filesystem
and number of concurrent soundings.

On the same Xeon Platinum 8462Y+ host, replacing a wait for each batch by
an ordered queue reduced two warmed 16-thread runs from 24.90 and 24.49 s
to 21.29 and 19.32 s. The compared fits, masks and cloud categories agreed
exactly. On a 128-sounding subset and one NVIDIA L40S, the original batched
scheduler took 38.94 s with one worker, 19.30 s with four and 16.06 s with
eight. Repeating the single-worker run took 38.99 s. All fit statuses and
cloud categories agreed. Each trial included input provenance and HDF5
output. The package keeps a single CUDA worker as the default to limit
device memory use.

To refine only the gas windows, keep the default spacing under `[oco]` and
add a table such as the following. Both the ILS integration grid and the
rest-frame gas grid use each window's spacing. Detector pixels and noise
stay fixed.

```toml
[oco.window_grid_step_nm]
weak_co2_band = 0.001
strong_co2_band = 0.001
```
