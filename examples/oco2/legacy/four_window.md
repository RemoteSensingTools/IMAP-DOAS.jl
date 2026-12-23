# Four native OCO-2 windows on orbit 58704a

The [recipe](four_window_recipe.toml) fits the two fluorescence windows and the
weak and strong CO₂ windows independently to L1B radiances and L2Met. All four
use the measured ILS and a common full-disk Toon 20240731 line list. The
native solver fits a residual wavelength shift in each window and a separate
solar stretch at 771 nm. The archived geometry uses Kasten–Young air masses
and admits solar zenith angles strictly between 0° and 85°. SIF is a signed
relative offset in the two quadratic log-radiance fits. The gas windows use a
cubic detector polynomial on the convolved spectrum in radiance space.
Each gas window fits two H₂O and three CO₂ subcolumns with archived pressure
fractions and relative prior uncertainties. The default CO₂ input is a
uniform 379.01358 ppm dry prior from the B11.2 prior column and dry-air
column at frame 5305, footprint 4. The archived
atmosphere uses matched Met humidity and mean footprint surface pressure,
with latitude and terrain elevation from the sounding.

| Window | B11.2.05 comparison pixels | Archived v42_4 pixels |
| --- | --- | --- |
| 757 nm | 38–89 (52) | 30–92 (63) |
| 771 nm | 780–833 (54) | 780–833 (54) |
| Weak CO₂ | 210–454 (245) | 230–384 (155) |
| Strong CO₂ | 100–382 (283) | 100–382 (283) |

The B11.2 CO₂ maps were checked against the ordered measurements in L1B for
all positive, physically valid IDP spectral samples in the orbit. Fixed maps
retain native detector IDs and apply the native radiance and quality mask.
The archived detector policy admits finite signed radiance in the gas fits
and keeps spatial-only O₂ flag 2 through detector 100. The
CO₂ and H₂O ratios divide the respective weak-band retrieved column by the
strong-band column. The 771 nm O₂ ratio divides its fitted column by its
reference column. The product also carries the archived postprocessor's
cloud-screen fields (`cloud_screen__*`). See the [ratio validation](ratio_validation.md) for
field definitions and the IDP comparison.

## Run the example

The ABSCO directory must contain the original AER `o2_v52.hdf`,
`co2_v52.hdf` and `h2o_v52.hdf`. Staging reads two continuous
spectroscopy slices per gas and combines their nodes on the common
pressure, temperature and broadener axes. The same saved lookup tables
load on CPU or CUDA and can be reused for different sounding selections. The
staged recipe declares continuous wavenumber ranges so a moved or widened
window cannot interpolate across the unsampled gap between the bands.
The tables keep the wavenumbers of the ABSCO files in Float64. The statistics
in this guide and in the [ratio validation](ratio_validation.md) come from
tables with wavenumbers rounded to Float32. On the four soundings of the run
file, the exact wavenumbers raise XCO₂ by 0.09–0.10 ppm in the weak band and
0.02–0.06 ppm in the strong band. They leave the SIF estimates unchanged and
the 771 nm O₂ scale within 0.05 posterior standard deviations.
Use the matching orbit 58704a L1B, L2Met and local Toon line list.

```sh
julia --project=examples/oco2/native examples/oco2/legacy/four_window_stage.jl \
    "$L1B" "$MET" "$ABSCO_DIR" "$TOON_FILE" ./four-window
OPENBLAS_NUM_THREADS=1 julia -t 16 --project=examples/oco2/native \
    bin/imap-doas run ./four-window/four_window_run.toml
```

The staged [run](four_window_run.toml) selects frames 2348, 4189, 5305 and
5306 at footprint 4. Its product keeps the spectra and the prior trace
for the comparison scripts below. For the orbit, remove the `frames` and `footprints`
selections and choose a new output filename. For CUDA, set
`backend = "cuda"` in a copy of the staged run, give it a new output
filename and run it with `--project=examples/cuda`.

Supply `--archive-root "$IMAP_DOAS_TRUNK"` before the positional staging
arguments to use the archived pressure-dependent CO₂ prior. Staging verifies
its SHA-256 from the [frozen manifest](oco_v42_4.toml) and copies the profile
beside the recipe. Supply `--archive-pixels` to select all four v42_4 detector
intervals from the same manifest. Add `--archive-solar` with `--archive-root`
to select the three verified v42_4 disk spectra by wavelength and pass `-`
in the Toon-file position. These options can be combined.
The example integrates the two O₂ windows at 0.125 pm and both CO₂ bands at
0.5 pm. In 487 paired fits, halving the O₂ spacing again changed the 771 nm
column ratio by less than 0.040 posterior standard deviations at the 95th
percentile. For CO₂, the 95th-percentile absolute difference between 0.5
and 0.25 pm was 0.27 ppm in the weak band and 0.041 ppm in the strong
band on the common clear sample. The [oxygen convergence
study](oxygen_grid.md) includes the footprint, SIF and solar-source checks.
A verified C++ replay also requires the original ABSCO
binaries, solar tables, atmosphere inputs and matched raw output listed in
the frozen manifest.

## Timing the native pipeline

The [pipeline profiler](../native/profile_pipeline.jl) uses the streaming run
and includes the L1B and Met reads, preparation, retrieval and product writes.
Give it a small warm-up run and a larger run with the same science and
backend. Source loading is measured once per run. Stage times sum work
across threads and can exceed elapsed wall time.

With Float64 on a Xeon Platinum 8462Y+ and one BLAS thread, 512 evenly
spaced sounding slots gave the following warm medians of three complete
runs with the original sparse instrument response. The GPU used one NVIDIA L40S, 16 Julia threads and eight concurrent
soundings. The CPU used 16 threads and 16 concurrent soundings. Both paths
wrote spectra, covariances and all attempted sounding IDs to the product.

| Integration spacing (O₂ / CO₂) | CPU | GPU |
|---|---:|---:|
| 2 / 2 pm control | 20.50 s | 29.87 s |
| 0.125 / 0.5 pm | 61.46 s | 53.05 s |

At the refined spacing, cumulative CPU worker time on the instrumented
run was 427 s fitting and 297 s preparing scenes. Preparation included
164 s in layer spectroscopy and 72 s in solar synthesis. Native input
and product writing took 10 and 16 s. On the GPU, timing includes transfer
and synchronization. Shared host load and output storage affect wall time.

Julia profiling on 64 soundings attributed about 54% of the samples inside
the solver to applying the measured instrument response. Each detector uses
a contiguous wavelength interval, so the CPU can apply its original weights
with InstrumentOperator's compact convolution. Individual convolutions ran
2.08–3.78 times faster across the four windows and one to five input spectra.
In three interleaved runs on the same machine and Julia process, the median
complete time on 512 sounding slots fell from 50.25 to 44.77 s. All 1,948
window statuses and 512 cloud categories agreed. The largest spectral RMS
change among paired converged fits was 8.6 × 10⁻⁹ detector-noise standard
deviations. Irregular responses retain sparse multiplication.

With two full-orbit CPU jobs active on the host, another three-run benchmark
took 63.25 s on CPU and 53.70 s on the L40S for the same 512 sounding slots
at 0.125 / 0.5 pm. All 1,948 fit statuses, detector masks and cloud classes
matched between backends. Across the 1,901 paired converged fits the largest
spectral RMS difference was 9.21 × 10⁻⁷ detector-noise standard deviations,
and the largest state difference was 3.54 × 10⁻⁶ posterior standard deviations.

The complete refined-grid orbit used 32 CPU threads. It processed 53,616
sounding slots (211,968 window fits) in 4,751.89 s, or 11.28 slots/s,
wrote 8.43 GB and reached 17.44 GiB resident memory. Fitting took 59,561
cumulative worker-seconds. Scene preparation took 50,987 worker-seconds,
including 27,384 for layer spectroscopy and 13,531 for solar synthesis.
The reader and writer spent 529 and 3,680 s respectively, overlapping the
workers. The sparse reference took 4,357.97 s with a different mix of jobs
sharing the host. Use the interleaved 512-slot timings above to isolate
the cost of the instrument response.

On the two complete Float64 products, all 211,968 window statuses and all
53,616 cloud decisions agreed. The detector masks, usable SIF flags and
gas-ratio validity also agreed. Across 205,585 paired converged fits,
the largest spectral RMS change was 0.000108 detector-noise standard
deviations, and the largest fitted-state change was 0.000789 posterior
standard deviations. Both occurred in the 771 nm window.

The operational comparison uses Float64. On 128 sampled slots, Float32 CPU
and Float64 CPU both converged at 757 and 771 nm on the same 118 soundings.
Eight Float32 cloud classifications became unavailable when a gas fit
reported no descent. In those cases the terminal modeled spectra differed
by at most 0.00182 detector-noise standard deviations RMS and both
precisions placed gas abundances at lower bounds. Product quality flags
retain the actual solver status.

On one L40S, three warm runs over the same 128 slots took a median 18.28 s
in Float64 and 16.27 s in Float32. Both precisions retained all 118 SIF
fits per window. Nine of the 103 Float64 gas ratios with valid cloud
categories became unavailable in Float32. Among paired converged 771 nm
fits, the median and 95th percentile spectral RMS differences were 0.018
and 0.050 detector-noise standard deviations. The operational defaults
therefore use Float64 on both backends.

A complete 2 pm control streamed 53,616 sounding slots on 32 CPU threads
in 1,297.33 s (41.33 soundings/s). It wrote 8.43 GB and reached 8.94 GiB
resident memory including Julia and spectroscopy tables. All 211,968
window records agreed exactly in state, covariance, spectrum, detector
mask and status with an independent full-orbit baseline plus selective
reruns of previously stalled soundings. The full-run reader and writer
accounted for 150 and 1,126 s of elapsed time, respectively, overlapping
worker computation. To reproduce the coarse grid, remove the window-specific
grid table and set `grid_step_nm = 0.002` under `[oco]`.

Earlier 32-thread controls with the previous scheduler ran at 30.57
soundings/s with Kasten–Young geometry alone and 27.30 soundings/s with
the archived atmosphere, CO₂ pressure profile and signed detector policy.
In a separate 512-sounding comparison at 2 pm, tabulating the same Toon
list at 0.25 pm reduced cumulative solar work from 17.02 to 1.04 s and
wall time from 25.30 to 25.08 s. Three fit statuses and two cloud categories
changed. The default recipe uses direct synthesis.

## Gas states at active bounds

The safeguarded CPU and CUDA fits use the same bounded Gauss–Newton
implementation. When a gas multiplier reaches zero, the solver checks the
projected objective gradient and solves the local step over the free
coordinates. It can backtrack along a projected gradient if the restricted
step stalls. The bounded solver can then relinearize once from that accepted
state using shorter finite-difference probes. That retry stays within the
iteration limit and requires a non-increasing objective. Reported covariance
remains the local unconstrained curvature estimate at the fitted state.

Holding geometry, spectroscopy and the sounding selection fixed, the bounded
solver recovered 15 of 30 weak and 44 of 50 strong fits previously labeled
`no_descent`. The median decrease in the measurement-plus-prior objective
for these previously stalled fits was 3.98% in weak CO₂ and 92.17% in strong
CO₂. The projected check also found previously reported convergence at
states with additional feasible descent. Independent re-evaluation at
remaining stalled points gave median feasible decreases of 0.00165% in
weak CO₂ and 0.000202% in strong CO₂. The product retains the solver status
for each window, and the column ratios record availability independently.

In 12 remaining gas stalls, the sign of the profiled objective's wavelength
slope at the 0.05 pm probe was opposite its sign at a 0.000003 pm probe. An
independent bounded least-squares solve found feasible improvements on
these cases. On 512 soundings using the archived geometry, atmosphere,
CO₂ pressure table and signed detector policy, the one-time retry recovered
9 weak, 14 strong and 8 fluorescence-757 fits. All previously converged
fits retained their status, and simultaneous CO₂ and H₂O ratio availability
rose from 416 to 433 soundings.

At the 2 pm grid used for the full archive-profile baseline, 8,536 soundings
had at least one stalled window. Rerunning those exact frame and footprint
pairs with the shorter-probe retry recovered 788 fits at 757 nm, 710 weak
CO₂ fits and 1,562 strong CO₂ fits. This added 1,319 usable CO₂ ratios and
1,317 usable H₂O ratios. A check on the 512-sounding sample found bitwise
agreement between selective reprocessing and repeating the entire sample
with the same solver. The recipe uses independent sounding priors, so selecting
the stalled cases preserves the inputs to each fit.

## Compare continua and spectral sampling

The [gas-only grid study](gas_grid.md) reports CO₂ column, fit-status and cloud-class changes alongside CPU timing.

To evaluate the gas windows' continuum degree, use the staged run TOML with a
representative frame selection. The following runs keep the SIF windows,
detector pixels, gas priors, spectra and post-ILS continuum placement fixed.
The baseline file uses the archive's cubic detector polynomial. The three
trials use Legendre polynomials in wavelength. Their science settings are
stored in each product.

```sh
julia -t 16 --project=examples/oco2/native examples/oco2/legacy/continuum_sensitivity.jl \
    RUN.toml trials
python examples/oco2/legacy/compare_sensitivity.py "$L1B" "$IDP" degrees.csv \
    baseline.nc trials/legendre_{2,3,4}.nc
```

The comparison uses common successful sounding IDs per band. It reports
how many fits converge in each trial, median residual RMS in units of the
same IDP channel noise, and the CO₂ column difference in ppm using the
official dry-air column for both fits. To check fine-grid convergence, vary
the relevant `[oco.window_grid_step_nm]` entry or the common spacing for
windows without an override in copies of the run file and pass their products to
the same comparison. For a four-window CPU/CUDA check on identical science
inputs, run `compare_backends.py CPU.nc CUDA.nc backend_differences.csv`.
Use `--workers 8` for a full orbit. The report includes state changes in
posterior standard deviations, spectral changes in detector-noise units,
and paired fit and cloud statuses. Use `--compare-revisions` for a change
to IMAPDOAS itself. Spectroscopy, observations, recipe and dependency
fingerprints must still agree.
Plot a matched sounding with `plot_four_window.py RESULT.nc SOUNDING_ID figure`
to obtain measured and modeled spectral radiance and a residual panel with its
per-channel noise for each window.

For a solar-only control across all four windows, the script below uses the
v42_4 inputs, the JPL disk-integrated 2024 table at 0.01 cm⁻¹, and the Julia
line-list generator. It evaluates the latter directly on the retrieval grid
and as tables at 0.01 and 0.0025 cm⁻¹. Comparing the two Julia tables tests
solar sampling alone. Each product records its input digests. Supply a staged run that already uses the 2024 full-disk
Toon list.

```sh
julia -t 16 --project=examples/oco2/native examples/oco2/legacy/compare_four_solar.jl \
    RUN.toml "$IMAP_DOAS_TRUNK" "$JPL_DIR" solar-trials
python examples/oco2/legacy/compare_sensitivity.py "$L1B" "$IDP" solar.csv \
    solar-trials/{julia_fine_grid,toon_lines,jpl_posted,julia_posted_grid,v42_4_solar}.nc \
    --sif-summary relative_sif.csv
```

On 62 B11.2 probably or very clear soundings in the 512-sounding sample,
the archived cubic detector continuum gave a median weak-band column
difference of −4.04 ppm. Legendre degrees 2, 3 and 4 gave −4.00, −4.03 and
−3.94 ppm using the same IDP dry-air column. Fine-grid spacing had a
larger effect. With the cubic detector continuum, the weak-band medians
at 2, 1, 0.5 and 0.25 pm were −4.04, −3.42, −3.26 and −3.18 ppm.
The corresponding strong-band medians were +0.20, +0.46, +0.55 and +0.56
ppm. All four fits use the original calibrated detector pixels.

On the same clear sample, changing from the 2024 solar disk table to the
three archived solar files at fixed 2 pm retrieval spacing gave a median
weak-band difference from IDP of −4.14 ppm. Solar choice has a larger
effect on historical fluorescence. With all five solar variants converged,
there were 486 paired 757 nm and 485 paired 771 nm fits. Against the Julia
2024 table at 0.0025 cm⁻¹, the posted JPL 0.01 cm⁻¹ table changed median
relative SIF by −0.0047 and −0.0055 percentage points of continuum. The
archived solar files changed it by −1.020 and −0.842 percentage points.
Direct line synthesis on the 2 pm retrieval grid gave −0.075 and −0.096
percentage points. Solar tabulation and numerical integration spacing
therefore need separate convergence checks.

At the recommended 0.125 pm O₂ and 0.5 pm CO₂ integration spacing, all
five solar references gave usable paired relative SIF on 487 soundings in
each window. Relative SIF differences below are percentage points of continuum,
with the Julia 0.0025 cm⁻¹ full-disk table as the reference.

| Solar source | 757 nm median | 757 nm 95th percentile absolute | 771 nm median | 771 nm 95th percentile absolute |
|---|---:|---:|---:|---:|
| Direct Julia line synthesis | +0.00005 | 0.00023 | +0.00011 | 0.00034 |
| JPL posted 0.01 cm⁻¹ table | −0.00469 | 0.00495 | −0.00550 | 0.00565 |
| Julia 0.01 cm⁻¹ table | −0.00464 | 0.00491 | −0.00547 | 0.00562 |
| Archived v42_4 spectra | −1.02238 | 1.06114 | −0.84260 | 0.86783 |

On 62 commonly converged clear IDP soundings, substituting the fine table
for direct synthesis changed fitted weak and strong CO₂ by less than
0.00018 ppm at the 95th percentile, using the archived dry-air column.
On the full 512-slot sample, four weak-band fits changed convergence status
(two in each direction), changing four cloud decisions. All successful
SIF fits retained their status.

Pass `--tabulate-toon` to the staging command to generate the 0.0025 cm⁻¹
tables once from a local line list. Each band header identifies the generator,
line-list digest, spacing and disk fraction. The product records the
table digests. Three interleaved warm runs on 512 slots and 16 CPU threads
took a median 60.19 s with direct synthesis and 63.93 s with the fine table
on the shared host. Direct line synthesis remains the default.
