# Measuring retrieval performance

For a quick CPU check, run `julia -t1 --project=. examples/spectroscopy/benchmark_components.jl` from the repository root. The bundled example recovers a known CO₂ scale, checks detector quadrature independently, and reports warmed median times and host allocations in both working precisions. A native orbit additionally includes L1B and Met access, calibration, spectroscopy, quality screening and product output.

## From one sounding to an orbit

Use `examples/oco2/native/profile_pipeline.jl` with the production run TOML. The profiler changes the output path for temporary runs and uses the configured product format, layer optics and batch size. The reported output size includes the companion table when sampled spectra are written. Record the grid spacing, source hashes, backend, precision, CPU affinity, worker count, per-band usable pixels, solver iterations and convergence. Compare identical sounding IDs. For CUDA, synchronize before and after a timed region. A batch of columns sharing one instrument response is a separate experiment from processing a sequence of independent scenes.

On one Xeon Platinum 8462Y+ core, the Float64 wider-SIF fit on frame 4256, footprint 1 of OCO-2 orbit 58704a used 20 forward evaluations in three iterations. The weak and strong CO₂ fits used 65 evaluations each in four iterations, including finite differences for the posterior. These native scenes used a 0.125 pm grid and measured ILS.

| Prepared component (ms) | Wider SIF | Weak CO₂ | Strong CO₂ |
|---|---:|---:|---:|
| Apply detector response | 0.66 | 1.07 | 1.79 |
| Evaluate forward model, including response | 1.19 | 4.52 | 6.88 |
| Fit and posterior, including forward evaluations | 24.0 | 270 | 440 |

The detector application allocated zero Julia heap bytes. A prepared forward evaluation allocated 496–544 bytes. Whole-run allocations have different owners. For example, a CO₂ subcolumn fit prepares its layer optics using the measured pressure, temperature and humidity, and source files and footprint calibration have a one-time cost. Stage times can overlap when workers run concurrently. Report wall time per attempted slot and the counts of prepared and converged fits.

### Three-window production throughput

The original single-worker configuration processed **540,480 sounding slots in 18.76 minutes** across 12 complete OCO-2 granules from June, July and August. Each slot included the 757 nm, 771 nm and capped far-red retrievals. A warmed Julia process used Float32, 12 host threads, eight preparation workers, one BLAS thread, batches of 128, a 0.25 pm grid and batched layer sums. Timing included L1B and Met reads, spectroscopy, fitting, posteriors, scalar CDF-5 output and final GPU synchronization.

| Acquisition mode | Full granules timed | Attempted slots | Slots/s |
| --- | ---: | ---: | ---: |
| Nadir | 4 | 254,544 | 486.8 |
| Glint | 4 | 259,032 | 479.1 |
| Transition | 2 | 14,928 | 427.7 |
| Target | 2 | 11,976 | 437.3 |

For 2015–2024, NASA lists 61,607 retrospective L1B science granules. Applying the mean IDP frame-by-footprint count in each mode gives 3.354 billion slots. Dividing the slots in each mode by its measured rate gives **80.7 days on one L40S** or **100.9 calendar days at 80% availability**. Using each mode's fastest or slowest measured granule gives 79.0–83.4 continuous days. The estimate assumes staged input, a persistent worker and the scalar three-window product. [V11r catalog](https://cmr.earthdata.nasa.gov/search/concepts/C2248652600-GES_DISC.html) and [V11.2r catalog](https://cmr.earthdata.nasa.gov/search/concepts/C3090438902-GES_DISC.html)

### Shared-GPU production runs

Four long-lived Julia processes sharing **one L40S and 48 physical host cores** processed the same 12 full granules in **4.31 min (2,092 slots/s)**. Each process used its own run, CUDA context and output file, 12 pinned physical cores, eight preparation workers and one BLAS thread. On 64 physical CPU cores, eight eight-core workers processed the same inputs in 11.12 min (810 slots/s). Applying the measured per-mode times and worker scheduling efficiency to the same 2015–2024 archive gives **18.6 continuous GPU days**, or 23.2 calendar days at 80% availability. These rates include the scalar CDF-5 product.

This GPU measurement uses single-pass packing of ABSCO interpolation weights and views of the fixed and per-state optical depths. OptimalEstimationRetrievals.jl revision bb0eae6 distributes long QR jobs among the GPU multiprocessors. During backtracking, it factors the design and evaluates the conditional spectrum and cost together for each sounding still awaiting a decision. The detector response and the summation order within each sounding are preserved. On granule 58704a, the final revision took 75.93 s in a warmed single-worker run. Two earlier optimized repetitions took 69.49 and 72.92 s, compared with 109.23 s in the two baseline runs. Cumulative allocation dropped from 472 to 264 GB on the host and from 112 to 92 GB on the device. The largest SIF change in the two runs was 0.040 posterior σ, comparable with repeating the original GPU fit.

### Host pipeline on one L40S

On one L40S, the host side limits a Float32 SIF run: reading, preparing and
fitting. Three changes raise throughput without changing any output bit of
a run with the deterministic `cuda_footprint` convolution.

- **Block reads.** `BlockReads()` is the default. It reads each per-sounding
  L1B and Met field for one HDF5 chunk of frames at a time (419 frames for the
  OCO-2 radiance). For spectra it reads only the pixel chunks the windows use.
  A background task reads the next block while the current block's soundings
  are prepared. NCDatasets holds one lock around every netCDF-C call, which
  also serializes the reads with a netCDF-4 product writer, and the libhdf5
  below netCDF-C locks every call, so the reader task needs no lock of its own. `SoundingReads()` keeps the per-sounding reader as
  the reference.
- **Concurrent chunk fitters.** `CHUNK_FITTERS` tasks fit independent
  128-sounding chunks on the same device. They share one locked
  native-response cache. While one task builds a design on the host, the
  others keep the GPU busy. Products are still written in acquisition order. A
  run that starts each fit from the previous footprint's result keeps a single
  fitter.
- **Fewer host copies.** Stacked layer matrices are uploaded one sounding at a
  time. Padded per-sounding columns and the chunk's spectral stencils are
  assembled on the host and uploaded in one copy per array: copying each
  sounding's column separately avoided those host batches, but with four
  processes on one GPU the many small synchronous transfers made the design
  and screening stages 1.6 to 4 times slower. Each fitting task keeps these
  host batches and their device vectors from chunk to chunk (`ChunkStaging`,
  src/numerics/chunk_staging.jl), so a design rewrites them instead of
  allocating them anew; the device vectors hold the largest batch of each array
  and window until the task ends. A stack that holds only positive zeros, such
  as the reflector curvature of native OCO input (`ZeroLayerCurvature`), is
  created on the device without a transfer. The extra O₂ layer of the
  effective-path reflector is allocated with the layer optical depths instead
  of being appended.

All runs below used the three-window recipe of the throughput sections above
(757 nm, 771 nm and capped far-red windows, each fitting an O₂ scale;
`examples/oco2/native/three_window_recipe.toml`), Float32, `cuda_footprint`,
batches of 128, eight preparation workers, one BLAS thread, 12 pinned cores
per process and the scalar CDF-5 product. Each process was warmed before
timing. The documented 12-granule test processed the same 12 JJA granules
(540,480 slots) on four processes that took granules from one shared queue,
largest first. Its rate is all slots divided by the time from the common
start to the last granule's end. Each column gives one rate per repetition,
in slots/s:

| Run | Before (3920974) | After (ce8d958) |
|---|---:|---:|
| 12 granules, four processes | 2,775 / 3,062 | 4,092 / 4,746 |
| Granule 58704a, one process | 882 / 913 (medians) | 1,482 (median of 1,262–1,488) |
| Granule 58704a on each of four processes | 2,960 / 3,051 | 4,260 / 4,717 |

Other jobs shared the host, so repeated runs varied by up to 15%. On the
same day, the source revision behind the 3,448 slots/s above (11a5e50)
reached 2,846 and 2,945 slots/s. Compare only runs from one session. Products
of the full orbit, written as CDF-5 and as NetCDF-4, were identical before
and after in every variable and attribute, except the creation date and
source hash.

With one process, block reads cut the summed read time from 25 to 9 s. They
gave 1,305 instead of 1,228 slots/s with two fitters. With four processes,
the difference was within the spread. With the fitter count varied for
granule 58704a:

| Fitters | 1 | 2 | 3 |
|---|---:|---:|---:|
| One process (median slots/s) | 908 | 1,305 | 1,445 |
| Four processes (slots/s per repetition) | 2,901 / 3,164 | 3,757 / 4,281 | 4,296 / 4,825 |

The modern recipe fits an effective O₂ reflector pressure at 771 nm. Its
reflecting layers, the dry O₂ slab below the Met surface included, are
columns of the batched device layer sums (see [Batched layer
sums](#Batched-layer-sums)), so its preparation workers do no cross-section
lookups; they still reduce each layer column to weighted table corners.
Measured in one session on granule 58704a, before (e1a7eaf) and after
(d77d6a2) this change:

| Run | Before | After |
|---|---:|---:|
| Modern recipe, one process (median slots/s) | 408 (392–409) | 964 (862–967) |
| Modern recipe, four processes (slots/s per repetition) | 1,134 / 1,177 | 2,762 / 2,973 |
| Three-window recipe, one process (median slots/s) | 1,473 (1,264–1,476) | 1,465 (1,246–1,465) |
| Three-window recipe, four processes (slots/s per repetition) | 4,302 / 4,866 | 4,221 / 4,843 |

Host allocation of the modern recipe fell from 1,189 to 360 GB per process
and orbit, and its summed preparation from 880 to 290 thread-seconds. The
modern recipe stays slower than the three-window recipe because every Met
layer of a fixed gas is a column of its own: the corner reduction
(`layer_inputs`) took 155 instead of 86 thread-seconds and the stacked
designs 89 instead of 51 s.

At 6ac4f15 the largest host cost was garbage collection: 35–36% of the wall
time of one process on orbit 58704a in the tier-2 records
(30–33% with 12 pinned threads, 31% with four processes). The host
allocation cuts (native grids read in place, window states resolved once,
flat SIF shapes and the zero reflector curvature of native input left
unstored, and a preparation scratch per worker) lowered the host allocation
of one orbit with the three-window recipe, which the 757 nm change of the
modern recipe leaves untouched, from 236.4 GB at 5023898 (12 pinned
threads) to 183.9 GB (3.4 MB per slot) in the tier-2 record of the
[regression benchmarks](regression.md) at 6ac4f15 (16 threads); host
allocation barely depends on the thread count. With 12 pinned threads at
both revisions the modern recipe fell from 361.0 to 199.9 GB. That drop
combines the cuts with the 757 nm window, which at 5023898 still fitted an
O₂ scale and now holds O₂ at its Met column. With 12 pinned
threads the modern recipe processed the orbit at 1,291 slots/s at 6ac4f15
(median of three repetitions, 1,084–1,295) and at 852 slots/s (846–856) at
5023898. The 12 granules on four processes ran at 4,131 / 5,080 slots/s
per repetition at 6ac4f15 (1,853 GB of host allocation) and at 3,935 slots/s
in one repetition at 5023898 (2,404 GB).

An allocation study at db61745 (the package source of 6ac4f15; its modern
recipe still fitted an O₂ scale at 757 nm), with one process of 12 pinned
threads on the whole orbit, found that a three-window orbit allocated 183 GB
on the host (3.4 MB and 4,800 allocations per slot) and spent 27–31% of the
wall time collecting, in about 250 collections: mark 45%, sweep 55% (mostly the walk
over the pool pages). A sampled allocation profile (`Profile.Allocs`)
assigned the bytes to:

| Source | Three-window | Modern |
|---|---:|---:|
| Spectral stencils, one per sounding, kept with the prepared sounding | 25% | 20% |
| Padded stencil batch per chunk (fitter) | 19% | 33% |
| Centered working-precision grids, unit SIF shape (prepared sounding) | 14% | 11% |
| Padded per-sounding columns per chunk (fitter) | 9% | 7% |
| Doppler-shifted absorption grid of the native input | 5% | 4% |
| Solar samples, corner weights, metadata and the rest | 27% | 26% |

About 1,400–2,100 prepared soundings wait for fitting or writing at any time,
1.4–2 MB each; the sampled live heap had a median of 4.5 GB. Per-task chunk staging
(above) and the shared footprint grids (see [Solar and absorption
preparation](#Solar-and-absorption-preparation)) cut the three-window
allocation to 112 GB (2.1 MB per slot) and the collection time from 12.8 to
9.2 s, or from 0.31 to 0.25 of the wall in one process. Measured on granule
58704a with the three-window recipe, in interleaved repetitions:

| Run (slots/s per repetition) | Before | After |
|---|---:|---:|
| Chunk staging vs db61745, one process | 1,297 / 1,320 / 1,327 | 1,405 / 1,431 / 1,429 |
| Chunk staging vs db61745, four processes | 4,119 / 4,376 / 4,340 | 4,399 / 4,592 / 4,644 |
| Shared grids vs chunk staging, one process | 1,432 / 1,432 / 1,420 | 1,454 / 1,456 / 1,469 |
| Shared grids vs chunk staging, four processes | 4,555 / 4,577 / 4,606 / 4,598 | 4,672 / 4,648 / 4,674 / 4,709 |

Chunk staging gained 8% with one process and 6% with four, the shared grids
another 2%. (The first one-process repetition of the second pair overlapped
other test runs; it is replaced by a fourth repetition, which was also run
with four processes.) Products of 1,024
slots of both recipes were identical in every variable.

For the modern recipe on orbit 58704a, we compared `a079b21` and `f4b7917`
with AtmosphericAbsorption 0.2.2 in both checkouts. Each process ran the
whole orbit twice on 12 pinned threads and one shared L40S. The table gives
the median rate of the second runs from three interleaved pairs. The
four-process rate counts four copies of the orbit.

| Modern recipe | Before | After |
|---|---:|---:|
| Host allocation per orbit, one process | 200.1 GB | 130.2 GB |
| One process, slots/s | 1,205 | 1,231 |
| Four processes, total slots/s | 3,127 | 3,276 |

Host allocation fell by 35%. The throughput differences of 2–5% are
within the run-to-run variation on this shared machine. The [full-orbit
regression checks](regression.md) found identical values for all 241 modern
and 244 three-window product variables across 53,616 slots per recipe.

Disabling collection during a run of 8,000 slots raised one process by 20–25%
over db61745, which bounds what removing allocations could gain. Device
arrays are freed only when the collector finalizes them, so four processes
without collection ran out of GPU memory. Concurrent sweeping
(`--gcthreads=12,1`) did not change the collection time or the throughput. A
shorter chunk queue (4 or 2 instead of 8 chunks) lowered the waiting
soundings to about 1,400 and the live heap by 20% but not the collection
time, and it starved the fitters: 13% slower with one process, 5% with four.

With four processes, each process is about 20% slower than alone. The GPU
solves take longer when four processes share the device. The four processes
together still reach about three times the rate of one.

### Detector convolution on CUDA

The native reader prepares a measured instrument line shape for each footprint and window.
For detector pixel `i` and source column `j` (a spectrum, basis function or derivative),
the sampled radiance is

```math
y_{ij} = \sum_{k=1}^{n_i} w_{ik}\,L_{s_i+k-1,\,j}.
```

Here `sᵢ` is the first fine-grid sample seen by detector `i`. The stored
weights include the fine-grid quadrature and line-shape normalization. In an
FP32 native batch with `backend = "cuda_footprint"` and contiguous supports,
one CUDA warp evaluates this sum for one pixel and one source column.
Eight warps share the same pixel's
weights across columns. Atmospheres, wavelength shifts and detector noise
masks remain per sounding. Line-search retries skip convolution for settled soundings
(`OptimalEstimationRetrievals.batch_trial_design!`, required since 0.1.1). The Jacobian and the
final posterior use the full set of columns.

The fixed FP32 reduction changes rounding relative to cuSPARSE. Existing
`backend = "cuda"` runs select cuSPARSE. FP64 and native responses with gaps
use cuSPARSE automatically. Select `NVIDIA(FootprintConvolution())` for
the footprint kernel from Julia; `NVIDIA()` is `NVIDIA(SparseConvolution())`.
cuSPARSE products are not bitwise repeatable: two `cuda` runs of the same
input and source differ in fitted values by up to about 4 × 10⁻⁴ relative.
The footprint kernel sums in a fixed order, so a `cuda_footprint` run whose
responses are all eligible repeats bitwise. Compare `cuda` products with a
tolerance, and use `cuda_footprint` for a bitwise check of a GPU refactor.
The product attribute `detector_convolution_requested` (`cusparse` or
`footprint_kernel`) records the backend preference. Eligibility is determined
from each actual response, so the product also counts what ran:
`detector_convolution_<name>_responses`, here
`detector_convolution_footprint_kernel_responses` and
`detector_convolution_cusparse_responses`, are the numbers of device response
operators the run built for each convolution. Batched solves share one cached
native response per footprint and window and count it once. Soundings fitted
one at a time (walking priors, `sounding_batch_size = 1`, screened potassium
windows, prepared radiative-transfer models) build an operator per window and
fit and count each. Only cached native Float32 responses are eligible for the
kernel, so a run with batch size 1 counts cuSPARSE operators only. A
`cuda_footprint` run with a nonzero cuSPARSE count fell back for those
responses.

On the L40S, the three-window FP32 retrieval with four warmed workers completed
the same 12 JJA granules (540,480 sounding slots) in 172.45 s with
`cuda_footprint` and 261.76 s with `cuda`. Both configurations ran in the
same four processes on 48 pinned CPU cores. This gives 3,134 versus 2,065
slots/s, including scalar NetCDF output. Two independent footprint runs
gave bit-identical values for all 230 output variables on every granule.
Across the paired runs the 95th percentile absolute change in relative SIF
was 0.000155, 0.000093 and 0.000104 percentage points at 757 nm, 771 nm and
in the capped far-red window. Twelve additional window fits produced usable
SIF and every formerly usable fit remained usable.

For the 2015–2024 inventory above, the same mode-weighted calculation gives
**12.3 continuous days on one L40S** (15.4 calendar days at 80% availability).
A separate footprint run processed the 12 granules in 174.84 s and projected
12.6 days. Inputs were staged and cold Julia compilation was excluded.

### Solar and absorption preparation

The CPU prepares the solar samples and ABSCO interpolation weights ahead of
the batch fit. The tabulated solar spline and the Catmull–Rom ABSCO stencil
can use the preceding spectral bracket for nearby queries. Each query retains
its own Doppler-shifted coordinate and the same interpolation formula.

Each native preparation slot holds a `PreparationScratch` and reuses its host
buffers for the Float64 accumulation of the thermodynamic corner weights
(`AbscoCornerWorkspace`), the wavenumbers of the absorption grid and the
nodes of the computed solar grid. The prepared sounding owns its compact weights
and stencils. The queue can therefore reuse the scratch while that sounding
waits for fitting or for the product writer. The slot also keeps read-only
grids its soundings share (`SharedGrids`): the working-precision fine grid
of each footprint and window, centered on the window, which a flat SIF shape
also samples, and the unit samples of that shape. The table values and weights
transferred to the GPU retain the run precision.

The matched 12-granule FP32 test on one L40S and four warm Julia workers
went from 170.67 to 156.77 s, or 3,167 to 3,448 sounding slots/s. Cumulative
host allocation across the four processes fell from 2.67 to 2.00 TB.
Every data variable in the NetCDF products matched bitwise. Applying the
mode-weighted archive calculation above gives **11.24 continuous days**
(14.05 calendar days at 80% availability) with staged inputs.

### Measured SIF throughput

Orbit 58704a has 53,616 slots. These warmed native runs include I/O, spectroscopy, fitting, posteriors and output. The final-source CPU runs used the same eight physical cores and identical stored tables within each recipe. The L40S timings come from the earlier complete FP32 campaign.

| Fit | CPU Float32 | CPU Float64 | One L40S Float32 |
|---|---:|---:|---:|
| 757 + 771 nm, log radiance | 11.18 min | 11.95 min | 14.42 min |
| 771.08–772.30 nm, radiance | 10.70 min | 12.20 min | 8.69 min |

Computing CPU optical depths directly in working precision reduced cumulative Float32 host allocations from 1.826 to 1.051 TB for the historical pair and from 2.741 to 1.739 TB for the wider fit. The two source revisions used different physical cores on the same NUMA node.

The wider CPU fit used identical detector pixels and masks in both precisions across the orbit. On 1,713 common converged pairs sampled every 31st frame, the 95th-percentile difference between modeled spectra was 0.00061 detector-noise σ. On the L40S, the median and 95th-percentile iteration counts were three and four.

Against the original eight-core CPU Float64 reference, the wider L40S fit lost six convergences and gained two.
The sampled 95th-percentile SIF difference was 0.000305 mW m⁻² sr⁻¹ nm⁻¹,
or 0.00119 of the CPU posterior standard deviation. The solar atlas was identical.
The GPU used Float32 O₂ and H₂O tables, and the CPU used their Float64 sources.

### CPU layer-optics allocations

The CPU Float32 layer-depth calculation reuses the cross-section matrix returned by a built-in Float32 provider. It applies the molecular column and archive sign before storing the optical depth. A wider-precision lookup still multiplies in the promoted precision and converts the result to Float32.

On 1,024 slots of orbit 58704a with all three SIF windows, eight pinned Xeon Platinum 8462Y+ cores and the per-sounding product of earlier versions, median cumulative Julia heap allocations fell from 38.45 GB to 26.17 GB. The median of three warmed runs was 21.49 s before buffer reuse and 21.69 s with it. All datasets matched bit for bit. The package source hash in the file metadata records the changed implementation.

### Writing the three SIF windows

The same Float32 recipe fitted relative SIF near 757 and 771 nm and apparent SIF in a wider window. The CPU used full layer optics on frames 4210–4273. The L40S used batched layer sums on frames 4210–4337 with batches of up to 128 soundings. Both used eight host workers and a 0.25 pm integration grid. Within each backend, only the product settings changed. Times are medians of three warmed runs, including input, preparation, fit and output. Sizes use decimal MB.

| Output | CPU, 512 slots | CPU size | L40S, 1,024 slots | L40S size |
|:--|--:|--:|--:|--:|
| Per-sounding product (earlier versions) | 11.61 s | 57.65 MB | 12.73 s | 115.28 MB |
| CDF-5, all spectra | 8.48 s | 8.31 MB | 4.90 s | 15.45 MB |
| CDF-5, scalar product | 8.51 s | 2.67 MB | 4.53 s | 4.18 MB |

Set `[product]` with `format = "netcdf"` and `spectra = "all"` to write every retained detector spectrum in the columnar layout. Use `spectra = "none"` to omit per-pixel fields while retaining states and their uncertainties. See the [product schema](products.md) for the differences in encoded fields and the [MATLAB walkthrough](matlab.md) for reading a CDF-5 product.

On a separate 32-slot CPU replay, the earlier per-sounding writer and the CDF-5 writer agreed on sounding IDs, detector wavelengths, masks, modeled spectra, residuals, states and posterior uncertainties at the CDF-5 storage precision.

### Measured CO₂ throughput and convergence

The weak and strong bands were fitted separately on all 53,616 slots of the same granule. Of these, 52,992 passed input screening. CPU runs used two 16-worker shards. The L40S full-layer and subcolumn runs used different GPUs and CPU affinities. The paired 128-slot experiment below isolates the change in optics.

| CO₂ configuration | Minutes per orbit | Weak converged | Strong converged |
|---|---:|---:|---:|
| CPU Float64, 32 cores | 116.45 | 52,592 | 52,974 |
| CPU Float32, 32 cores | 98.79 | 50,410 | 49,166 |
| L40S Float32, original ABSCO axes, full layers | 113.95 | 46,539 | 48,249 |
| L40S Float32, original axes, device subcolumns | 64.00 | 46,486 | 48,280 |
| Same device subcolumns, larger weak-band step | 56.83 | 51,039 | 48,268 |

Detector pixels and masks matched across these runs. On every 31st frame with a common successful fit, the 95th-percentile absolute XCO₂ differences from CPU Float64 were 0.0077/0.0058 ppm for CPU Float32 and 0.0230/0.0137 ppm for L40S subcolumns (weak/strong). The nominal subcolumn GPU fit needed a median of five iterations in both bands. Float32 lost convergences on both CPU and GPU. CPU Float64 remains the scientific reference for this gas configuration. Preserving the original host wavenumbers for the L40S weak-band interpolation reduced p95 XCO₂ disagreement with CPU Float64 from 0.246 to 0.022 ppm. Device interpolation and retrieval still use Float32.

### Independent soundings in one CUDA solve

With `sounding_batch_size` above one (the CUDA default is 256), native preparation workers only prepare soundings. Frames of one footprint share the fine grid, detector selection and measured ILS. They accumulate until the footprint holds `sounding_batch_size` soundings, and one batched solve then fits them all. Each sounding keeps its own absorption and solar grids, layer optical depths, air masses, Doppler factors, priors, bounds and detector mask. One device copy of each footprint response serves the whole run. Results are written in acquisition order. Recipes with `previous_accepted` states, screened potassium windows and prepared radiative-transfer models are still fitted one scene at a time.

On CPU Float64 the batched and one-at-a-time fits of the wider SIF, historical 757/771 nm and two-band CO₂ recipes agreed bit for bit on 999, 1,994 and 256 fits of orbit 58704a. On the L40S in Float32, the convolution of 256 soundings rounds differently from the convolution of one, at the 10⁻⁷–10⁻⁶ relative level of the design matrix. The iterative fits amplify this to differences comparable to those between CPU and GPU Float32 runs, or between two repeated one-at-a-time GPU runs. For the wider SIF on 1,024 slots, all 999 ready soundings kept their IDs, order and masks. The largest state difference was 0.04 posterior σ and the median was 0.004σ. One sounding with χ² = 310 reached the iteration limit instead of converging after 33 iterations. Float32 GPU results therefore depend on batch composition: cuSPARSE sparse-matrix products round differently with the number of columns and are not repeatable from run to run. Each product records its effective `sounding_batch_size` in the global attributes.

With a `measure` callback, a chunked run reports `:batch_inputs`, `:batch_design`, `:batch_solve` and `:batch_results` for stacked solves and `:retrieval` only for scenes fitted alone. These stages do not nest, so their totals add up to the fitting time.

The full wider-SIF orbit took 5.80 min on one L40S with eight host threads, compared with 7.83 min for one-at-a-time fits measured the same day. Summed fitting time fell from 1,215 worker-seconds to 120 s. In the batched run the single caller task that reads L1B/Met and wrote the product of that version then spent 218 s, and preparation workers spent 1,389 thread-seconds, mostly in layer spectroscopy. Fitting took 120 s on a separate task and overlapped with preparation. Further speedup requires cheaper host preparation, product writing and allocation rather than a faster solver.

### Batched layer sums

`layer_optics = "batched_layer_sums"` moves the ABSCO layer spectroscopy of eligible CUDA windows from scene preparation into the stacked design (see the [spectroscopy guide](operational-spectra.md)). For the wider SIF window each sounding has about 16,400 absorption samples and 72 layers. Preparation reduces each gas to about 300 weighted table corners and one Float64 spectral stencil, which the two gases share. One 256-sounding batch then needs about 34 MB of stencils, 4 MB of node sums per gas and 51 MB of fixed and per-state depths. A full wavelength × layer tensor would need 1.2 GB per gas. Warm device sums for 256 soundings take 13–15 ms.

On 999 ready wider-SIF soundings of orbit 58704a, the device sums matched a Float64 CPU lookup of the same stored table values to 1.8 × 10⁻⁷ (maximum relative error) and 3.1 × 10⁻⁸ (τ-weighted). The previous CUDA host lookup rounded each sounding's query wavenumbers to Float32. Its errors were 3.3 × 10⁻² (maximum) and 2.0 × 10⁻³ (H₂O) or 5.7 × 10⁻³ (O₂) τ-weighted. Against the batched host-lookup product, all IDs, masks and statuses agreed except one marginal sounding (χ² = 310), which converged instead of reaching the iteration limit. The O₂ scale differed by −5.6 × 10⁻⁴ σ on average, with a spread of 8.3 × 10⁻³ σ and a maximum of 0.036 σ. Two repeated host-lookup runs differed with a spread of 6.3 × 10⁻³ σ and a maximum of 0.036 σ.

Under a fitted reflecting boundary the batch also holds the full depth of
every Met layer and of the effective O₂ slab: rows × (1 + states + layers) ×
soundings Float32 values, the size of the layer matrices the host path
uploaded. On the synthetic scenes of the tests, the device layer depths
agree with the host's Float64 lookup to 1.0 × 10⁻⁷, the cut optical depth to
1.1 × 10⁻⁷ and its pressure derivative to 1.9 × 10⁻⁷ (test bound
2 × 10⁻⁶), each relative to the largest value of its array rather than per
sample. On the full orbit 58704a with the modern recipe, the device and host
products were compared; with `cuda_footprint` each path reproduced its own
product bit for bit (the run-to-run differences quoted above came from the
sparse convolution of the earlier runs).
The 757 nm and capped windows were identical. In the 771 nm window, of the
52,998 fits accepted by both, the largest state difference was 0.017 σ, in
the spectral shift of the one fit whose status changed (converged →
`no_descent` at χ² = 1.631, accepted by both); the others differed by at
most 0.0068 σ, and by at most 0.0029 σ at the 99.9th percentile. The
reflector pressure differed by at most 0.037 hPa (0.0057 σ; 0.0074 σ in the
fit whose status changed). No accepted or SIF-usable flag changed. Fits
rejected by both runs differed by up to 0.21 σ, in opposite directions in
the continuum offset and SIF; the largest, with χ² = 1,183, reached the
iteration limit at the upper pressure bound in both runs.

With eight host threads on the L40S, 4,096 slots took 15.5–16.8 s instead of 29.6–31.0 s, and the full orbit took 162 s instead of 317 s. Host allocation fell from 168 to 12 GB per 4,096 slots, and preparation fell from 24 to 3.7 ms per sounding. The single caller task that reads L1B/Met and wrote the product of that version limited the orbit. It spent 24 s reading and 105 s writing, while the batched solves took 45 s on the device.

The analytic Jacobian replaces the 2q design evaluations of each finite-difference Jacobian by one pass that differentiates every state in the radiance kernel and convolves the contracted derivatives once. On the L40S, per batched solve, the wider SIF, the pair and the CO₂ bands needed 71–73, 138–146 and 314–325 design evaluations with finite differences, and 32–33, 36–38 and 42–51 design evaluations plus 8, 7 and 9 Jacobian evaluations analytically; each range spans linear and Catmull–Rom interpolation. In an earlier measurement with linear interpolation, the analytic Jacobian shortened the batched solves of the wider-SIF orbit from 41 to 32 s, but host preparation and writing limit that run: 4,096 slots took 17.0–17.5 s instead of 17.6–18.5 s. For 128 CO₂ slots, with ten states per band, batched solves took 137 instead of 289 ms each and the run 13.8–14.1 s instead of 16.1–16.5 s.

Catmull–Rom interpolation costs no measurable wall time over linear interpolation. With the analytic Jacobian and the stopping rule described in the [retrieval guide](retrieval.md#Interpreting-a-fit), on the L40S with eight host threads, 128 CO₂ slots took 13.0–13.3 s with either scheme (batched solves 94 ms each with linear and 88 ms with Catmull–Rom interpolation). 4,096 wider-SIF slots took 16.6–17.9 s with linear and 16.6–16.8 s with Catmull–Rom interpolation. The full wider-SIF orbit took 157.6 s with Catmull–Rom interpolation, including 40 s of batched designs and 26 s of batched solves; an earlier measurement with linear interpolation took 161.5 s.

The Catmull–Rom ABSCO lookup (`absco_interpolation`, see the [recipe guide](recipes.md)) costs a few percent. Measured in one session on the L40S with eight host threads, both with Catmull–Rom `spectral_interpolation` and the analytic Jacobian: 128 CO₂ slots took 13.2–13.4 s with Catmull–Rom lookup and 13.3–13.6 s with linear lookup (batched designs 32 against 27 ms each); 4,096 wider-SIF slots took 16.2–17.1 s against 15.9–16.3 s (batched designs 169 against 136 ms); the full wider-SIF orbit took 164.3 s against 156.4 s. Most of the orbit difference is host preparation: building the four-node stencil from Float64 wavenumbers takes 1.85 instead of 1.10 ms per window, on eight threads. Host allocations grow by 3–6 % (17.1 against 16.6 GB for 128 CO₂ slots, 312 against 294 GB for the orbit). The device kernels contain no Float64 instructions with either lookup.

The lookup changes the fitted states as the [recipe guide](recipes.md) describes, on the device as on CPU Float64. On the 1,024 wider-SIF and pair slots and the 128 CO₂ slots of orbit 58704a, the device runs with Catmull–Rom against linear lookup move the 771 nm O₂ scale by +0.34σ, the wider-SIF O₂ scale by +0.034σ, weak-band XCO₂ by +0.094 ppm and strong-band XCO₂ by +0.046 ppm on average; the CPU Float64 runs move them by the same amounts to within 0.002σ and 0.0014 ppm. With Catmull–Rom lookup the device fits agree with CPU Float64 fits of the same lookup as closely as with linear lookup: Mahalanobis distance at most 0.008 for converged SIF fits and 0.014 for converged CO₂ fits (0.008 and 0.015 with linear lookup). Fits ending `no_descent` were 8 / 8 / 3 (wider SIF / pair / CO₂) with Catmull–Rom against 10 / 6 / 8 with linear lookup, within the run-to-run variation of the device; every CPU Float64 fit converged with either lookup.

### Float32 accuracy on the device

A CPU Float64 run is a Float64 spectroscopy reference only when its ABSCO tables store Float64 node wavenumbers. Tables staged with Float32 nodes are biased in any run: their nodes are rounded, and AtmosphericAbsorption's resampler rounds every query wavenumber to the table's value type before bracketing. At 13,000 cm⁻¹ one Float32 rounding is up to 4.9 × 10⁻⁴ cm⁻¹, about 5 % of the 0.01 cm⁻¹ O₂ grid step. Near strong lines this moves layer optical depths by up to 3 % from a lookup with Float64 wavenumbers. The device layer sums bracket Float64 query wavenumbers against Float64 nodes and are not affected. Stage tables with Float64 nodes and Float32 values for device runs; the run setting `float32_table_nodes` (`"warn"`, `"error"` or `"allow"`) reports Float32-node tables in a Float64 run or with batched device layer sums. The reference below is a CPU Float64 run on the original Float64 source tables.

Against that reference, the device sums of all three operational recipes (wider SIF, the 757 + 771 nm pair and the two CO₂ bands) agree to 2.1 × 10⁻⁷ (maximum relative error) and 3.2 × 10⁻⁸ (τ-weighted). At the reference solution, the Float32 detector model differs by at most 5 × 10⁻⁶, or 8 × 10⁻⁴ noise RMS, and the sparse convolution by 1 × 10⁻⁶. Replacing the Float32 batched solver with a Float64 one did not reduce the state differences of finite-difference fits: their error came from the Jacobian. With the recipe step of 0.001, a weak H₂O subcolumn changes the Float32 model by only a few rounding units, so its Jacobian column is several percent wrong, and that error moves the fixed point. On five or six soundings per recipe, against fourth-order Float64 differences with steps of 10⁻⁴ of the recipe steps, the Float32 difference columns were wrong by 6.0 % (median; 9.5 % maximum) for the lowest weak-band H₂O subcolumn, 0.4–0.7 % for the weak-band CO₂ subcolumns, 0.27 % for the wider-SIF O₂ scale, 0.1–0.3 % for spectral shifts and 19 % for the 771 nm solar stretch. The stretch figure predates the offset coordinate `δ = s − 1` described below; with it, the Float32 stretch differences are wrong by 0.04 %.

The default analytic Jacobian (`solver.jacobian`, see the [recipe guide](recipes.md)) differentiates the Float32 model on the device. Its columns were compared with fourth-order Float64 differences of the model with the same interpolation, on 125 wider-SIF, 125 pair and 16 CO₂ soundings per band, at the initial and at the retrieved states. With Catmull–Rom interpolation they agree to 0.3–1.7 × 10⁻⁶ (median; at most 3.2 × 10⁻⁶) for gas scales and subcolumns, 2 × 10⁻⁷ for relative SIF offsets and 0.7–9.5 × 10⁻⁶ (at most 1.6 × 10⁻⁵) for shifts. The 125 pair soundings were measured again after the 771 nm solar stretch became the offset `δ = s − 1`. At the retrieved Float64 states, the 771 nm shift column agrees to 2.1 × 10⁻⁶ (at most 8 × 10⁻⁶) and the stretch column to 1.1 × 10⁻⁶ (at most 2.8 × 10⁻⁶), as at the initial state. Its SIF and O₂ columns agree to 2 × 10⁻⁷ and 4 × 10⁻⁷ (at most 1 × 10⁻⁶). Before the offset coordinate, the shift and stretch columns at the retrieved states were wrong by 0.9–1.1 × 10⁻³, because Float32 resolved a stretch factor near one only to its rounding unit. Float32 finite differences at the recipe steps are wrong by 0.1–0.7 % for gas columns, 3–4 % for the lowest weak-band H₂O subcolumn and 0.06–0.09 % for the pair's shifts. For the solar stretch they are now wrong by 0.04 % (at most 0.05 %), down from 19 %. With linear interpolation the gas and SIF columns are as accurate. Its shift and stretch columns use the smoothed slope and so differ from the derivative of the linear model by design. At the initial and retrieved states of the pair, the medians are 0.07–0.2 % (at most 1.3 %) at 757 nm, 1.6–3.8 % (at most 10 %) for the 771 nm shift and 0.25–0.37 % (at most 0.46 %) for the 771 nm stretch. Earlier measurements gave 0.3–1 % (at most 2 %) for the CO₂ and wider-SIF shifts. The Float64 columns differ by the same amounts, so these differences do not come from precision.

| State differences from the reference, RMS over fits converged in both | Finite differences, linear, L40S | Analytic, linear, L40S | Analytic, Catmull–Rom, L40S | Analytic, Catmull–Rom, CPU Float64 |
|---|---:|---:|---:|---:|
| CO₂ weak / strong subcolumns | 0.0023 / 0.0036 σ | 0.0015 / 0.0011 σ | 0.0027 / 0.0013 σ | 0.0026 / 0.0013 σ |
| H₂O weak / strong subcolumns | 0.0098 / 0.0053 σ | 0.0015 / 0.0011 σ | 0.0015 / 0.0011 σ | 0.0014 / 0.0008 σ |
| Weak / strong-band XCO₂ | 0.027 / 0.014 ppm | 0.0024 / 0.0003 ppm | 0.0070 / 0.0012 ppm | 0.0069 / 0.0013 ppm |
| Weak / strong-band shift | 0.0026 / 0.0035 σ | 0.018 / 0.016 σ | 0.018 / 0.016 σ | 0.018 / 0.015 σ |
| 757 nm continuum and O₂ (pair) | 0.014 σ | 0.0001 σ | 0.0002 σ | 0.0001 σ |
| 771 nm O₂ (pair / wider SIF) | 0.0013 / 0.0037 σ | 0.0012 / 0.0006 σ | 0.019 / 0.0025 σ | 0.019 / 0.0024 σ |
| 771 nm solar stretch (pair) | 0.0018 σ | 0.0075 σ | 0.0074 σ | 0.0074 σ |
| Fits not converged (CO₂ / pair / wider SIF) | 186 / 209 / 6 | 7 / 10 / 9 | 5 / 2 / 4 | 0 / 0 / 0 |
| Mean iterations (CO₂ / pair / wider SIF) | 21.9 / 5.42 / 3.42 | 4.44 / 3.39 / 3.13 | 4.35 / 3.33 / 3.14 | 4.24 / 3.32 / 3.10 |

These runs fitted 128 CO₂ slots (256 fits) and 1,024 slots of the pair (1,994 fits) and of the wider SIF (999 fits) of orbit 58704a. The device runs used Float64-node tables. All runs used the stopping rule described in the [retrieval guide](retrieval.md#Interpreting-a-fit). The reference used finite differences and linear interpolation at the recipe steps and needed 4.36 / 3.62 / 3.10 iterations. It converged every CO₂ and wider-SIF fit; four pair fits reached `iteration_limit` in the 771 nm window, at shifts of 0.45–0.57 pm. No fit in any of these products was rejected as `invalid_model`. The table predates the current stopping rule (best-cost acceptance and the Newton-decrement test). With it, the fits not converged are 179 / 243 / 14 with finite differences, 9 / 12 / 10 analytically with linear and 8 / 8 / 7 with Catmull–Rom interpolation, and 0 / 0 / 0 on CPU Float64; the finite-difference reference itself ends 2 CO₂ and 43 pair fits `no_descent` at linear-interpolation kinks (see the [retrieval guide](retrieval.md#Interpreting-a-fit)).

The analytic Jacobian is the supported path in Float32. Finite differences of the Float32 model are a CPU Float64 reference only, and device products made with them must be excluded, converged fits included. A relative error ε_J of the difference columns moves the fixed point of the Gauss–Newton iteration by about ε_J √χ² posterior standard deviations, so convergence does not make the state agree with the reference. With the Float32 difference columns wrong by up to several percent (see above), the device converged 77 of 256 CO₂ fits (130 `no_descent`, 49 `iteration_limit`) and 1,751 of 1,994 pair fits; the converged pair fits differ from the reference by up to 0.11 σ and the others by up to 0.32 (Mahalanobis distance), against 0.012 (99th percentile) for the analytic Jacobian.

The last column differs from the reference only in the Jacobian and the interpolation. On CPU Float64 the analytic and finite-difference Jacobians with the same interpolation reach the same states: within 0.0019 σ with Catmull–Rom interpolation on the golden fixture, and within 0.0005 / 0.0002 ppm XCO₂ RMS and 0.0007–0.018 σ in the shifts with linear interpolation on orbit 58704a. The remaining differences in that column come from the interpolation, which changes the forward model. On average, Catmull–Rom raises weak-band XCO₂ by 0.0061 ppm, strong-band XCO₂ by 0.0011 ppm and the 771 nm O₂ scale of the pair by 0.015 σ. Every other state moves by less than 0.01 σ on average.

This offset is the bias of linear interpolation being removed, not a new one. Against a reference that interpolates the same prepared optical depths on an eight-times finer grid, the detector-space error of Catmull–Rom is 0.02–0.26 of the linear error. The predicted linear − truth offsets are −0.0051 ppm in weak-band XCO₂ and −0.0092 σ in the 771 nm O₂ scale; Catmull–Rom stays within 0.0003 ppm. On CPU Float64 every CO₂ and wider-SIF fit converged with either scheme. With linear interpolation, 2 (analytic) and 4 (finite-difference) pair fits in the 771 nm window reached `iteration_limit` on a node kink, where the full proposal does not shrink. With Catmull–Rom none did.

The interpolation offset depends on where samples fall between absorption nodes. On the soundings whose absorption nodes coincide with the samples at zero shift (`D > 1`, see the [recipe guide](recipes.md)), linear − Catmull–Rom grows as the retrieved shift moves from near a node to midway between nodes:

| Quantity | Near a node | Midway |
|---|---:|---:|
| Weak-band XCO₂ | −0.0019 ppm | −0.0071 ppm |
| Strong-band XCO₂ | −0.0003 ppm | −0.0013 ppm |
| 771 nm O₂ (pair) | −0.0048 σ | −0.0193 σ |
| Wider-SIF O₂ | −0.0006 σ | −0.0022 σ |

This imprint follows the node fraction of the shift. Retrieved shifts do not lock onto nodes with either scheme or Jacobian. The fraction of converged shifts within 10⁻³ pm of a node was 0.008–0.041, against 0.016 for a uniform distribution, and within 10⁻² pm 0.10–0.18, against 0.16. On a 771 nm cost slice through the converged shift of sounding 2025071511023502, the finite-difference slope of the linear model's cost jumps by 2.4 cost units per posterior σ at the node at 0.125 pm and at its neighbours 0.125 pm away, and the cost minimum sits on that node. The smoothed analytic slope is continuous and puts the solution 0.003 pm beyond the node, at a cost 0.018 higher. That is small against the posterior σ of 0.18 pm. With Catmull–Rom interpolation the analytic and finite-difference gradients agree to five digits through the node, and the cost is smooth.

Against CPU Float64 runs with the same interpolation and Jacobian, the analytic device runs isolate precision. With Catmull–Rom interpolation:

- weak and strong XCO₂ differ by 0.0002 ppm RMS (at most 0.0021 ppm);
- the CO₂ subcolumns differ by 0.0009 / 0.0002 σ and the shifts by 0.0009 / 0.0018 σ;
- the pair differs by 0.0005 σ in the 771 nm O₂ scale, 0.0004 σ in its shift and 0.0004 σ in the solar stretch;
- the wider SIF differs by 0.0005 σ in O₂.

Linear interpolation agrees as closely, except for one weak-band XCO₂ fit at 0.027 ppm (RMS 0.0024 ppm). Precision therefore contributes far less than the choice of interpolation.

Five CO₂, two pair and four wider-SIF device fits with Catmull–Rom end as `no_descent` where CPU Float64 converged. With linear interpolation there are 7, 9 and 9. In every case the device state is within 0.033 σ of the CPU state, and χ² is within −3.7 × 10⁻⁴ to +3.1 × 10⁻⁵ of the CPU value relative to it, mostly lower. These fits sit at the CPU optimum: no trial lowers their Float32 cost, and the full Gauss–Newton proposal stays above the tolerance by Float32 rounding of the proposal itself. Which fits these are changes from run to run, because device runs are not repeatable (see above). A repeated run gave 7 CO₂ and 5 pair `no_descent` fits with Catmull–Rom and 7 pair fits with linear interpolation, all within 0.02 σ of the CPU state.

Of the two pair fits that reach `iteration_limit` on CPU with linear interpolation, the device converged one: at 0.0074 σ from the CPU end state, with the 771 nm shift at 0.5713 instead of 0.5715 pm. The other ended as `no_descent`, 0.0041 σ from the CPU end state. The device rule accepts trials within the cost's resolution, `max(10⁻⁶, 128 ε)` relative. When no trial lowers the cost beyond its evaluation noise, it converges a stationary state whose full proposal is below the tolerance, as `stationary_without_descent`. With the analytic Jacobian that applied to 16–35 fits of each pair or wider-SIF run and to 0–1 CO₂ fits. Under the previous rule, which also accepted a shortened backtracking step as converged, 14 CO₂ Catmull–Rom fits failed. The current rule without that certification lost 40 pair and 19 wider-SIF fits.

The stock CPU Float64 and CUDA host runs differ from the reference by 0.12–0.13 ppm RMS in weak-band XCO₂. The 771 nm solar stretch of the pair is fitted as `δ = s − 1`, which Float32 resolves near zero, and products write `state` in Float64 (`s = 1 + δ` on the host). This lowered the device-vs-CPU difference of the stretch from 0.10 σ RMS (0.49 σ maximum), when `s` itself was written in Float32, to 0.0004 σ (0.004 σ maximum). Before the offset coordinate, the 771 nm O₂ scale, shift and SIF differed from CPU by 0.016, 0.015 and 0.0097 σ; they now differ by 0.0005, 0.0004 and 0.0002 σ. The `"residual_solar_velocity"` state fits the same solar wavelength scaling as an offset. On CPU Float64 it reproduces the stretch fit to below 0.0005 σ in every common state, with the same iterations. On the L40S its velocity differs from CPU by 0.0004 σ RMS.

Every Julia GPU kernel compiled by a wider-SIF and a CO₂ run was dumped with `CUDA.@device_code`. The forward model, convolution inputs, layer sums and the batched solver kernels contain no Float64 instruction. `test/cuda_fp32.jl` repeats this check for the layer-sum kernels of the stacked design, and for the design and analytic Jacobian kernels of every state-kind fixture with each interpolation scheme. Julia evaluates `ComplexF32` division in Float64, so the potassium Voigt line uses AtmosphericAbsorption's complex probability function, which divides in the working precision.

## Numerical checks

Compare sounding IDs, detector masks, success status and iterations before comparing radiance, retrieved quantities and uncertainties on successful fits. Small spectral differences can move an optimizer across its convergence threshold. On a separate 1,024-slot OCO-2 selection, increasing the dimensionless finite-difference step for weak CO₂ and H₂O subcolumn multipliers from 0.001 to 0.00492157 increased weak-band convergence from 903 to 971 of 997 ready scenes. CPU Float64 converged on 992. Across the complete granule the larger step recovered a net 4,553 weak-band convergences over the nominal GPU run. On sampled common successes its p95 XCO₂ difference from CPU Float64 was 0.00552 ppm. Median iterations were four in the weak band and five in the strong band. The strong-band settings were identical, yet 2,046 previous successes became failures and 2,034 previous failures converged. The net count alone hides this variation. The [profile recipe](profiles.md) exposes this step separately from the prior uncertainty.

The [integration-grid study](../../examples/oco2/native/grid_convergence.md), [CO₂ grid study](../../examples/oco2/legacy/gas_grid.md) and [wider SIF replay](../red-window-study.md) compare accuracy as the integration spacing changes. The [spectroscopy guide](operational-spectra.md) describes which inputs can be shared across soundings.

## Profiling a CUDA retrieval

Select a small representative set of real frames and footprints in a Float32 run TOML. From the package checkout run

```sh
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o native-fp32 julia -t16 --project=examples/cuda examples/cuda/profile_native.jl run.toml
```

The script warms the same selection in a temporary file, synchronizes the GPU and then traces a second retrieval through its normal output path. NVTX marks preparation, spectroscopy, retrieval and product writing. Overlapping CUDA streams and host workers make summed kernel and stage durations larger than their wall-time contribution. Use the union of the activity intervals for device-busy time. Record the hardware-counter access setting when reporting occupancy or warp stalls.

In a warmed Nsight Systems trace of 16 distinct OCO-2 slots, the wider SIF retrieval launched 4,147 CUDA kernels. The two CO₂ fits launched 26,016 and transferred 2.60 GB host-to-device and 1.85 GB device-to-host. The singleton QR kernel launched one block of one thread per invocation. It accounted for 56% of summed SIF kernel time and 55% for CO₂. Whole-granule throughput also includes file I/O, source checksums, host allocation and garbage collection. These costs make a short trace a poor predictor of per-orbit wall time.

For eligible archived CO₂/H₂O subcolumns, `layer_optics = "archived_absco_subcolumns"`
sums the layers on the device. On a held-out 128-slot selection, 118 soundings
passed input screening. Two warmed L40S runs took 64.6 and 64.4 s with full
layers and 42.8 and 37.4 s with on-device sums. Median cumulative Julia host
allocation fell from 91.1 to 36.6 GB. Individual Float32 convergence flags
varied between repeats. On common successes the 95th-percentile XCO₂
difference from CPU Float64 was 0.0175 ppm in the weak band and 0.0113 ppm in
the strong band with the device sums. The [spectroscopy guide](operational-spectra.md)
describes the permitted windows and fallback behavior.

A matched Nsight trace on 16 native gas soundings measured the effect of device subcolumns directly. Device-to-host traffic fell from 1.85 GB to 64.4 MB. Host-to-device traffic stayed at 2.62 GB. Two ABSCO tables uploaded once per run accounted for 1.071 GB. The 32 per-sounding sparse detector responses accounted for 1.335 GB. Their byte sizes and multiplicities matched the source arrays on the CPU. Warmed wall time outside the profiler was 11.00 s for full layers and 10.27 s for device subcolumns. Both cases ran 64 optics calls and used identical measured radiance, noise and detector masks. One weak-band fit changed from convergence to `no_descent`. Nsight Compute hardware counters were unavailable on this host, so the evidence for stalls is limited to the timing and transfer trace.

## Checking Julia inference

Run the numerical inference checks against the actual model components in a small CPU run. The checked-in spectroscopy example exercises the command without native measurements.

```sh
julia --project=test examples/oco2/native/check_inference.jl examples/spectroscopy/run.toml
```

The script checks the actual prepared batch, each distinct single-sounding retrieval, column-ratio diagnostics, connected-group inputs and forward operators. Include both accepted and rejected slots in the native selection. Check concrete collection element types as well as the inferred container. Prepared window groups retain their concrete types across independent fits. Group membership follows the recipe’s shared state IDs. Use a Float32 and a Float64 run when modifying shared physics. Julia’s `@inferred` checks the returned type for a concrete call. JET also inspects dispatch *inside* that call. For a native file, the on-disk schema determines which variables exist. Resolve those fields at the reader boundary and pass concrete spectral arrays, physical providers and state types to the kernels. For a CUDA kernel, compile and run the device specialization as well.

The same command accepts the staged Park Falls TCCON and GOSAT run files.
The Float32 and Float64 audit of those spectra, the two-layer CO₂ quickstart
and two native OCO selections, one containing an L1 rejection, inferred
concrete results for every batch call. JET reported no findings in the checked
numerical signatures on Julia 1.12.6.

To audit both file entry points (`prepare` and `run_retrieval`), run

```sh
julia --project=test examples/oco2/native/check_inference.jl --driver examples/spectroscopy/run.toml
```

This mode prints all strict findings and inferred return types for both calls. It exits with a failure status when either call has findings or an abstract return. The analysis does not write a retrieval product.

On the four-window OCO file, JET 0.11.6 reported 1,474 findings from `prepare` in Float32 and 1,325 in Float64. The streaming `run_retrieval` returned a `String` with 120 findings in each precision. The bulk reader inferred `Vector{<:SpectralScene}`. The input file determines the native variables and which scenes pass screening. Opening a previously boxed callback exposed more paths to the analyzer, while serial and threaded products retained identical spectra, states and masks.

To investigate a finding, trace the reported call using its actual prepared input. The checked numerical signatures include a correlated CO₂ retrieval through IMAPDOAS, OptimalEstimationRetrievals, AtmosphericAbsorption, InstrumentOperator and the native extension. The comparison tests also check that changing the column, layer or EOF representation preserves its profile grid and covariance in both working precisions.

Run the device checks for an L40S with `julia --project=examples/cuda test/cuda_fp32.jl`. They recover known emission, profile and wavelength parameters from independent spectra in Float32 with CUDA scalar indexing disabled. Their CPU calculations supply the physical reference.
