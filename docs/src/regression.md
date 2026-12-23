# Regression benchmarks

Three tiers check that a change keeps the numbers and the speed. Each tier has
one entry point, and its reference is recorded by a command of that tier.

| Tier | Runs on | Time | Proves | Entry point | Reference |
|---|---|---|---|---|---|
| 1 | CPU, CI, no external data | minutes | CPU designs, Jacobians and fits are bitwise unchanged on a recorded platform; anywhere, designs match recorded fingerprints, Float64 fits are within 10⁻⁸ σ of the recorded ones and Float32 fits within 0.05 σ of Float64 | `test/frozen_numbers.jl` (in `Pkg.test`) | `test/references/frozen_numbers.toml` |
| 2 | GPU machine, one orbit | ~15 min | full-orbit `cuda_footprint` products are identical in every variable; throughput within the tolerance | `benchmarks/regression/orbit.jl` | `benchmarks/regression/reference.toml`, products by SHA-256 |
| 3 | GPU machine, 12 granules | ~20 min | production throughput of four pinned processes within the tolerance | `benchmarks/regression/throughput.jl` | `benchmarks/regression/reference.toml` |

Tier 1 runs in GitHub CI with the default group at `-O1` on every push and
pull request, and with its extended fits at `-O1` and once more at `-O2` on pushes to `main`.
Tiers 2 and 3 need the L40S machine and its data and are run by hand before
a merge that may change device results or speed.

## Tier 1: frozen numbers

`test/frozen_numbers.jl` evaluates the forward design and the analytic
Jacobian of every fixture case of `analytic_jacobian_cases` (each state kind,
emission, reflector, fit space and continuum basis once) in the production
precision Float32, with the recipes' Catmull–Rom scheme and, on the two cases
that run its slope code, linear interpolation; the stacked designs of the
stacked-retrieval fixtures; and the fits of the rich window in Float64 and
Float32 (`frozen_fit_cases`; each fitted case compiles the solver for its
own types). The suite runs it on one worker after `test/float32_purity.jl`,
which compiles the same Float32 designs. A fit's modeled spectrum is frozen
with its state, so the Float64 fits freeze Float64 arithmetic. The extended
group adds three fits, one for each further way a fit can move: offset
coordinates of two columns, the log-radiance fit space and log-scaled
profile states.

- **Bitwise.** The SHA-256 digest of every array must equal the recorded one.
  Rounding depends on the Julia version, the CPU's vector width, the
  optimization level and bounds checking: on one machine, `-O1` and `-O2`
  differ in the last bits of 21 of the 25 entries, and so do AVX-512 and AVX2
  code. The reference therefore holds one digest table per platform
  (`Julia 1.12.6, x86_64 sapphirerapids, -O1, check-bounds 1`, where 1 means
  on, as in `Pkg.test`). On a platform without a table, such as a GitHub
  runner, the bitwise check is reported as skipped (broken) and the checks
  below still run.
- **Fingerprints.** Every design and stacked-design array has two recorded
  numbers in Float64: its sum with fixed weights between 0.5 and 1.5, and
  the sum of the absolute weighted values, which scales its rounding error.
  The weighted sum must stay within 100 rounding units of that scale. Between
  `-O1`, `-O2` and AVX2 code the largest difference is 1.2 units, while a
  change of the model moves most arrays by far more; this is the design
  check on platforms without a digest table.
- **Float64 fits in posterior σ.** Every fitted state must stay within
  10⁻⁸ σ of the recorded state, and every posterior σ within 10⁻⁸ relative.
  States are compared as the product writes them (`product_state`, Float64,
  with offset coordinates such as the solar stretch `s = 1 + δ` added on the
  host). Between `-O1`, `-O2` and AVX2 code the largest difference is
  1.8 × 10⁻¹² σ (1.3 × 10⁻¹⁴ in σ), so the bound passes on any platform and
  fails on any change of the model.
- **Float32 fits in posterior σ.** In the same run, every Float32 fit must
  end within 0.05 σ of the Float64 fit (measured: at most 0.015 σ),
  and its posterior σ must agree with the Float64 one to 10⁻⁴
  relative (measured: at most 1.2 × 10⁻⁵). It must end with the status
  of the Float64 fit; one listed case (`FLOAT32_RESOLUTION_STOPS`) may stop as
  `no_descent` at its lowest-cost state, where no trial lowers the Float32
  cost beyond its resolution, and must still be accepted as the Float64 fit is.

A failure lists every changed entry by case, precision, interpolation scheme
and group. `test/tools/bitwise_dump.jl` serializes the same entries as whole
arrays, and `test/tools/bitwise_compare.jl` compares two dumps when a digest
says that something changed.

**Accepting a change.** When numbers are meant to move, record the reference
from the repository root and commit it with a message that says why:

```
julia --project=. test/tools/record_frozen_numbers.jl
```

It refuses a checkout with uncommitted changes, so that the recorded revision
names the code. It runs the test through `Pkg.test` with every extended case,
at `-O1` and `-O2`, and writes both digest tables of this machine, the
fingerprints and the Float64 fits. Digest tables of other machines are
dropped; record there again.

## Tier 2: one orbit on the GPU

```
CUDA_VISIBLE_DEVICES=1 julia -t 16 --project=examples/cuda benchmarks/regression/orbit.jl
```

For each recipe of `[orbit]` in `benchmarks/regression/config.toml` (the
three-window recipe `examples/oco2/native/three_window_recipe.toml` and the
modern SIF recipe), the script stages the recipe beside the spectroscopy files
it names, runs it once on the 64 warm-up frames to compile, then twice on the whole of
orbit 58704a (53,616 slots) with the run template
`examples/oco2/native/modern_sif_run.toml` (`cuda_footprint`, Float32,
batches of 128) and the `[orbit.run]` changes of the configuration.

- **Identity.** The last product is compared variable by variable with the
  recorded product (`isequal`, so NaN equals NaN), with the type, dimensions
  and attributes of every variable and the global attributes. A same-code
  rerun must be identical in all of them except the run provenance
  (`RUN_PROVENANCE`: `date_created`, `imapdoas_source_sha256` and the paths
  of the staged recipe and solar files). The reference products are checked
  against their recorded SHA-256 before any run starts.
- **Intended numerical change.** A product that differs is reported per fit
  group: the changes of scene status, solver status, `accepted` and
  `sif_usable` as counts of (before, after) pairs, and for every state and SIF
  window the largest and the 99.9th-percentile absolute difference and the
  signed mean and median difference in posterior σ of the reference, over
  the rows whose solver status did not change.
- **Throughput.** The faster repetition (the first full run after the warm-up
  is up to a third slower) is compared with the recorded slots/s, with the
  configuration's `timing_tolerance` (15 %: repeated runs on the shared
  machine scatter by 5–15 %), and with the recorded host allocation, with
  `allocation_tolerance` (5 %: repeated runs allocate within 0.5 %). The GC fraction and
  the seconds of each pipeline stage, summed over tasks, are printed beside
  the recorded values.

The script exits with 0 when every product is identical and the timing is
within the tolerances, 1 otherwise, 2 with one message when an input is
missing or a setting is wrong, and 3 when a run fails.

## Tier 3: production throughput

```
CUDA_VISIBLE_DEVICES=1 julia --project=examples/cuda benchmarks/regression/throughput.jl
```

Four processes of 12 threads, each pinned with `taskset` to the cores of one
`core_sets` entry, warm on 64 frames of orbit 58704a, wait for each other,
and then take the next of the 12 JJA granules (540,480 slots, largest first)
from a shared queue until none is left; twice. The rate of a repetition is
all slots divided by the time from the common start to the last granule's
end. The faster repetition is compared with the recorded rate. The
three-window recipe runs without the potassium screen, as in the documented
benchmark of the [performance guide](performance.md). The products go to a
local temporary directory and are deleted after each granule. Each worker
writes its output to `throughput-p<i>.out` and `.err` in the runs directory;
if one fails, the others are stopped and the script exits with 3. Exit
statuses are otherwise those of tier 2.

## Configuration and references

`benchmarks/regression/config.toml` holds every path and setting of tiers 2
and 3 and is read into typed values (`BenchmarkConfig`). `~` is the home
directory and a relative path is relative to the file; to run elsewhere, copy
it, change the paths and pass `--config COPY`. The inputs are not part of the
repository:

- orbit 58704a: `~/data/imap-doas/inputs/58704a/{l1b.h5,met.nc4}`;
- the solar spline bands and ABSCO tables the recipes name, mapped by file
  name in `[spectroscopy]`;
- the 12 JJA granules, by file name in `[granules].queue`, in
  `~/data/imap-doas/inputs/jja`. For timing, stage them on a local disk and
  point `directory` there.

`benchmarks/regression/reference.toml` holds the recorded products (path and
SHA-256), slots/s, host allocation, GC fraction, stage sums, the revision and
the machine. The products themselves (150–200 MB each) stay out of git;
`reference.toml` names each recorded product by its path and SHA-256.
`--record` copies each new product to the
configured `references` directory under its SHA-256 and writes its path,
hash and numbers into `reference.toml`; commit the file with a message that
says why the numbers moved. A recorded product that is missing or changed is
reported and replaced when recording, and stops a plain run before it starts.

Recorded numbers (L40S, Xeon Platinum 8462Y+, revision 48c0aa6 in `reference.toml`):

| Run | slots/s | Host allocation | GC fraction |
|---|---:|---:|---:|
| Three-window recipe, orbit 58704a, one process, 16 threads | 1,822 | 113.9 GB | 0.34 |
| Modern recipe, orbit 58704a, one process, 16 threads | 1,478 | 130.9 GB | 0.28 |
| Three-window recipe, 12 JJA granules, four processes | 5,385 | 1,150.1 GB (four processes) | 0.25 |

The table shows the faster of two repetitions. The first gave 956, 941 and
3,910 slots/s, respectively. Speed and allocation are within the tolerances of
the previous reference (`f4b7917`).

The products changed on purpose, for two reasons. The layer air masses use the
local gravity at the height of the layer: on orbit 58704a the fitted 770 nm
reflector pressure falls by 0.89 hPa in the median, and SIF of footprints 2–8
changes by at most 0.006 posterior σ. The run template excludes detector pixel
46 of footprint 1 in the O₂ band: the modern recipe accepts 294 more 757 nm fits
in that footprint (6,345 → 6,639) and loses none.

## Float32 on the device

A Float32 run computes in Float32 on the device: every kernel that the GPU
retrieval launches is compiled for Float32 and has no double-precision
instruction, and every array uploaded to the device holds Float32 values or
integer indices. The host prepares each sounding in Float64 and converts at
the upload.

- `test/cuda_fp32.jl` owns the check on the GPU. For each recipe of
  `[orbit]` it starts a fresh process (`test/tools/native_device_code.jl`)
  that runs the recipe on the warm-up frames under `CUDA.@device_code`; a
  fresh process, because a kernel compiled earlier in a process is not
  compiled, or dumped, again. No dumped kernel may contain a `.f64` PTX line
  (62 kernels for the modern recipe, 59 for the three-window recipe:
  broadcasts, reductions, fills and copies, the batched solver,
  `radiance_basis!`, `optical_layers!`, `accumulate_layer_columns!`,
  AtmosphericAbsorption's `weighted_absco_nodes!` and
  `footprint_convolution_kernel!`), and the IMAPDOAS kernels of a native run
  (`NATIVE_KERNELS`) must be among them. The process refuses CUDA's fast-math
  mode, whose approximate instructions the check would not see. The file
  repeats the check for the layer-sum kernels of the stacked design and for
  the design and Jacobian kernels of every fixture. Without the orbit data
  the native check is skipped with a message.
- `test/float32_purity.jl` is the CPU proxy that CI runs, for IMAPDOAS's own
  code. KernelAbstractions compiles one body for CPU and GPU, so the walk
  through Julia's optimized inferred code of each IMAPDOAS kernel's Float32
  specializations, of the host code that launches the design and Jacobian
  of every fixture (with linear interpolation on the cases that run its
  slope code), and of every call they make, each walked once, must
  find no value of a Float64 type and no run-time dispatch in IMAPDOAS code.
  It does not enter calls that never return (error paths) or the libm
  functions that CUDA replaces by Float32 intrinsics for exactly the
  argument types listed in `DEVICE_LIBRARY` (`sin(::Float32)`, `x^y` with a
  Float32 or integer exponent, and so on); any other signature is walked.
  The stacked design of deferred layer sums must hand only Float32 values
  and integer indices to the device (`check_device_precision`), also when
  its batches are written into a fitting task's reused staging. Broadcasts,
  fills and reductions from GPUArrays are checked on the GPU only.

### Where Float64 ends

Preparation keeps Float64 where Float32 cannot resolve the quantity, and
converts only differences that Float32 resolves:

- **Wavelengths.** A window's grids (fine grid, detector centres, solar,
  absorption and emission grids) are centred on the window's `center_nm` in
  Float64 and converted as offsets of a few nm. Near 760 nm Float32 resolves
  an absolute wavelength to 6 × 10⁻⁵ nm, a quarter of the 0.00025 nm fine
  grid step; an offset of 1 nm to 6 × 10⁻⁸ nm.
- **Doppler mapping.** The telluric and solar factors `D` differ from one by
  about 10⁻⁵. The device maps `rest = (observed + offset_nm) / D` with
  `offset_nm = center_nm (1 − D)` computed in Float64. The rounding of `D` to
  Float32 (relative 6 × 10⁻⁸, about 18 m/s) then scales only the nm offset,
  not the 760 nm wavelength.
- **ABSCO wavenumber nodes.** Node wavenumbers stay Float64 on the host: at
  13,000 cm⁻¹ Float32 resolves 10⁻³ cm⁻¹, a tenth of the O₂ node step.
  The host brackets every Float64 query wavenumber and uploads Int32 node
  indices and working-precision weights. A table staged with Float32 nodes
  would round them and every query wavenumber, moving layer optical depths
  near strong lines by up to 3 % ([performance guide](performance.md));
  the run setting `float32_table_nodes` reports such tables (`"warn"` by
  default) or refuses them (`"error"`). The device sums only Float32 table
  spectra with Float32 corner weights.
- **Atmosphere.** The reader returns L1B and Met fields in Float64;
  local gravity and hydrostatic integration, layer pressures, temperatures, dry-air columns
  and prior mole fractions are Float64. The host turns them into the ABSCO
  corner weights of each layer sum, stored in the table's Float32, and into
  Float32 layer optical depths for windows without deferred sums.
- **States and priors.** Recipe bounds, prior centres and widths are Float64
  on the host and converted with the state. A state near one whose σ is below
  Float32's resolution there is fitted as an offset: the solar stretch as
  `δ = s − 1`, and the residual solar and atmospheric velocities as velocities.
  Products write the state in Float64 (`s = 1 + δ` on the host).
- **Not on the device:** the radiance normalization of the L1B continuum, the
  absolute detector wavelengths `detector_nm`, and all product writing.
