# Measuring retrieval performance

For a quick CPU check, run `julia -t1 --project=. examples/spectroscopy/benchmark_components.jl` from the repository root. The bundled example recovers a known CO₂ scale, checks detector quadrature independently, and reports warmed median times and host allocations in both working precisions. A native orbit additionally includes L1B and Met access, calibration, spectroscopy, quality screening and HDF5 output.

## From one sounding to an orbit

Use `examples/oco2/native/profile_pipeline.jl` with the production run TOML. Record the grid spacing, source hashes, backend, precision, CPU affinity, worker count, per-band usable pixels, solver iterations and convergence. Compare identical sounding IDs. For CUDA, synchronize before and after a timed region. A batch of columns sharing one instrument response is a separate experiment from processing a sequence of independent scenes.

On one Xeon Platinum 8462Y+ core, the Float64 wider-SIF fit on frame 4256, footprint 1 of OCO-2 orbit 58704a used 20 forward evaluations in three iterations. The weak and strong CO₂ fits used 65 evaluations each in four iterations, including finite differences for the posterior. These native scenes used a 0.125 pm grid and measured ILS.

| Prepared component (ms) | Wider SIF | Weak CO₂ | Strong CO₂ |
|---|---:|---:|---:|
| Apply detector response | 0.66 | 1.07 | 1.79 |
| Evaluate forward model, including response | 1.19 | 4.52 | 6.88 |
| Fit and posterior, including forward evaluations | 24.0 | 270 | 440 |

The detector application allocated zero Julia heap bytes. A prepared forward evaluation allocated 496–544 bytes. Whole-run allocations have different owners. For example, a CO₂ subcolumn fit prepares its layer optics using the measured pressure, temperature and humidity, and source files and footprint calibration have a one-time cost. Stage times can overlap when workers run concurrently. Report wall time per attempted slot and the counts of prepared and converged fits.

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

## Numerical checks

Compare sounding IDs, detector masks, success status and iterations before comparing radiance, retrieved quantities and uncertainties on successful fits. Small spectral differences can move an optimizer across its convergence threshold. On a separate 1,024-slot OCO-2 selection, increasing the dimensionless finite-difference step for weak CO₂ and H₂O subcolumn multipliers from 0.001 to 0.00492157 increased weak-band convergence from 903 to 971 of 997 ready scenes. CPU Float64 converged on 992. Across the complete granule the larger step recovered a net 4,553 weak-band convergences over the nominal GPU run. On sampled common successes its p95 XCO₂ difference from CPU Float64 was 0.00552 ppm. Median iterations were four in the weak band and five in the strong band. The strong-band settings were identical, yet 2,046 previous successes became failures and 2,034 previous failures converged. The net count alone hides this variation. The [profile recipe](profiles.md) exposes this step separately from the prior uncertainty.

The [integration-grid study](sif-grid.md), [CO₂ grid study](gas-grid.md) and [wider SIF replay](red-windows.md) compare accuracy as the integration spacing changes. The [spectroscopy guide](operational-spectra.md) describes which inputs can be shared across soundings.

## Profiling a CUDA retrieval

Select a small representative set of real frames and footprints in a Float32 run TOML. From the package checkout run

```sh
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o native-fp32 julia -t16 --project=examples/cuda examples/cuda/profile_native.jl run.toml
```

The script warms the same selection in a temporary file, synchronizes the GPU and then traces a second retrieval through its normal output path. NVTX marks preparation, spectroscopy, retrieval and product writing. Overlapping CUDA streams and host workers make summed kernel and stage durations larger than their wall-time contribution. Use the union of the activity intervals for device-busy time. Record the hardware-counter access setting when reporting occupancy or warp stalls.

In a warmed Nsight Systems trace of 16 distinct OCO-2 slots, the wider SIF retrieval launched 4,147 CUDA kernels. The two CO₂ fits launched 26,016 and transferred 2.60 GB host-to-device and 1.85 GB device-to-host. The singleton QR kernel launched one block of one thread per invocation. It accounted for 56% of summed SIF kernel time and 55% for CO₂. Whole-granule throughput also includes HDF5 I/O, source checksums, host allocation and garbage collection. These costs make a short trace a poor predictor of per-orbit wall time.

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
The Float32 and Float64 audit included those spectra, the two-layer CO₂
quickstart, a MethaneSAT case, and two native OCO selections, one containing
an L1 rejection. All 12 batch calls inferred concrete results. JET reported
zero findings across the 84 checked numerical signatures on Julia 1.12.6.

To audit both file entry points (`prepare` and `run_retrieval`), run

```sh
julia --project=test examples/oco2/native/check_inference.jl --driver examples/spectroscopy/run.toml
```

This mode prints all strict findings and inferred return types for both calls. It exits with a failure status when either call has findings or an abstract return. The analysis does not write a retrieval product.

On the four-window OCO file, JET 0.11.6 reported 1,474 findings from `prepare` in Float32 and 1,325 in Float64. The streaming `run_retrieval` returned a `String` with 120 findings in each precision. The bulk reader inferred `Vector{<:SpectralScene}`. The input file determines the native variables and which scenes pass screening. Opening a previously boxed callback exposed more paths to the analyzer, while serial and threaded products retained identical spectra, states and masks.

To investigate a finding, trace the reported call using its actual prepared input. The checked numerical signatures include a correlated CO₂ retrieval through IMAPDOAS, OptimalEstimation, AtmosphericAbsorption, InstrumentOperator and the native extension. The comparison tests also check that changing the column, layer or EOF representation preserves its profile grid and covariance in both working precisions.

Run the device checks for an L40S with `julia --project=examples/cuda test/cuda_fp32.jl`. They recover known emission, profile and wavelength parameters from independent spectra in Float32 with CUDA scalar indexing disabled. Their CPU calculations supply the physical reference.
