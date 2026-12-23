# Tests

The suite checks principles, one lean test each, on the smallest case that
shows the principle. New code adds a test only for a new principle or for a
pinned bug, and names the bug in the test.

## Running

From the package root:

```sh
julia --project=. -e 'using Pkg; Pkg.test()'                                  # every file, in parallel
julia --project=. -e 'using Pkg; Pkg.test(test_args=["--jobs=1"])'            # serially, in one worker
julia --project=. -e 'using Pkg; Pkg.test(test_args=["priors.jl"])'           # one file (or several)
julia --project=. -e 'using Pkg; Pkg.test(test_args=["extended"])'            # add the remaining precision repeats
julia --project=. -e 'using Pkg; Pkg.test(test_args=["--optimize=2"])'        # workers compile at -O2
julia --project=. -e 'using Pkg; Pkg.test(test_args=["--shard=1/2"])'         # the first of two halves
```

[runtests.jl](runtests.jl) runs each file in a module of its own, so files
share no names. A file sets up everything it uses, so the files can run in
any order; quality.jl runs first, before other files add methods for their
test types to IMAPDOAS functions. The runner runs the files in worker
processes (stdlib `Distributed`), by default one per CPU thread that fits in
memory and at most one per file, and prints each file's output whole when it
finishes, then a table of files, outcomes and times. Named files run in the
order of `TEST_FILES`. `--jobs=N` sets the number of workers; `--jobs=1` runs
the files one after another in one worker. Every worker uses one BLAS thread,
so a file computes the same serially and in parallel, and inherits the test
process's Julia threads and bounds checks. Workers compile with `-O1` unless
`--optimize=N` says otherwise: nearly all of the suite's time is compilation,
and the tests check results, not speed. A tuple of files in `TEST_FILES` runs
in order on one worker, so that a later file reuses what an earlier one
compiled (frozen_numbers.jl evaluates the Float32 designs that
float32_purity.jl compiles; native_sif_recipe.jl reads through the native
reader that native_blocks.jl compiles). A job without a result after
`JOB_DEADLINE_SECONDS` fails its files by name. A worker runs several files, and the
methods a file adds to IMAPDOAS functions (a test state kind, a `Val` label)
stay defined for the files that follow it on that worker; a file must not
depend on them being absent. A new test file must be added to `TEST_FILES` in
runtests.jl, which refuses to run while a file is unlisted.

CI runs the default group, in two halves on two runners, on every push and
pull request, and the extended group on pushes to `main`, all at `-O1`. There
the two files whose rounding depends on the optimization level,
float32_purity.jl and frozen_numbers.jl, run once more at Julia's default
`-O2`.

Shared scenes, recipes and checks are plain functions in the module
`TestFixtures` ([fixtures.jl](fixtures.jl)), which each process loads once; a
file that uses them starts with

```julia
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures
```

The product checks of the writer tests (every delivered fit read back from the
product, every dimensional column declared in its unit) are loaded the same way from [product_checks.jl](product_checks.jl).
Almost all of the suite's time is compilation: each distinct type combination of a recipe (windows,
states and their priors, solver, interpolant, precision) is compiled once per
process. A test therefore reuses a fixture's recipe unless its own
combination is the principle under test. The groups of
[test_groups.jl](test_groups.jl) select repeats: the default runs each
principle once, mostly in Float64, `extended` adds the remaining precision,
interpolant and recipe repeats.

The CUDA suites are run by hand on a GPU (instantiate `examples/cuda` first):

```sh
julia --project=examples/cuda test/cuda_fp32.jl   # Float32 device fits
julia --project=examples/cuda test/cuda.jl        # also Float64 and the OCO-2 golden case
```

They include the CPU test files for their `check_*` functions, without the
files' own test sets, and run those checks on the device.

## Principles

| Principle | Test files |
|---|---|
| Package hygiene: Aqua, explicit imports, doctests, JET on the package and on numerical signatures | [quality.jl](quality.jl) |
| Every path the guides cite exists; every source file has a header and a place in the source map | [source_references.jl](source_references.jl) |
| Every example recipe, run and script parses and validates without its data | [example_recipes.jl](example_recipes.jl) |
| A recipe is a typed model: constructors, TOML and a composed model give the same retrieval | [components.jl](components.jl), [model.jl](model.jl), [prepared_retrieval.jl](prepared_retrieval.jl) |
| The same physical samples give the same answer in any window, fit space or profile representation | [model.jl](model.jl), [profile_prior.jl](profile_prior.jl) |
| Priors: typed sources and laws, fixed physical inputs, provider validation, solver precision | [priors.jl](priors.jl), [physical_priors.jl](physical_priors.jl) |
| Footprint sequences: walking priors, warm starts, shift acceptance, resets on fire | [sequence_priors.jl](sequence_priors.jl), [native_sequence_checkpoint.jl](native_sequence_checkpoint.jl) |
| A product explains itself: priors, recipe, software fingerprints, acceptance and bound flags | [recipe_snapshot.jl](recipe_snapshot.jl), [software_provenance.jl](software_provenance.jl), [acceptance.jl](acceptance.jl) |
| Prepared file fields keep their precision and ownership; prepared scenes follow their frame metadata; a scene input that is misspelled, missing or too short is refused, never replaced by a default | [scene_fields.jl](scene_fields.jl) |
| A known state is recovered from an independent synthetic spectrum, for each state family | [truth_recovery.jl](truth_recovery.jl), [continuum_polynomial.jl](continuum_polynomial.jl), [spectral_shapes.jl](spectral_shapes.jl), [wavelength_calibration.jl](wavelength_calibration.jl), [solar_stretch.jl](solar_stretch.jl), [atmospheric_velocity.jl](atmospheric_velocity.jl), [transport.jl](transport.jl), [profile_modes_physics.jl](profile_modes_physics.jl), [profile_prior.jl](profile_prior.jl), [archived_oco_subcolumns.jl](archived_oco_subcolumns.jl), [effective_oxygen_pressure.jl](effective_oxygen_pressure.jl), [effective_surface_emission.jl](effective_surface_emission.jl), [historical_sif.jl](historical_sif.jl), [direct_sun.jl](direct_sun.jl) |
| A residual atmospheric velocity moves only the gas lines, toward longer wavelengths when positive; Float32 resolves 10 m/s; it is distinguishable from a detector shift and from a solar velocity, but not from both | [atmospheric_velocity.jl](atmospheric_velocity.jl) |
| The fitted continuum is rebuilt from a product alone | [continuum_model.jl](continuum_model.jl), [column_ratios.jl](column_ratios.jl) |
| The analytic Jacobian is the derivative of the forward model, for each state kind, continuum basis, placement and fit space | [analytic_jacobian.jl](analytic_jacobian.jl) |
| Analytic and finite-difference Jacobians reach the same fit; a scheme defined outside IMAPDOAS runs through retrieval and products | [analytic_fits.jl](analytic_fits.jl) |
| The Jacobian is a typed choice; a fallback to finite differences is recorded with its reason | [jacobian_choice.jl](jacobian_choice.jl) |
| A line-search trial reaches every window's response; the CPU evaluates every sounding | [trial_design.jl](trial_design.jl) |
| Soundings fitted together in one batched solve equal their independent fits, also with a fitting task's reused chunk staging | [stacked_retrieval.jl](stacked_retrieval.jl) |
| Chunks fitted on several tasks reach the writer once each, in acquisition order, and a failed fit stops them all; each fitting task's reused host batches equal fresh ones and allocate no new batch; stacked layer matrices uploaded sounding by sounding, and unstored zero curvatures, hold the bits of the host stack | [host_pipeline.jl](host_pipeline.jl) |
| Batched device layer sums equal the host layer optics, including the layers a fitted reflecting boundary cuts: the cut, its analytic pressure derivative (also against finite differences), the same design and Jacobian columns with a residual atmospheric velocity, whose gas grid the deferred layers, virtual layer and surface column follow, recovery of the reflector pressure and screening of negative effective O₂ slabs | [batched_layer_optics.jl](batched_layer_optics.jl) |
| Spectroscopy inputs: ABSCO lookups and subcolumns, Float32 layer depths, isotopologues, providers; line-by-line in [model.jl](model.jl) | [absorption.jl](absorption.jl), [layer_optics.jl](layer_optics.jl), [isotopologues.jl](isotopologues.jl), [providers.jl](providers.jl) |
| Layer air mass under gravity that varies with latitude and height, against potential theory and a thin-slice integration | [hydrostatic_layers.jl](hydrostatic_layers.jl), native columns in [native_oco.jl](native_oco.jl) |
| Solar spectra from a recipe | [solar.jl](solar.jl) |
| Potassium: K I emission, the fitted linewidth, the screen and its detection keys, the quick screen | [potassium.jl](potassium.jl), [width.jl](width.jl), [potassium_detection.jl](potassium_detection.jl), [quick_potassium.jl](quick_potassium.jl) |
| Fire classification changes the fitted state and the published SIF | [fire.jl](fire.jl), [fire_footprints.jl](fire_footprints.jl) |
| Gas-column ratios and the OCO cloud decision | [column_ratios.jl](column_ratios.jl) |
| The native OCO reader: measured ILS, quality bits, pressure, pixels, streaming and chunked runs; a reused per-worker preparation scratch leaves every prepared scene unchanged, and its scenes of one footprint share one centered fine grid | [native_oco.jl](native_oco.jl), [l1b_operation_mode.jl](l1b_operation_mode.jl) |
| The shipped three-window OCO-2 SIF recipe, run from L1B and Met files on the CPU, accepts every sounding and returns the shifts, SIF, H₂O, reflecting pressure and O₂ of an independent forward model, above and below the surface | [native_sif_recipe.jl](native_sif_recipe.jl) |
| Native L1B and Met fields read in chunk-aligned blocks give the scenes of per-sounding reads, bit for bit, also while a netCDF-4 product is written on other tasks | [native_blocks.jl](native_blocks.jl) |
| A walking run split into segments continues exactly as one continuous run | [native_sequence_checkpoint.jl](native_sequence_checkpoint.jl) |
| Products hold every fit the run delivers, at the stored precision; prepared scenes fitted in chunks equal one-by-one fits | [writers.jl](writers.jl), [writers_native.jl](writers_native.jl), [writers_continuum.jl](writers_continuum.jl) |
| An output path holds one complete file or none, is written by one run at a time and is never replaced | [writers.jl](writers.jl), the catalog in [writers_continuum.jl](writers_continuum.jl) |
| The command line: an input error prints its message only, every product format works without another package, and the exit status says whether a fit was accepted | [command_line.jl](command_line.jl), [writers.jl](writers.jl) |
| Real OCO-2 soundings reproduce the recorded reference fits (golden tests, below) | [golden_oco2.jl](golden_oco2.jl) |
| Refactors keep the numbers: CPU designs, Jacobians and fits keep their recorded bits on a recorded platform, and anywhere their recorded fingerprints and values in posterior σ; every Float32 fit ends within 0.05 σ of its Float64 fit (tier 1 of the [regression benchmarks](../docs/src/regression.md)) | [frozen_numbers.jl](frozen_numbers.jl) |
| Float32 on the device: IMAPDOAS's kernels and the host code that launches them compute in Float32 alone, and a stacked design uploads only Float32 values and integer indices (on a GPU, [cuda_fp32.jl](cuda_fp32.jl) checks the PTX of every kernel of the native recipes) | [float32_purity.jl](float32_purity.jl) |

## Golden tests

[golden_oco2.jl](golden_oco2.jl) replays the bundled OCO-2 soundings
([examples/oco2](../examples/oco2/README.md)): real L1B spectra of orbit
58704a, footprint 4, frames 5305–5310 with a gap. Against the fits recorded
from the reference implementation it compares each fitted state, prior and
first guess (the shift walk from frame to frame), covariance,
averaging-kernel diagonal, fitted radiance and reduced χ², with the original
solver (finite-difference Jacobians, linear interpolation) and with the
default one (analytic Jacobians, Catmull–Rom) within the tolerances stated
in the file. They protect the results on real measurements: a change that
moves them must say why.
