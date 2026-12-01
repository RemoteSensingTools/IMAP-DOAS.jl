# OCO-2 golden SIF retrieval

This example fits real OCO-2 L1B spectra from orbit 58704a on 2025-07-15.
It uses footprint 4 at consecutive frames 5305–5308 and then skips a frame
before fitting 5310. The first frame and the gap both start a fresh shift
chain. The 758 nm fit retrieves an H₂O slant-column scale and uses a cubic
continuum. The 770 nm fit retrieves the dry O₂ reflecting pressure and uses
a quadratic continuum. Apparent SIF is a flat additive term in each fit.

From the package root, run the included fixture and check the fit against
the reference.

```sh
julia --project=. bin/imap-doas validate examples/oco2/run.toml
julia --project=. bin/imap-doas run examples/oco2/run.toml
julia --project=. examples/oco2/compare_golden.jl examples/oco2/result_cpu.h5
```

For an NVIDIA GPU, instantiate the CUDA example project and run the same
scene and recipe through its CUDA run file.

```sh
julia --project=examples/cuda -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/cuda bin/imap-doas run examples/oco2/run_nvidia.toml
julia --project=. examples/oco2/compare_golden.jl examples/oco2/result_nvidia.h5
```

`golden_scene.h5` contains the calibrated detector spectra and uncertainty,
compact ILS quadrature, TOON solar spectrum, GGG2020 H₂O, and ABSCO v5.2
dry O₂ optical depths on 15 atmospheric layers plus a below-surface extension.
It also includes meteorological pressure bounds and H₂O
anchors, and both fixed L1B Doppler factors. The fixture stores slant optical
depths. The stored relative air masses sum to one. Detector radiance, noise,
and the reference fitted spectra use the reference sounding's L1B continuum
normalization. Multiply by `radiance_scale_photons` to recover photon radiance.

The embedded outputs use `OCO2-SIF-Retrieval`'s exact optimal-estimation fit
with the retrieval settings from `config/products/oco2_golden_l2h.toml`.
Both replays use Float64 and start the reference cache and shift chain at
frame 5305. The comparison ends at the spectral fit, before the product's
zero-level and Raman corrections.

`historical` records the original fit and the values it passed to the next
frame. In the reference's `src/optimal_estimation_solver.jl`, the
`state_from_compact` and `exact_design` closures at lines 173 and 190
assign `state` and `water` from each trial. The diagnostic Jacobian call
at line 303 runs after the final spectrum
is computed and captures the last negative finite-difference trial in those
variables. At line 320 the reported H₂O or pressure therefore differs from
the fitted value by 0.005 in log H₂O scale or 1 hPa, respectively, for
the fixture soundings away from their bounds. The runner uses those reported
values to initialize the next accepted frame.

`reference` records a second replay using the same solver with only the
closures' local variables renamed `full_state`, `trial_state`, and
`trial_water`. The generator
loads this method from a temporary file and retains the source and replay
SHA-256 hashes in the fixture. The comparison checks fitted states, priors,
covariance, averaging-kernel diagonals, spectra and chi-square against this
replay. It also checks the spectra and relative SIF against `historical`.

Regeneration requires the reference project, the matching L1B and
meteorology files, and the spectroscopy paths specified in the reference
configuration.

```sh
julia --project=/path/to/OCO2-SIF-Retrieval examples/oco2/prepare_golden.jl \
    /path/to/OCO2-SIF-Retrieval
```
