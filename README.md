# IMAP-DOAS.jl

IMAP-DOAS fits layered gas absorption and solar-induced fluorescence to detector radiances by iterative maximum a posteriori estimation. A science recipe defines the forward model, fitted quantities, priors, and spectral windows. A run file identifies observations, output, precision, and execution backend. Julia imports the package as `IMAPDOAS`.

## Run a retrieval

Use Julia 1.12. This development version uses the adjacent `AtmosphericAbsorption.jl` and `OptimalEstimation` checkouts. AtmosphericAbsorption computes the molecular spectroscopy. OptimalEstimation supplies the CPU and batched MAP solvers. Use local solver revision `7fd3f9e0aa717332750fc7e898cb0e8bd68e2ea5` or a descendant containing `solve_batch`. From this directory:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. bin/imap-doas inspect examples/methanesat/recipe.toml
julia --project=. bin/imap-doas validate examples/methanesat/run.toml
julia --project=. bin/imap-doas run examples/methanesat/run.toml
```

The [two-layer CO₂ example](examples/spectroscopy/README.md) computes optical depths from line parameters through AtmosphericAbsorption and recovers an injected gas scale. The [MethaneSAT recipe](examples/methanesat/recipe.toml) fits CO₂, CH₄, and H₂O over 1598–1683 nm with nine gas scales and a detector-space continuum. Its HDF5 fixture includes simulator radiances, instrument response, and independent reference states and diagnostics. The [OCO-2 recipe](examples/oco2/recipe.toml) performs two independent SIF retrievals using measured ILS, fixed solar and spacecraft Doppler factors, and a fitted residual shift. The 758 nm fit retrieves H₂O and the 770 nm fit retrieves an effective O₂ reflecting pressure. The OCO fixture includes consecutive frames and a gap.

For NVIDIA, instantiate the CUDA environment and select the CUDA run file:

```sh
julia --project=examples/cuda -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/cuda bin/imap-doas run examples/oco2/run_nvidia.toml
```

## Compose the science recipe

Version 1 uses named tables. Window names and state names are chosen by the author. For example, the following excerpt binds one methane scale to a window:

```toml
[states.methane_boundary_layer]
kind = "scale"
species = "CH4"
pressure_hpa = [800, inf]
mean = 1.0
sigma = 0.05

[windows.swir]
range_nm = [1598, 1683]
continuum_degree = 3
continuum = "post_ils"
emission = "none"
states = ["methane_boundary_layer"]
fixed_gases = ["H2O", "CO2"]
```

Layers in the pressure interval `(800, ∞]` are scaled. Other CH₄ layers retain their prior amounts. Reference this same state ID in a second window to fit it jointly with one prior. Give the second window its own ID for an independent retrieval. Overlapping pressure groups for one gas within a window are rejected. `inspect` prints group membership and the linear-then-nonlinear ordering used for covariance and averaging kernels.

| Choice | Recipe fields |
|---|---|
| Window | `range_nm`, optional `reference_nm`, `continuum_degree`, `continuum = "pre_ils"` or `"post_ils"` |
| Emission | `"none"`, `"apparent"` (additive at the sensor), or `"surface"` (attenuated on the viewing leg); supplied SIF shapes must be normalized at `reference_nm` |
| Fitted states | `"scale"` or `"log_scale"` for a named species, `"shift"` in pm, `"reflector_pressure"` in hPa for fixed gas profiles |
| Priors | `mean`, `sigma`, optional `lower`, `upper`, and absolute derivative `step`; log-scale priors use natural-log coordinates |
| Frame sequence | A shift state may set `walk_sigma` in pm and `accept_chi2`. The previous accepted posterior variance plus walk variance sets the next shift prior. Frame gaps and failed quality gates reset it. |
| Inversion | `[solver]` with `algorithm = "safeguarded_gauss_newton"` or `"gauss_newton"`, `max_iter`, and `tolerance` |
| Instrument | `instrument = "prepared"` reads an integrated response matrix; `"measured"` integrates sampled ILS ordinates using InstrumentOperator |
| Spectroscopy | Optional `[spectroscopy.GAS]` with `source = "prepared"` (layer optical depths), `"cross_section"` (tabulated per-layer cross sections), `"absco"`, `"interpolation_lut"`, or `"hitran"`. The last three take a recipe-relative `file`. HITRAN also takes `edition` and selects the named molecule from the local line list. |

## Working with the RemoteSensingTools ecosystem

IMAP-DOAS owns spectral windows, paths, state sharing and observation weighting. A mission reader can pass ordinary Julia arrays into the retrieval without an intermediate HDF5 file. [AtmosphericAbsorption.jl](https://github.com/RemoteSensingTools/AtmosphericAbsorption.jl) evaluates the spectroscopy and [InstrumentOperator.jl](https://github.com/RemoteSensingTools/InstrumentOperator.jl) integrates the detector response. The inverse problem goes to [OptimalEstimation.jl](https://github.com/RemoteSensingTools/OptimalEstimation) together with its numerical strategy.

```julia
using IMAPDOAS
recipe = Recipe(science_table; directory=data_directory)
# Each window supplies arrays at the paths in the scene format.
scene = prepare(recipe, window_arrays; spectroscopy=Dict("CO2" => co2_model))
results = retrieve(recipe, scene)
```

Here `co2_model` is an existing AtmosphericAbsorption cross-section model. Its own architecture is preserved. A file-backed spectroscopy model is loaded once per preparation and reused across windows and soundings. To supply an existing compact InstrumentOperator, pass `response_matrix(instrument)` as the window's `"response"` array. Instrument and spectroscopy providers remain usable separately by other mission tools.

## Julia API

```julia
using IMAPDOAS
run = read_run("examples/oco2/run.toml")
scenes = prepare(run)
fits = retrieve_batch(run.recipe, scenes; backend=CPU())
first_window = fits[1][1].fits[1]
first_window.names, first_window.state, first_window.covariance
```

`simulate(scene, linear_coefficients, nonlinear_state; group, sounding)` evaluates a prepared model at a supplied state. `prepare(recipe, windows::AbstractDict)` accepts instrument data in memory. Each window maps its dataset paths to arrays. The file and in-memory interfaces use the same model builder. `retrieve` fits one prepared scene. `retrieve_batch` preserves the frame history across scenes. `run_retrieval(run)` writes a new HDF5 product.

Continuum and SIF use an exact conditional linear solve at each nonlinear iteration. Uncertainty is evaluated from the full local Jacobian with the linear–nonlinear covariance blocks. Gas column outputs include the dry-air-weighted mole fraction, its propagated uncertainty, vertical column, and the row derivative of the retrieved mole fraction with respect to **all** state coordinates (`gradient' * A`). The latter includes cross-gas sensitivity and uses the units of each state coordinate. A bound-active posterior is the local unconstrained Rodgers covariance at the final point.

See the [scene format](docs/scene.md) for dimensions, units and output fields. CPU tests include Aqua, ExplicitImports, JET and numerical reference checks. Run `julia --project=. -e 'using Pkg; Pkg.test()'` from this checkout.

For the optional measured-ILS and spectroscopy integration checks, run
`JULIA_LOAD_PATH="@:${PWD}/../InstrumentOperator.jl:@stdlib" julia --project=. test/providers.jl`
from the package root with the sibling instrument environment instantiated. On an NVIDIA host, run
`julia --project=examples/cuda test/cuda.jl` for CPU/CUDA parity across both missions and the native line-by-line example.
