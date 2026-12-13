# IMAP-DOAS.jl

IMAP-DOAS retrieves gas abundances and solar-induced fluorescence from measured spectra on CPUs and NVIDIA GPUs. A science recipe specifies the atmosphere, spectral windows and fitted parameters. A run file selects the observations, precision and compute backend.

## Fit a CO₂ column

If you prefer to run the fit from the shell and inspect it in MATLAB, see the [MATLAB walkthrough](matlab.md).

Use Julia 1.12 and the adjacent `AtmosphericAbsorption.jl` and `OptimalEstimationRetrievals` (directory `OptimalEstimation`) checkouts described in the [repository guide](repository.md). From the IMAP-DOAS.jl checkout, install the project dependencies.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Start Julia with `julia --project=.`. The bundled example fits two synthetic absorption lines near 1613 nm. The atmosphere has two layers and the fit uses one scale factor for their shared CO₂ profile. The inputs include the line parameters and detector response.

```@example first_fit
using IMAPDOAS

dir = joinpath(pkgdir(IMAPDOAS), "examples", "spectroscopy")
co₂ = State(:co2_scale, GasScale(); species="CO2",
            prior=GaussianPrior(PhysicalEstimate(GasReference()), 0.4))
band = Window(:co2; range_nm=(1612., 1614.), continuum_degree=1, states=(:co2_scale,))
lines = HitranLines(joinpath(dir,"co2_example.par"); edition="synthetic example")
model = RetrievalModel((band, co₂); spectroscopy=(CO2=lines,))

prepared = prepare_retrieval(model, joinpath(dir,"two_layers.h5"))
soundings = retrieve(prepared)   # one entry per sounding in the file
groups = only(soundings)         # the sounding's window groups
group = only(groups)             # windows that share a state are fitted together
fit = only(group.fits)           # one fit per spectrum in the group
i = only(findall(==("co2_scale"), fit.names))
@assert fit.status == :converged && isapprox(fit.state[i], 1.04; atol=1e-6) # hide
(; windows=group.windows, parameter=fit.names[i], scale=round(fit.state[i]; digits=5), status=fit.status)
```

The spectrum was generated with a CO₂ profile 4% above its reference. The model also fits a continuum level and slope. `prepare_retrieval` reads the spectra and binds them to the model that prepared them. A prepared scene owns its windows, priors and bounds. `retrieve(prepared; algorithm, acceptance)` can change only the solver and the fit-acceptance policy. The two-argument forms `retrieve(model, scene)` and `retrieve_batch(model, scenes)` check that `model` prepared the scenes. They throw an error for any other model. A `Run` binds the model to observations and selects the compute backend. This example writes a temporary netCDF (CDF-5) product and reads the prior of `co2_scale` back from it. `explain_prior` needs the per-row prior trace, which the default product leaves out, so the run keeps it with `omit=()`.

```@example first_fit
mktempdir() do out
    format = IMAPDOAS.RetrievalIO.CDF5()
    job = Run(model; scene=joinpath(dir,"two_layers.h5"), output=joinpath(out,"co2.nc"), backend=CPU(),
              product=ColumnarOutput(format; omit=()))
    audit = explain_prior(format, run_retrieval(job), "co2_scale")
    (; source=audit.base_center_source, center=audit.center, fitted=round(audit.fitted; digits=5))
end
```

`RetrievalModel` and `Recipe` name the same Julia type. A tuple of typed components or a TOML recipe can drive the same CPU and CUDA methods. Window order follows the supplied Julia sequence. TOML windows use lexical order. Each window lists its state IDs in fit order. Reuse an ID to fit a shared state jointly across windows. For a direct-sun spectrum, select `path=DirectSun()` on the window. For the archived OCO likelihood, select `fit_space=LogRadianceSpace()` and its compatible emission and state components.

The bundled TOML version runs from the shell.

```sh
julia --project=. bin/imap-doas run examples/spectroscopy/run.toml
```

The command writes `examples/spectroscopy/result.nc`. To keep multiple runs, give each run file its own `output` path. The [products page](products.md) describes the variables of the product, and the [scene and result format](scene.md) describes the fitted state, uncertainties, residuals and convergence status.

## Extend the model

The [source map](source-map.md) follows one sounding from observation to optical depth, detector radiance, Jacobian, and output.

Each physical choice is a Julia type, and the code selects its behavior by dispatch. A new component adds a type and its methods, and no existing branch changes. Radiative transfer is the worked example. A new transport model subtypes `AbstractRadiativeTransfer` and implements `prepare_transport` and `transport_evaluator`. It then serves every window on CPU and GPU, as the [transport guide](transport.md) shows. Emission planes, continuum placements, fit spaces, priors and acceptance policies follow the same pattern.

## Use your own observations

- Follow the [retrieval guide](retrieval.md) for the forward model, state vector and uncertainty calculation.
- See [recipes](recipes.md) to choose a window, parameter or solar source.
- Use the [native OCO example](native-oco.md) to process L1B radiances with matched meteorology.
- Fit the two [GOSAT polarizations](gosat.md) or a [TCCON direct-sun spectrum](tccon.md) from Park Falls.
- Compare a column multiplier, correlated pressure layers and reduced EOFs in the [profile guide](profiles.md).
- Trace a parameter’s center and uncertainty in the [prior guide](priors.md).
- Use the [Julia API](api.md) to prepare in-memory spectra or integrate a retrieval into an existing workflow.
