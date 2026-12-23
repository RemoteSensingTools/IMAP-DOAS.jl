# Compare column, layer and mode fits

A profile describes how a small set of fitted numbers changes an atmospheric
VMR profile. The example below changes only that parameterization. The gas,
spectroscopy, observation, detector samples and continuum stay the same.

```julia
using IMAPDOAS
gas = Gas(:CO2)
layers = PressureLayers([0., 500., 1100.])    # hPa, intervals (lo, hi]
S = [0.16 0.10; 0.10 0.16]                 # fractional VMR covariance
column = ColumnScale(:co2, gas; prior=GaussianPrior(1., sqrt(0.13)))
profile = GasProfile(:co2, gas, layers; prior=ProfilePrior(ones(2), S))
eof = eigenprofile(:co2, gas, layers, S; nmodes=1)
```

| Component | Value passed to the forward model |
|---|---|
| `ColumnScale` | One multiplier of the reference gas profile. |
| `GasProfile` with `PressureLayers` | One multiplier per pressure interval. Layers outside these intervals retain their reference VMR. |
| `GasProfile` with `ArchivedOCOSubcolumns` | One multiplier per inclusive interval of the bottom OCO full-level pressure. The declared groups contribute their whole layers to the spectrum. |
| `GasProfile` with `ProfileModes(edges, U)` | Each row of `U` gives one pressure interval’s fractional VMR response. Its scale is `1 + U*a` for fitted amplitudes `a`. Zero amplitudes reproduce the reference profile. |
| `eigenprofile` | Retains the leading eigenvectors of the fractional VMR covariance. Their prior variances are the retained eigenvalues. The eigendecomposition uses ordinary Euclidean coordinates on the declared pressure bins. |

For example, the leading eigenvector of the covariance above moves both
pressure groups together. Retaining its first mode gives the same variability
along the column-wide direction as the scalar prior in this example. The
second eigenvector changes the vertical contrast. Model comparisons depend
on which variability the priors allow.

Use the component itself when declaring a window and building the model.

```julia
function fit_model(component, spectroscopy)
    band = Window(:co2; range_nm=(1612.,1614.), states=(component,),
                  polynomial=Polynomial(Legendre(),1))
    RetrievalModel((band,component); spectroscopy)
end
```

`display(model)` or `inspect(model)` shows the transport, path, continuum,
likelihood, fitted quantities, pressure intervals, priors and shared states.
For modal fits, the default amplitude bounds ensure nonnegative VMR in every
pressure interval. Override them with finite `lower` and `upper` vectors when
your physics permits a different box. A Gaussian prior describes information
within the fitted coordinates. Report the local posterior covariance with
care when a fit reaches a bound.

A TOML window can refer to a full profile by its name.

```toml
[windows.co2]
range_nm = [1612, 1614]
states = ["vertical_co2"]

[profiles.vertical_co2]
species = "CO2"
pressure_edges_hpa = [0, 500, 1100]

[profiles.vertical_co2.prior]
kind = "profile_gaussian"
mean = [1.0, 1.0]
covariance = [[0.16, 0.10], [0.10, 0.16]]
```

Set `step` inside a profile table, or pass it to `GasProfile`, to choose
the finite-difference increment for every coordinate of that profile. The
increment is dimensionless for both multipliers and mode amplitudes. A
Float32 run can use a separate recipe with a larger gas-profile step when
roundoff limits the numerical Jacobian. Set wavelength-shift increments
in their own state definition, in pm.

For measured EOFs, add `modes = [[...], [...]]` under the profile. Each inner
array is one pressure interval’s row of loadings. Give the prior in *mode*
coordinates. This allows physically derived, non-orthogonal patterns when the
columns are linearly independent.

## Archived OCO subcolumns

Declare archived OCO groups using `ArchivedOCOSubcolumns([[0, 0.8], [0.8, 1]])`
or the `oco_pressure_fractions` field in a TOML profile. This weak-band water
example uses the archived prior variances in multiplier coordinates.

```toml
[profiles.weak_h2o]
species = "H2O"
oco_pressure_fractions = [[0.0, 0.8], [0.8, 1.0]]

[profiles.weak_h2o.prior]
kind = "profile_gaussian"
mean = [1.0, 1.0]
covariance = [[0.2, 0.0], [0.0, 1.0]]
```

Each group uses the full-level centers and includes both endpoints. A center
exactly on a shared endpoint contributes to both groups. The model omits
layers outside the declared groups. For water, both the reference bottom and
each layer's lookup pressure use `p * (1 + 4 N_water/N_dry)`. Water uses the
dry broadener when looking up cross sections with that effective pressure.
Prepared water optical depths must already use the effective pressure. Native
OCO uses the original Met centers of the retained layers. The default native
atmosphere uses their hydrostatic dry-air and gas columns, under gravity at
the sounding latitude and the height of each layer. Explicit
`[oco] atmosphere = "oco_v42_4"` uses the archive's recursive pressure
interfaces and hypsometric integration. Both use the supplied reference VMR
for dry gases.

The fit uses dimensionless multipliers with nominal initial value 1.
`profile_diagnostics(fit, window, :H2O).subcolumns.reference_column_cm2` gives
each group's reference amount from the sounding. Multiplying the fitted
state by that amount gives the archived amount coordinate. For the full fit
covariance and averaging kernel, let `D` be diagonal with these reference
amounts for the subcolumns and 1 for all other coordinates, in the order of
`fit.names`. The amount covariance is `D * fit.covariance * D`, and the amount
averaging kernel is `D * fit.averaging_kernel / D`. The archive calls an
auxiliary field `dry_air_subVCD`. For H₂O it contains the reference water
amount, and for CO₂ it contains the selected dry-air amount.

## Run the comparison

From the package root, run
`julia --project=. examples/spectroscopy/compare_profiles.jl`. This fits the
bundled two-layer measurement three ways and prints total degrees of freedom
for signal, noise-normalized residual RMS on common detectors, XCO₂ and its
propagated standard deviation.

`compare_models((column=m1, layers=m2, eof=m3), observations)` returns the
complete fits and comparison rows. For a prepared HDF5 file or selected native OCO input it returns one
such record per sounding. The common RMS uses calibrated radiance residuals on
the mask intersection, normalized by the first model's radiance noise. Each
model's reduced χ² uses its own likelihood and degrees of freedom.
`profile_diagnostics(result, :layers, :co2, Gas(:CO2))` gives recovered physical
VMRs, their covariance, and their sensitivity to the fitted coordinates without re-reading the spectroscopy.

The propagated layer covariance is conditional on the chosen basis and the
supplied reference atmosphere. A fixed layer or discarded EOF has no assigned
uncertainty in this calculation. Use Float64 for highly correlated profiles.

The bundled example has 51 detectors and a true column-wide multiplier. The
column and first EOF fits both return XCO₂ of 441.6533 ± 0.1126 ppm. Allowing
the vertical contrast to vary gives 441.6242 ± 4.1366 ppm. The total degrees
of freedom for signal rise from 3.00 to 3.95, including both continuum terms.
The change in column uncertainty quantifies the effect of freeing the
vertical contrast for this synthetic measurement and assumed covariance.
