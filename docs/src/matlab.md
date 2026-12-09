# Run a retrieval and inspect it in MATLAB

Use the command line to run IMAP-DOAS, then open its HDF5 or NetCDF output in MATLAB. The science recipe tells Julia what to fit. The run file selects observations and an output path.

## Fit a known CO₂ column

From the repository root, follow the [installation steps](index.md), then run the bundled example.

~~~sh
julia --project=. bin/imap-doas inspect examples/spectroscopy/recipe.toml
julia --project=. bin/imap-doas run examples/spectroscopy/run.toml
~~~

The first command prints the fitted parameters, priors, and continuum. The second writes `examples/spectroscopy/result.h5`. The synthetic observation has two atmospheric layers and a CO₂ column 4% above its reference.

In MATLAB, keep the repository root as your working directory. Open the CO₂ fit, find the column multiplier by name, and plot the measurement and fitted spectrum.

~~~matlab
file = fullfile("examples", "spectroscopy", "result.h5");
fit = "/soundings/1/co2/1";

names = string(h5read(file, fit + "/names"));
state = h5read(file, fit + "/state");
sigma = h5read(file, fit + "/posterior_sigma");
gas = find(names == "co2_scale");

assert(isscalar(gas));
assert(abs(state(gas) - 1.04) < 1e-6);
fprintf("CO2 scale %.5f +/- %.5f\n", state(gas), sigma(gas));

wavelength = h5read(file, fit + "/detector_nm");
modeled = h5read(file, fit + "/modeled");
residual = h5read(file, fit + "/residual");
use = logical(h5read(file, fit + "/mask"));
measured = modeled + residual;

plot(wavelength(use), measured(use), ".", wavelength(use), modeled(use), "-");
xlabel("Vacuum wavelength (nm)");
ylabel("Radiance (scene units)");
legend("Measurement", "Fit");
~~~

The HDF5 path is `/soundings/<row>/<window group>/<spectrum>`. `state`, `names`, and `posterior_sigma` share an index. The state includes the fitted polynomial coefficients as well as `co2_scale`. The saved residual is measurement minus fit. Use `mask` before analyzing residuals or reconstructed measurements.

## Read a columnar orbit product

For `format = "netcdf4"`, use `ncinfo` and `ncread`. For `format = "netcdf"`, the file uses CDF-5. In MATLAB R2026a, the high-level readers reject this format, and the low-level `netcdf.getVar` can read it. This example reads the sounding IDs and keeps only rows that were written.

~~~matlab
nc = netcdf.open("orbit.nc", "NOWRITE");
closeFile = onCleanup(@() netcdf.close(nc));
soundingId = netcdf.getVar(nc, netcdf.inqVarID(nc, "sounding_id"));
rowWritten = netcdf.getVar(nc, netcdf.inqVarID(nc, "row_written"));
soundingId = soundingId(rowWritten == 1);
clear closeFile
~~~

The low-level interface returns the stored values. See the [product schema](products.md) for column names, radiance scaling, fill values, and flag meanings.

## Read the Julia model as array operations

| In MATLAB | In this package |
| --- | --- |
| Pick wavelength samples and load an observation struct | `prepare` binds observation fields to a `Window` and prepares the detector response, noise, and spectral grids |
| Evaluate `sigma .* gas_column` for each atmospheric layer | `optical_depth` returns wavelength × layer vertical optical depths |
| Sum the weighted layer depths and form `solar .* exp(-air_mass .* tau)` | The fine-grid kernel evaluates the solar and telluric spectra on their own rest-frame grids and adds the selected emission terms |
| Multiply an instrument-response matrix by the fine-grid spectrum | The window design applies the measured or supplied instrument line shape to each radiance basis column |
| Differentiate the detector model, then update the fitted parameters | The Jacobian propagates the fine-grid derivatives through the detector and fit-space transformation, and the optimal-estimation solver updates the state |

A Julia `Window` or `State` is a typed specification of a physical choice. Multiple methods can share a function name and select a formula from the types of its arguments. For example, the emission transmission for `SurfaceSIF()` depends on the viewing optical depth, while `ApparentSIF()` has unit transmission. Both enter the same forward kernel. The [source map](source-map.md) shows where to follow each step.
