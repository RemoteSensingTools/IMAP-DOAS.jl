# Run a retrieval and inspect it in MATLAB

Use the command line to run IMAP-DOAS, then open its netCDF output in MATLAB. The science recipe tells Julia what to fit. The run file selects observations and an output path.

## Fit a known CO₂ column

From the repository root, follow the [installation steps](index.md), then run the bundled example. Skip the run command if you just produced this file during installation.

~~~sh
julia --project=. bin/imap-doas inspect examples/spectroscopy/recipe.toml
julia --project=. bin/imap-doas run examples/spectroscopy/run.toml
~~~

The first command prints the fitted parameters, priors, and continuum. The second writes `examples/spectroscopy/result.nc`. The synthetic observation has two atmospheric layers and a CO₂ column 4% above its reference.

The product is a classic netCDF file in the CDF-5 variant. In MATLAB R2026a, the high-level readers such as `ncread` reject CDF-5, and the low-level `netcdf.getVar` can read it. For `format = "netcdf4"` in the run file's `[product]` table, `ncinfo`, `ncread` and `ncreadatt` work as usual.

In MATLAB, keep the repository root as your working directory. Open the CO₂ fit, find the column multiplier by name, and plot the measurement and fitted spectrum. The [bundled run](../../examples/spectroscopy/run.toml) sets `spectra = "all"` under `[product]` to keep the per-pixel spectra. If an older file lacks `co2__modeled` or `co2__residual`, move the old product aside and rerun the example with this setting.

~~~matlab
file = fullfile("examples", "spectroscopy", "result.nc");
nc = netcdf.open(file, "NOWRITE");
closeFile = onCleanup(@() netcdf.close(nc));
readVar = @(name) netcdf.getVar(nc, netcdf.inqVarID(nc, name));
row = 1;

names = string(deblank(cellstr(readVar("co2__states")')));
state = readVar("co2__state");
sigma = readVar("co2__posterior_sigma");
gas = find(names == "co2_scale");

assert(isscalar(gas));
assert(abs(state(gas, row) - 1.04) < 1e-6);
fprintf("CO2 scale %.5f +/- %.5f\n", state(gas, row), sigma(gas, row));

wavelength = readVar("co2__detector_nm");
modeled = readVar("co2__modeled");
measured = modeled + readVar("co2__residual");  % co2__radiance is stored for native detector windows only
mask = readVar("co2__mask");
use = mask(:, row) == 1;

plot(wavelength(use, row), measured(use, row), ".", wavelength(use, row), modeled(use, row), "-");
xlabel("Vacuum wavelength (nm)");
ylabel("Radiance (fit units)");
legend("Measurement", "Fit");
clear closeFile
~~~

Each fit group has its own variables, named `<group>__<field>`; the group name is its window IDs joined with `+`. MATLAB returns the dimensions in Julia order, so the sounding index is the last one. `<group>__states` holds the state names; `<group>__state`, `<group>__prior_sigma` and `<group>__posterior_sigma` share its index. The state includes the fitted polynomial coefficients as well as `co2_scale`. `<group>__residual` is measurement minus fit and is NaN on masked channels. Channels beyond a row's `<group>__window_channel_count` are fill, so use `<group>__mask` before analyzing residuals or measurements.

## Read an orbit product

This example reads the sounding IDs of a CDF-5 orbit product and keeps only rows that were written.

~~~matlab
nc = netcdf.open("orbit.nc", "NOWRITE");
closeFile = onCleanup(@() netcdf.close(nc));
soundingId = netcdf.getVar(nc, netcdf.inqVarID(nc, "sounding_id"));
rowWritten = netcdf.getVar(nc, netcdf.inqVarID(nc, "row_written"));
soundingId = soundingId(rowWritten == 1);
clear closeFile
~~~

The low-level interface returns the stored values without masking fill. `netcdf.getAtt(nc, netcdf.getConstant("NC_GLOBAL"), "schema_version")` reads a global attribute. See the [product schema](products.md) for column names, radiance scaling, fill values, and flag meanings.

## Read the Julia model as array operations

| In MATLAB | In this package |
| --- | --- |
| Pick wavelength samples and load an observation struct | `prepare` binds observation fields to a `Window` and prepares the detector response, noise, and spectral grids |
| Evaluate `sigma .* gas_column` for each atmospheric layer | `optical_depth` returns wavelength × layer vertical optical depths |
| Sum the weighted layer depths and form `solar .* exp(-air_mass .* tau)` | The fine-grid kernel evaluates the solar and telluric spectra on their own rest-frame grids and adds the selected emission terms |
| Multiply an instrument-response matrix by the fine-grid spectrum | The window design applies the measured or supplied instrument line shape to each radiance basis column |
| Differentiate the detector model, then update the fitted parameters | The Jacobian propagates the fine-grid derivatives through the detector and fit-space transformation, and the optimal-estimation solver updates the state |

A Julia `Window` or `State` is a typed specification of a physical choice. Multiple methods can share a function name and select a formula from the types of its arguments. For example, the emission transmission for `SurfaceSIF()` depends on the viewing optical depth, while `ApparentSIF()` has unit transmission. Both enter the same forward kernel. The [source map](../source-map.md) shows where to follow each step.
