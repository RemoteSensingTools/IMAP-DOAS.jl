# Estimate fluorescence from OCO-2

Sunlight reflected from the Earth carries narrow solar absorption lines. Fluorescence adds light inside those lines. A line that appears shallower than the reflected solar spectrum predicts can therefore constrain the amount of added light.

## Fit five measured spectra

After [installation](index.md), run the bundled OCO-2 sample from the checkout root. If you have already generated the file, run only the second command to compare each fit with the stored reference.

```sh
julia --project=. bin/imap-doas run examples/oco2/run.toml
julia --project=. examples/oco2/compare_golden.jl --analytic examples/oco2/result_cpu.nc
```

The [sample](../../examples/oco2/README.md) covers five frames of footprint 4 on 15 July 2025. Start with frame 5305, the first row of `examples/oco2/result_cpu.nc`. In the `w758` window the [recipe](../../examples/oco2/recipe.toml) fits flat apparent solar-induced fluorescence (SIF), continuum, water vapour absorption and wavelength shift.

![OCO-2 observation and fit for frame 5305 with residuals on a separate scale](assets/w758.png)

The 51 active channels give a reduced χ² of **0.964**. Check the residual for coherent structure near deep lines. For example, a wavelength shift can leave opposite signs on either side of a line. A good χ² alone cannot rule out bias.

## Convert the fitted amplitude

Start `julia --project=.` at the checkout root. This example uses the first window and sounding in Julia array order. The [product guide](products.md#Reading) gives the equivalent Python code and reads all five soundings.

```julia
using IMAPDOAS
rio = IMAPDOAS.RetrievalIO
file = "examples/oco2/result_cpu.nc"
@assert rio.read_attributes(rio.CDF5(), file)["product_qa"] == "passed"
first_value(name) = first(rio.read_variable(rio.CDF5(), file, "w758__" * name))
@assert first_value("sif_usable") == 1
scale = first_value("continuum_radiance_scale") * first_value("sif_to_mw_m2_sr_nm_per_photon_radiance")
@show first_value("sif_amplitude") * scale
@show first_value("sif_sigma") * scale
```

The fitted amplitude of 0.01755 in normalized radiance units gives **0.914 ± 0.202 mW m⁻² sr⁻¹ nm⁻¹** at the recipe's 757 nm reference. That number is a label: the window covers 758.29–759.17 nm, so the value is the SIF near 758.7 nm. The conversion restores the photon radiance scale and multiplies by the photon energy. OCO measures one linear polarization. Assuming unpolarized emission, the corresponding total intensity is 1.83 ± 0.40 in the same units.

This is **apparent SIF** at the instrument. The uncertainty is formal. The example leaves zero-level biases and Raman filling uncorrected. Read [known limits and biases](limits.md) before you interpret SIF or compare it with another product. See [validation against measured spectra](../oco-sif-validation.md) before interpreting spatial patterns, and the [native reader](../../examples/oco2/native/README.md) to process an orbit.
