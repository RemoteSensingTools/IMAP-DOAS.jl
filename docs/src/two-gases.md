# Separate two overlapping gases

If two gases absorb at nearly the same wavelength, an increase in one can compensate for a decrease in the other. How much can the spectrum tell us about each gas?

## Fit a synthetic blend

After [installation](index.md), run this from the checkout root.

```sh
julia --project=. examples/spectroscopy/two_gases.jl
```

The [script](../../examples/spectroscopy/two_gases.jl) creates two illustrative optical-depth spectra. Both absorb near 1600 nm, and each has a weaker, separate feature. These invented lines isolate the effect of overlap. The script applies the detector response, adds a reproducible sinusoidal perturbation and fits both multipliers with a constant continuum. Each gas has an independent prior of 1.00 ± 0.20.

| Gas | Injected multiplier | Fit ± posterior 1σ |
|---|---:|---:|
| CO₂ | 1.080 | 1.07548 ± 0.03492 |
| CH₄ | 0.930 | 0.93514 ± 0.04052 |

Both truth values lie within one posterior standard deviation. The reduced χ² is about 1.032. The perturbation has a prescribed pattern, so this agreement alone says little about real noise statistics.

![Negative off-diagonal covariance and gas averaging kernel with diagonal values 0.970 and 0.959](assets/two-gases.png)

## Read the two matrices

The **posterior covariance** describes uncertainty in the fitted multipliers. The diagonal contains variances. Dividing the off-diagonal value by the product of the two standard deviations gives **−0.824**. The spectrum permits a trade-off between the gases even though the priors were independent.

The **averaging kernel** describes sensitivity to the true multipliers. Rows are retrieved gases and columns are perturbed gases. Near this solution, increasing true CO₂ by 0.01 changes retrieved CO₂ by about 0.0097 and retrieved CH₄ by about 0.00029. The trace of the gas block gives **1.929 degrees of freedom for signal**, excluding the continuum.

For a sensitivity experiment, set the amplitudes of the two isolated features at 1599.55 and 1600.48 nm to zero in a copy of the script. Rerun it. The correlation becomes more negative (−0.915), and the kernel trace falls to 1.854. The reduced χ² barely changes, even though the gas abundances are harder to separate. See the [retrieval equations](retrieval.md) for the definitions.
