# Retrieval model

IMAP-DOAS fits gas absorption and solar-induced fluorescence (SIF) to detector radiances. A spectral window defines the wavelengths, the light path and the parameters to retrieve. Two windows can constrain the same gas profile while each fits its own continuum and SIF amplitude.

## From optical depth to detector radiance

For a reflected-sunlight window with a continuum evaluated before the instrument line shape (ILS), the modeled radiance in detector channel ``i`` is

```math
y_i = R_i\!\left[
    P(\lambda_t)\,S(\lambda_s)\,\exp[-(m_s+m_v)\tau(\lambda_t)]
    + F_{\rm ref}\,f(\lambda_t)\,T_{\rm em}(\lambda_t)
\right].
```

Here ``R_i`` integrates over the channel's ILS. The solar spectrum ``S`` is evaluated in the solar wavelength frame and the gas optical depth ``\tau`` in the terrestrial frame. For each layer and gas, its vertical molecular column (molecules cm⁻²) times its absorption cross section (cm² molecule⁻¹) gives a dimensionless optical depth. The incident and viewing air masses are ``m_s`` and ``m_v``. This transport model follows direct, non-scattering paths. For a direct-sun spectrum prepared with layer-specific slant columns, set the incident air mass to one so those path lengths enter the calculation once.

The emission template ``f`` is normalized to one at `reference_nm`. With `emission = "apparent"`, the amplitude is defined at the sensor and ``T_{\rm em}=1``. With `"surface"`, emitted photons traverse the viewing path and ``T_{\rm em}=\exp(-m_v\tau)``. The fitted amplitude is signed and uses the scene's radiance units. A direct solar measurement uses `path = "direct_sun"`, zero viewing air mass and `emission = "none"`.

With `effective_oxygen_path_pressure`, reflected sunlight uses the fitted
pressure on both legs. Surface SIF and surface potassium emission use
the full physical Met column on the viewing leg at every fitted pressure.
This is a gas-only attenuation model. Propagation through a real cloud or
smoke plume requires a separate transport model.

## Selecting parameters

In science TOML, specify each window under `[windows.<name>]`, with vacuum bounds in `range_nm` or `range_cm1`. List fitted state names in `states` and unfitted absorbers in `fixed_gases`. Reusing a state name connects the windows in a joint fit.

| Recipe choice | Physical meaning |
|---|---|
| `scale`, `log_scale` | Multiply a gas prior profile by the state value or its exponential. Unity scale corresponds to zero log scale. Optional `pressure_hpa = [lo, hi]` selects layers with `lo < p ≤ hi`. |
| `shift` | Add a residual calibration shift, in pm, to the detector wavelength before the Doppler transformations. |
| `wavelength_calibration` | Add a detector wavelength correction for one positive monomial `order`. Each coefficient is in pm. |
| `solar_stretch` | Scale absolute vacuum wavelengths for the solar spectrum by a dimensionless factor. |
| `residual_solar_velocity` | Fit an additional solar line-of-sight recession in m/s. |
| `reflector_pressure` | Set the reflecting boundary in hPa. Integrate the fixed gas profiles from the top of the atmosphere through the partial layer at that pressure. |
| `continuum_degree`, `continuum` | Fit a Legendre polynomial per window. `"pre_ils"` applies it to the fine-grid solar beam. `"post_ils"` multiplies the convolved beam at detector wavelengths. |

The [prior guide](priors.md) shows how to select a Gaussian center and standard deviation in each state's fitted coordinates. At each trial of the nonlinear states, the solver fits the continuum and any additive SIF coefficients by weighted linear least squares. The likelihood uses radiance residuals and the supplied channel variances. A gas `log_scale` changes the gas parameterization while retaining the radiance likelihood.

### Detector calibration and Doppler

For nominal vacuum wavelength ``\lambda_0`` in nm, let ``\lambda_m`` be the midpoint of the recipe's wavelength interval and ``h`` its half-width. Set ``x=(\lambda_0-\lambda_m)/h``. The calibrated wavelength is

```math
\lambda_c = \lambda_0 + 10^{-3}\left(c_0 + \sum_{n\ge 1} c_n x^n\right).
```

Use `Shift()` for ``c_0`` and `WavelengthCalibration(n)` for ``c_n``. Order 1 is a squeeze about the window midpoint. Its coefficient gives the additive correction at the upper nominal edge. Specify finite bounds for each term and at most one state per order in a window. The midpoint and half-width follow the nominal recipe interval, so pixel masks and the SIF reporting wavelength leave the calibration unchanged. Preparation checks that all permitted coefficients keep the calibrated wavelength increasing over the full fine grid, including ILS wings, and pads the varying spectra over the allowed corrections. The detector IDs, nominal sample grid and ILS quadrature remain fixed.

The terrestrial lookup uses ``\lambda_t=\lambda_c/D_t``. The solar lookup uses ``\lambda_s=s\lambda_c/(D_tD_s)`` with independently supplied physical Doppler factors. Spacecraft motion toward the target gives ``D_t=1-v_{\rm sc}/c``, and Sun–target recession gives ``D_s=1+v_{\rm sun}/c``. The fitted `SolarStretch()` coordinate ``s`` acts only on the solar lookup. Its neutral value is 1. A value greater than 1 moves a solar feature toward shorter modeled detector wavelengths.

`ResidualSolarVelocity()` uses an alternative coordinate for the same solar-only correction. Positive fitted velocity ``v`` moves solar features toward longer modeled detector wavelengths. The solar rest query is ``\lambda_c/(D_tD_s(1+v/c))``. Both supplied physical Doppler factors and the terrestrial wavelength calculation stay fixed during a velocity-only perturbation. The fitted state and its prior and posterior standard deviations use m/s. Carrying the small correction around zero preserves its resolution in Float32.

To compare with a historical multiplier, use ``s=c/(c+v)`` and ``v=c(1-s)/s``. The derivative ``ds/dv=-c/(c+v)^2`` transforms the velocity variance and its covariance with other states. A Gaussian prior in one coordinate is locally Gaussian in the other. Include at most one solar-only correction in a window.

## Interpreting a fit

Read the fit's `status` and detector `mask` before interpreting its state. `residual` is measured minus modeled radiance. `chi2` is the sum of squared, noise-normalized residuals divided by the number of retained channels minus the trace of the averaging kernel. Inspect residual structure at gas and solar lines as well as this scalar statistic.

`names` gives the order of the state vector, posterior covariance and averaging kernel. The covariance includes correlations between gas, continuum and SIF. The averaging kernel measures the local sensitivity of the retrieved state to the true state. Gas column diagnostics weight the retrieved layer mole fractions by dry-air column and propagate the state covariance to the dry mole fraction. Native OCO fits store `radiance_scale_photons` per window. Multiply a normalized SIF amplitude by that scale to recover photon radiance.

## Historical OCO 757 nm fit

The archived log-radiance model predicts `P(d) + log(t + f)` on the detector. Here `t` is the unit-continuum solar transmission propagated through the atmosphere and convolved with the measured ILS. The signed relative offset `f` has prior 0 ± 1. The quadratic detector polynomial has basis `1, d, d²/1000`, with `d` the one-based detector ID minus the upper-middle selected ID. Removing a bad measurement leaves that origin fixed. On the historical pixels 30–92 the origin is 61.

Select `fit_space = "log_radiance"`, `continuum = "post_ils"`, `emission = "apparent"` and a `relative_sif` state. Prepared solar spectra for this model must supply dimensionless transmission on the same scale as `f`. The likelihood uses natural logs of positive measured radiance with fixed standard deviation σ/y. The solver projects out the continuum at each trial and fits the nonlinear offset, gas and wavelength states jointly. A safeguarded step can backtrack if `t + f` becomes nonpositive on a retained channel. Existing recipes default to radiance.

The absolute SIF amplitude is `exp(P₀) f` in scene radiance units. Its posterior uncertainty includes continuum–offset covariance. The output also gives the archived uncertainty convention `sigma_legacy = exp(P₀) sigma_f`. At a gas-state bound these local uncertainties do not account for posterior truncation. See the staged recipe, run command and B11.2 comparison in `examples/oco2/legacy/README.md`.

## Validation coverage

Two synthetic experiments test convergence on CPU and CUDA. In the 758 nm case, analytic solar and H₂O lines, a finite instrument response and a known SIF offset define the spectrum independently of the retrieval. The noiseless case checks absolute recovery from a displaced start. A second spectrum adds deterministic detector noise and checks parameter errors against the fitted covariance. In the direct-sun CO₂ case, two line widths separate two pressure groups. Removing one group’s absorption returns its scale to the prior, with its original uncertainty and zero averaging-kernel response. Removing its prior as well must produce a rank-deficient fit. The [repository guide](repository.md) gives the command for both experiments.

The bundled OCO-2 golden replay checks raw apparent SIF on five soundings in two windows. The [expanded validation](oco-sif-validation.md) compares 117 additional soundings against mechanistic and operational fits, and tests the fire and ocean classifications on real spectra. The MethaneSAT cases compare gas columns and averaging kernels with an independent retrieval at two aerosol loadings. In the higher-aerosol case, reduced χ² was 0.999 while the retrieved methane column average differed from averaging-kernel-smoothed truth by 21.5 ppb. The Park Falls example tests direct-sun CO₂ on a measured FTS spectrum. These comparisons address spectral fitting. Mission-product corrections and scattering require separate validation.

## Potassium emission in the 770 nm SIF window

The optional `[windows.w770.potassium]` table adds a unit-area Voigt source at 770.108 nm in vacuum. It follows the terrestrial Doppler shift. A surface line passes through the viewing leg of the atmosphere before the instrument convolves and samples the radiance. Set `plane = "apparent"` for a line specified at the sensor.

The detection recipe fits each trial width with a separate flat broadband term, the reflected continuum and the window's gas and shift states. A candidate needs positive area at or above the configured area-to-uncertainty threshold and enough independently usable detector channels in the convolved core. A SpikeEOF crossing in a template's core disqualifies that template. Taking the best of several widths makes this score a screening statistic. Its false-alarm rate needs independent calibration.

A candidate suppresses broadband SIF in every requested window. The final line fit jointly estimates signed integrated area and intrinsic Lorentz HWHM with the Gaussian HWHM fixed. The total intrinsic Voigt FWHM comes from solving for half height before instrument convolution. Report it with its propagated posterior uncertainty, area–width covariance, reduced χ² and bound flag. It describes the effective emitting profile within the footprint. Inferring gas temperature requires an independent constraint on broadening and radiative transfer. The Washington measurement has independently corroborating imagery. [OCO-2 fire measurements](https://doi.org/10.1016/j.rse.2026.115542)

A core-spike ambiguity keeps the ordinary weighted fit available and marks
its SIF products unusable. The catalog flag is independent of screening.
A catalogued fire can receive a line fit even when the area or width is
poorly constrained. With a detection policy, a usable width also requires
the final signed area divided by its posterior error to reach the recipe's
screening threshold.
