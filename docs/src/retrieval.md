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

Here ``R_i`` integrates over the channel's ILS. The solar spectrum ``S`` is evaluated in the solar wavelength frame and the gas optical depth ``\tau`` in the telluric (Earth atmosphere) frame. For each layer and gas, its vertical molecular column (molecules cm⁻²) times its absorption cross section (cm² molecule⁻¹) gives a dimensionless optical depth. The incident and viewing air masses are ``m_s`` and ``m_v``. This transport model follows direct, non-scattering paths; [known limits](limits.md) gives the resulting biases. For a direct-sun spectrum prepared with layer-specific slant columns, set the incident air mass to one so those path lengths enter the calculation once.

The emission template ``f`` is normalized to one at `reference_nm`. With `emission = "apparent"`, the amplitude is defined at the sensor and ``T_{\rm em}=1``. With `"surface"`, emitted photons traverse the viewing path and ``T_{\rm em}=\exp(-m_v\tau)``. The fitted amplitude is signed and uses the scene's radiance units. A direct solar measurement uses `path = "direct_sun"`, zero viewing air mass and `emission = "none"`.

With a reflecting pressure, each gas contributes its optical depth from
the top of the atmosphere through the fraction of the last layer above that
boundary. Reflected sunlight uses this column on both legs. The
`effective_oxygen_path_pressure` policy allows pressures higher than the
Met surface pressure by adding optical depth from a dry O₂ slab. Fixed H₂O
contributes only in the physical layers. Under this policy, surface SIF and
surface potassium emission use the full physical Met column on the viewing
leg at every fitted pressure. This is a gas-only attenuation model.
Propagation through a real cloud or smoke plume requires a separate
transport model.

## Selecting parameters

In science TOML, specify each window under `[windows.<name>]`, with vacuum bounds in `range_nm` or `range_cm1`. List fitted state names in `states` and unfitted absorbers in `fixed_gases`. Reusing a state name connects the windows in a joint fit.

| Recipe choice | Physical meaning |
|---|---|
| `scale`, `log_scale` | Multiply a gas prior profile by the state value or its exponential. Unity scale corresponds to zero log scale. Optional `pressure_hpa = [lo, hi]` selects layers with `lo < p ≤ hi`. |
| `shift` | Add a residual calibration shift, in pm, to the detector wavelength before the Doppler transformations. |
| `wavelength_calibration` | Add a detector wavelength correction for one positive monomial `order`. Each coefficient is in pm. |
| `solar_stretch` | Scale absolute vacuum wavelengths for the solar spectrum by a dimensionless factor. |
| `residual_solar_velocity` | Fit an additional solar line-of-sight recession in m/s. |
| `residual_atmospheric_velocity` | Fit an additional line-of-sight recession of the absorbing atmosphere in m/s; only the gas lines move. |
| `reflector_pressure` | Set the reflecting boundary in hPa. Integrate the fixed gas profiles from the top of the atmosphere through the partial layer at that pressure. |
| `effective_oxygen_path_pressure` | Fit the same reflecting boundary with an optional dry O₂ path extension past the Met surface. |
| `continuum_degree`, `continuum` | Fit a Legendre polynomial per window. `"pre_ils"` applies it to the fine-grid solar beam. `"post_ils"` multiplies the convolved beam at detector wavelengths. |

The [prior guide](priors.md) shows how to select a Gaussian center and standard deviation in each state's fitted coordinates. At each trial of the nonlinear states, the solver fits the continuum and any additive SIF coefficients by weighted linear least squares. The likelihood uses radiance residuals and the supplied channel variances. A gas `log_scale` changes the gas parameterization while retaining the radiance likelihood.

### Detector calibration and Doppler

For nominal vacuum wavelength ``\lambda_0`` in nm, let ``\lambda_m`` be the midpoint of the recipe's wavelength interval and ``h`` its half-width. Set ``x=(\lambda_0-\lambda_m)/h``. The calibrated wavelength is

```math
\lambda_c = \lambda_0 + 10^{-3}\left(c_0 + \sum_{n\ge 1} c_n x^n\right).
```

Use `Shift()` for ``c_0`` and `WavelengthCalibration(n)` for ``c_n``. Order 1 is a squeeze about the window midpoint. Its coefficient gives the additive correction at the upper nominal edge. Specify finite bounds for each term and at most one state per order in a window. The midpoint and half-width follow the nominal recipe interval, so pixel masks and the SIF reporting wavelength leave the calibration unchanged. Preparation checks that all permitted coefficients keep the calibrated wavelength increasing over the full fine grid, including ILS wings, and pads the varying spectra over the allowed corrections. The detector IDs, nominal sample grid and ILS quadrature remain fixed.

The telluric lookup uses ``\lambda_t=\lambda_c/D_t``. The solar lookup uses ``\lambda_s=s\lambda_c/(D_tD_s)`` with independently supplied physical Doppler factors. Spacecraft motion toward the target gives ``D_t=1-v_{\rm sc}/c``, and Sun–target recession gives ``D_s=1+v_{\rm sun}/c``. The fitted `SolarStretch()` coordinate ``s`` acts only on the solar lookup. Its neutral value is 1. A value greater than 1 moves a solar feature toward shorter modeled detector wavelengths.

`ResidualSolarVelocity()` uses an alternative coordinate for the same solar-only correction. Positive fitted velocity ``v`` moves solar features toward longer modeled detector wavelengths. The solar rest query is ``\lambda_c/(D_tD_s(1+v/c))``. Both supplied physical Doppler factors and the telluric wavelength calculation stay fixed during a velocity-only perturbation. The fitted state and its prior and posterior standard deviations use m/s. Carrying the small correction around zero preserves its resolution in Float32.

To compare with a historical multiplier, use ``s=c/(c+v)`` and ``v=c(1-s)/s``. The derivative ``ds/dv=-c/(c+v)^2`` transforms the velocity variance and its covariance with other states. A Gaussian prior in one coordinate is locally Gaussian in the other. Include at most one solar-only correction in a window.

`ResidualAtmosphericVelocity()` (`residual_atmospheric_velocity`) fits an effective velocity ``v_a`` in m/s of the absorbing air relative to the surface, the target frame of ``D_t``, signed like ``D_s``: a positive ``v_a`` redshifts the gas lines seen by the instrument. The gas optical depths are sampled at

```math
\lambda_a = \frac{\lambda_t}{1+v_a/c} = \lambda_t\,(1+\delta), \qquad \delta = -\frac{v_a}{c+v_a},
```

so a gas line of rest wavelength ``\lambda_0`` is observed at ``D_t(1+v_a/c)\lambda_0``: positive ``v_a`` moves gas lines toward longer modeled detector wavelengths by ``\lambda v_a/c``, 0.025 pm for 10 m/s at 757 nm. The solar lookup, the SIF shape, the K I line and a pre-ILS continuum are unaffected by ``v_a``. The radiance kernel adds ``\delta\,\lambda_t`` (absolute ``\lambda_t``) to the telluric wavelength centred on the window, instead of multiplying the absolute wavelength: in Float32 the spacing of absolute wavelengths near 760 nm, 6 × 10⁻⁵ nm, is 24 times the 2.5 × 10⁻⁶ nm that 1 m/s moves a line, while ``\delta`` (−3.3 × 10⁻⁸ for 10 m/s) and the centred wavelength keep their relative precision. The analytic Jacobian follows the optical depth through Beer–Lambert, ``\partial\tau/\partial v_a = \tau'(\lambda_a)\,\lambda_t\,\delta'(v_a)`` with ``\delta'=-c/(c+v_a)^2``, on the reflected path and, for surface emission, on the viewing path. One velocity serves both paths, although emitted light crosses only the viewing leg; at the sizes considered here the difference is far below the noise. The shift is applied where the optical depth is sampled, after the layer sums, so host and device layer optics (including device-deferred layer sums) need no change. The default prior is N(0, 10 m/s), from `src/parameters/atmospheric_velocity.toml`. A window with the state needs a fixed or fitted gas.

In velocity units the state is the displacement of the gas lines relative to the solar lines and the detector, whatever its cause; a fitted value is not a wind measurement. Three causes contribute. *Wind:* along a reflected path the absorbing air moves with the wind ``\mathbf u`` relative to the surface. On the incident leg a gas line appears redshifted at the surface when the air moves toward the Sun, ``u_{\rm sun}=\mathbf u\cdot\hat s`` with ``\hat s`` the unit vector to the Sun; on the viewing leg when it moves away from the instrument, ``u_{\rm view}=-\mathbf u\cdot\hat o`` with ``\hat o`` the unit vector to the instrument. To first order in the optical depth one velocity represents their air-mass-weighted mean, ``(m_{\rm sun}u_{\rm sun}+m_{\rm view}u_{\rm view})/(m_{\rm sun}+m_{\rm view})``, weighted further by the absorber's vertical distribution: a few m/s for typical winds at moderate zenith angles (a 10 m/s horizontal wind toward the Sun at 30° solar zenith and nadir view gives about 2.7 m/s), and in glint geometry, where both legs lie near the principal plane and add, about ``u_h\sin\theta``, 6–15 m/s for mass-weighted winds of 10–20 m/s at zenith angles of 40–60°. *Absorption tables:* errors of line positions and of air-pressure shifts move the gas lines. O₂ A-band pressure shifts are of order −0.008 cm⁻¹ atm⁻¹, about 190 m/s per atmosphere at 13 000 cm⁻¹, and H₂O shifts near 757 nm reach about twice that with larger uncertainties; a few-percent error of the column-weighted shift is a few m/s, more for H₂O, and grows with surface pressure. Since pressure shifts differ from line to line, one velocity takes their line-weighted mean. *Solar reference:* without a fitted solar velocity, errors of the solar line positions appear with the opposite sign. Anything that moves all lines together does not belong to this state: an error of the supplied spacecraft-to-target velocity enters ``D_t`` and with it both the gas and the solar lookups, and like a wavelength-calibration drift or an ILS centroid error it is a detector `shift` to 0.1 % across the window.

**Identifiability.** A detector `shift` moves the solar and gas lines together, `residual_solar_velocity` only the solar lines and `residual_atmospheric_velocity` only the gas lines. The velocity displacement ``\lambda v/c`` is linear in ``\lambda``, so across a window of about 1 nm the three differ only by a linear stretch of 0.1 %: a shift of ``10^3\lambda\,\Delta v/c`` pm (``\lambda`` in nm) together with ``-\Delta v`` in both velocities, 1 pm against −390 m/s at 770 nm, leaves the spectrum unchanged up to that stretch. With a first-order `wavelength_calibration` term the three are exactly degenerate; without one they are indistinguishable in practice. The atmospheric velocity is distinguishable from a shift alone when enough solar lines anchor the detector registration, and from a solar velocity alone, but not from both: the data fix the solar and the gas line positions, and the priors split the remaining direction. In one run of the synthetic 770 nm window of the tests (noise 10⁻³ of the continuum), the velocity with a shift had a posterior σ of 20–22 m/s and a correlation of 0.64–0.67 with the shift, with a solar velocity 15–16 m/s and a correlation below 0.06; with both and velocity priors of 1000 m/s its posterior σ was 707 m/s, the prior's ``1/\sqrt 2``, with correlations above 0.999. The tests assert the weaker bounds.

On OCO-2 orbit 58704a (`examples/oco2/native/modern_sif_atmospheric_velocity_recipe.toml`, the modern SIF recipe with the state in both SIF windows, measured while its 757 nm window still fitted an O₂ scale) a single sounding hardly constrains the velocity. From the data alone (posterior minus prior precision), with the solar velocity held fixed, its σ is 84 m/s in the 771 nm window (5–95 %: 41–461 m/s; correlation 0.55 with the shift) and about 7000 m/s in the 757 nm window, which has few gas lines; with the shift and the solar velocity both free the data leave it undetermined. With the 10 m/s prior its posterior σ is the prior's (median 9.93 m/s at 771 nm, 10.00 m/s at 757 nm), the retrieved velocity is −0.14 ± 1.0 m/s (median ± robust standard deviation) at 771 nm and below 0.1 m/s at 757 nm, and it mirrors the solar velocity of the recipe without it (correlation −0.9999). SIF changes by less than 0.005 of its σ and χ² by less than 0.5 %. In these windows the state adds no information; the solar–telluric line displacement it would measure is already carried by the solar velocity, whose posterior σ is also the prior's. Because both velocities are held near zero by their priors rather than by the data, the fit gives each about the solar velocity of the recipe without it, with opposite signs (regression slopes 0.97 and −0.97 at 771 nm, 1.00 and −0.99 at 757 nm): the displacement ``v_s-v_a`` is about twice the former solar velocity, and the variant's solar velocity is no longer a solar velocity alone. With a data σ of 84 m/s, a 10 m/s prior keeps about 1.4 % (``\sigma^2/(\sigma^2+\sigma_d^2)``) of a true displacement. To use the state as a diagnostic, fit it with the shift in place of the solar velocity, with a prior of 100 m/s or wider.

## Interpreting a fit

Read the fit's `status` and detector `mask` before interpreting its state. The batched solver accepts a trial whose cost is at most the lowest cost of the fit so far plus an allowance of `max(10⁻⁶, 128 ε)` relative to `max(1, χ²)`, the cost's floating-point resolution in Float32. It converges when the projected gradient is stationary at active bounds and the Newton decrement of the iteration's joint solve satisfies `d² ≤ tol·s`, with `tol` the solver tolerance and `s` the number of all states, linear and nonlinear. The decrement is `d² = Σ_{j=p+1}^{s} (Qᵀr̃)_j²`, the nonlinear block only: `Q` is the orthonormal factor of the joint whitened Jacobian with the `p` linear states first and `r̃` the whitened residual and prior misfit, so `d²` is the squared length of the remaining bound-projected Gauss–Newton step of the nonlinear state in posterior units. The linear block `j = 1:p` is left out because at the conditional linear coefficients it holds only the rounding of their solve, which no iteration changes; in Float32 that rounding alone can exceed the threshold at the optimum. Batched fits record `newton_decrement`, `√d²` of this nonlinear block at the returned state: the remaining step in posterior standard deviations (NaN from the dense per-sounding solver). They also record `stop_criterion`, how a converged fit ended: `step_tolerance` (the last accepted trial did not raise the cost beyond the cost tolerance), `cost_resolution` (it was accepted only within the resolution allowance), `stationary_without_descent` (no trial moved the state, because every trial raised the cost by more than the allowance relative to `max(1, χ²)` or an accepted trial rounded back onto the state, but the state is stationary with a decrement below the tolerance; typical of Float32 fits at their optimum), or `exact_linear` (no nonlinear states). Fits that did not converge record `none` and return their lowest-cost state. The dense per-sounding solver records `step_tolerance` for converged fits.

`stop_criterion` is a solver diagnostic, not a quality flag. All converged classes are equally converged: on orbit 58704a the device fits of each class agree with CPU Float64 fits of the same soundings to a Mahalanobis distance of at most 0.012 (99th percentile; at most 0.018) with the analytic Jacobian, and the device `no_descent` fits to at most 0.035 in the SIF windows. The labels are not repeatable between device runs: rounding in the sparse device products changes which allowance the last trial needed, and a pure repeat of the same products changed the criterion of 489 of 985 wider-SIF, 952 of 1982 pair and 83 of 247 CO₂ fits converged in both runs, and the status of 14, 12 and 3 fits, with states within 0.008 σ. Screen on `accepted` (see [Fit acceptance](#Fit-acceptance)), `chi2` and the state, not on `stop_criterion`. A `no_descent` fit with a small `newton_decrement` stopped at its optimum within the cost's evaluation noise; a large one flags a remaining step (one CO₂ device fit stopped 0.12 σ from the CPU state with `newton_decrement` 0.125). With linear interpolation the model has kinks at the grid nodes, where the decrement need not shrink. A fit there cannot lower its lowest cost and ends `no_descent` at that state: on CPU Float64, 15 of 1,994 pair fits with the analytic Jacobian (43 with finite differences) and 2 of 256 CO₂ fits, within 0.035 σ of the state that an uphill walk within the allowance used to reach (0.20 σ for one finite-difference CO₂ fit), with `newton_decrement` up to 0.05 (0.21 for that fit). Catmull–Rom interpolation has no such kinks. The cost noise of a Float32 fit comes from rounding jitter of the forward model, about `2 ε_model SNR √n` relative for `n` channels at signal-to-noise ratio SNR, not from summing the cost; at high SNR it can exceed the resolution allowance, so the decrement, not the cost, certifies convergence. `residual` is measured minus modeled radiance. `chi2` is the sum of squared, noise-normalized residuals divided by the number of retained channels minus the trace of the averaging kernel. Inspect residual structure at gas and solar lines as well as this scalar statistic.

## Fit acceptance

Downstream products use only accepted fits: SIF and potassium-width usability, the potassium detection significance, the walking shift prior, the previous-footprint first guess, column ratios and the IDP cloud screen, and the common RMS of a model comparison. One predicate, `accepted_fit(policy, status, newton_decrement, reduced_chi2)`, decides for all of them from the solver's typed status and the fit's reduced χ²; the status label itself is not consulted. The recipe selects the policy with `solver.acceptance`:

- `"decrement_bounded"` (default, [`DecrementBounded`](@ref)) accepts converged fits and `no_descent` fits whose `newton_decrement` is at most `solver.acceptance_decrement_bound` posterior standard deviations (default 0.05).
- `"converged_only"` ([`ConvergedOnly`](@ref)) accepts converged fits only.

Either policy also requires the fit's reduced χ² (`chi2`) to be at most `solver.acceptance_reduced_chi2_ceiling` ([`ReducedChi2Ceiling`](@ref), default 10; `inf` disables it). Under a finite ceiling, a fit without a finite `chi2` is rejected. Fixed-width potassium screen trials compute no residual, so only the status and decrement decide for them. The ceiling screens out gross model failures. It is not a quality filter and does not replace inspecting the residual structure. A requested SIF window whose converged fit the ceiling rejects reports `not_accepted` in its `<group>__sif_reason` entry. Other rejected fits report their solver status.

Fits that reach the iteration limit or fail are never accepted. Each fit records the decision as `accepted` (one byte), next to `status`, and the product attributes `fit_acceptance`, `fit_acceptance_decrement_bound` and `fit_acceptance_reduced_chi2_ceiling` record the policy. A column ratio records `numerator_accepted` and `denominator_accepted`.

**The reduced-χ² ceiling.** On the CUDA Float32 run of the capped 771 nm recipe over orbit 58704a, 52,577 of 53,086 fits converged. Their reduced χ² has a median of 0.93 and a 99.8th percentile of 1.94, and only 18 fits lie between 2 and 5. Above 5 lies a sparse tail reaching 646, which includes dark-ocean scenes where the O₂ scale stopped at its lower bound. The default ceiling of 10 sits five times above that bulk and above the broader bulk of the heritage 757 nm window (99th percentile 5.8). Applied to the stored χ² of accepted fits, it removes:

| Recipe, orbit 58704a selection | CPU Float64 | CUDA Float32 |
|---|---|---|
| Capped 771 nm, full orbit | — | 68 of 53,080 |
| Capped 771 nm, 999 soundings | 2 of 999 | 2 of 999 |
| Heritage 757 nm, 997 soundings | 8 of 997 | 8 of 997 |
| Heritage 771 nm, 997 soundings | 1 of 997 | 1 of 997 |
| Weak CO₂ band, 128 soundings | 23 of 128 | 23 of 128 |
| Strong CO₂ band, 128 soundings | 23 of 128 | 23 of 127 |

In the CO₂ bands the converged reduced χ² is itself higher (median 3–4, 90th percentile 14–16), so the default removes about 18 % of their fits. A CO₂ recipe should set its own ceiling: 50 would remove 6 strong-band fits (reduced χ² up to 456) and no weak-band fits. The bundled recipes do so. `examples/oco2/native/recipe.toml` sets 50. `examples/oco2/legacy/four_window_recipe.toml` sets `inf`, because the v42_4 IDP post-processing it replicates has no χ² cut and its column ratios mark a rejected operand as `fit_failed`. The ceiling applies to the whole recipe. A recipe that combines a SIF window with CO₂ bands therefore screens the SIF window at the CO₂ ceiling. Because the systematic part of χ² − 1 grows with the square of the signal-to-noise ratio, a ceiling removes bright scenes first. Check the removed fraction against the continuum level before you use a screened sample as a zero-SIF reference. In windows with a walking prior, a rejected fit also no longer seeds the next sounding's prior, so a rerun can differ slightly from these counts.

**Bound flags.** Each fit records `nonlinear_at_bound`, one UInt8 per nonlinear state (`<group>__nonlinear_at_bound` over `<group>__nonlinear_states` in the product): 0 interior, 1 at the lower bound, 2 at the upper bound, 3 undefined (non-finite state of a failed fit). A state within 2.5 % of its finite interval's width of an end counts as at that bound (`nonlinear_at_bound_margin_fraction`), the margin within which a fit seeds neither a walking prior nor a carried first guess. On a half-infinite interval, only the finite end itself counts. The margin is geometric: it does not depend on the posterior σ. Read the flag as “the walking prior treats this state as bound”, and use `posterior_sigma` to judge whether a bound truncates the covariance. The global attribute `nonlinear_at_bound_meanings` repeats the code table. At a bound the posterior covariance is the local, untruncated one.

A `no_descent` fit stops because no trial lowers its cost beyond the cost's evaluation noise. Its `newton_decrement` is the remaining Gauss–Newton step, so it bounds the distance to the optimum: on orbit 58704a the Mahalanobis distance between each device `no_descent` fit and the CPU Float64 fit of the same sounding matched its decrement (0.045 for a decrement of 0.045, 0.136 for 0.136). The default bound of 0.05σ is small against the posterior uncertainty and close to the Float32 rounding of converged fits (Mahalanobis distance up to 0.014). The stopping rule leaves a remaining step of at most √(tol·s) posterior σ: 0.025–0.032σ at the default tolerance of 10⁻⁴ (also that of the operational `examples/oco2/recipe.toml`) with 6 to 10 states, and 0.008–0.010σ at the 10⁻⁵ of the legacy recipes. Two converged fits of one sounding can stop on opposite sides of the optimum, so they agree only to twice that, 2√(tol·s); the first-guess tests use this as their tolerance. Unlike the stopping rule, the acceptance bound does not change with the number of states `s`.

What acceptance guarantees: every derived quantity of an accepted fit (a state, a column, a SIF amplitude, any linear combination of the states) lies within `newton_decrement` times its own posterior σ of the optimum, to first order, because the decrement is the Mahalanobis length of the remaining step. `no_descent` states are therefore not reproducible from run to run beyond that level: a different processing history (batching, first guess, checkpoint restart) can move them by up to their decrement. Use `acceptance = "converged_only"` for reproducibility studies.

| Orbit 58704a, Catmull–Rom, analytic | Fits | Converged | `no_descent` | Accepted, 0.05σ | Accepted, converged only |
|---|---|---|---|---|---|
| Capped 771–772 nm window, 1024 slots, CPU Float64 | 999 | 999 | 0 | 999 | 999 |
| Capped 771–772 nm window, 1024 slots, CUDA Float32 | 999 | 989 | 10 | 999 | 989 |
| Heritage 757 and 771 nm windows, 1024 slots, CPU Float64 | 1994 | 1994 | 0 | 1994 | 1994 |
| Heritage 757 and 771 nm windows, 1024 slots, CUDA Float32 | 1994 | 1988 | 6 | 1994 | 1988 |
| Weak and strong CO₂ bands, 128 slots, CPU Float64 | 256 | 256 | 0 | 256 | 256 |
| Weak and strong CO₂ bands, 128 slots, CUDA Float32 | 256 | 254 | 2 | 255 | 254 |

Only Float32 device fits stopped without descent, with decrements from 0.009 to 0.066; the default bound rejected the one at 0.066. Repeated device runs differ by a few such fits, while the CPU counts repeat exactly.

## Full state and covariance in the product

Each fit group stores the full state vector, linear and nonlinear, as one ordered vector. Every per-state variable below uses the same order. CPU and device runs use the same order because both build it from the same window layout:

1. The linear block, window by window in the group's window order. Each window contributes its continuum coefficients `<window>.P0 … P<degree>`, then `<window>.sif` when it fits additive emission, then `<window>.potassium_area` when it fits the potassium line, then its detector offsets.
2. The nonlinear states, in order of first appearance across the windows, with shared states listed once.

| Variable (`<group>__…`) | Content |
|---|---|
| `states` | State names (the coordinate of the state axis). |
| `state_kind` | `continuum_polynomial`, `emission`, `potassium_area` or `detector_offset` for linear states. A nonlinear state carries its recipe `kind`, or the kind's type name if recipes do not name it. |
| `state_window` | The window that owns a linear state. For a nonlinear state, the comma-separated windows that fit it. |
| `state_units` | Units of each state. |
| `state` | The posterior state. |
| `prior_mean` | The prior mean. |
| `prior_sigma` | The prior standard deviation. For a coupled profile prior it is the marginal σ; the prior covariance is not stored. |
| `posterior_sigma` | √diag(`covariance`), with negative roundoff variances read as zero. |
| `covariance` | The joint posterior covariance: by default its packed lower triangle, with `covariance = "full"` the full square matrix of size (p+q)². |
| `averaging_kernel` | The averaging kernel. |

The nonlinear block alone also appears in `nonlinear_prior_mean`, `nonlinear_prior_sigma` and `nonlinear_initial` over `<group>__nonlinear_states`, in the same order.

A product never stacks fits of different window groups. Each group has its own variables `<group>__<field>`, where `<group>` is its window IDs joined with `+`, so its state axis has its own length. The axis holds every state the group can fit; `<group>__state_fitted` marks the states a row fitted. The per-window variables (`polynomial_basis`, `polynomial_degree`, `fit_space`, `radiance_scale_photons` and the `continuum_*` variables) follow the window order of the group name. Soundings rejected before fitting (`InvalidSounding`, recorded in the sounding's `status` column) have `<group>__fit_present = 0` and fill in every fit variable. `read_fit(format, path, row, group)` returns the fit of one row over the states it fitted, with the full covariance. Fits that fail in the solver (`rank_deficient`, `no_measurements`, `invalid_model`) store NaN in the state, covariance, σ and continuum.

All values use the reported coordinates of recipes, and the coordinates are the same for the state and the covariance. The host adds each state's fitted origin (one for a solar stretch) to the fitted value in Float64, so a Float32 stretch near one keeps the resolution of its fitted offset `δ = s − 1`. The origin is a shift, so the covariance is the same in both coordinates. In the product, `state`, `prior_mean`, `prior_sigma` and the nonlinear vectors are Float64, and `posterior_sigma` is Float32. A flat prior is stored as `prior_sigma = Inf` (global attribute `prior_sigma_flat_prior`). This includes all generated linear coefficients and nonlinear states with an uninformative prior. A log-radiance fit regularizes its linear coefficients internally with σ = 10¹⁵ (global attribute `log_radiance_linear_regularization_sigma`). That prior is also reported as flat: its precision of 10⁻³⁰ changes neither the covariance nor the averaging kernel at working precision.

The prior audit reports bounds in the same coordinates.

The linear coefficients are in fit units. For native OCO scenes, radiance space is normalized by the L1B band continuum, so the continuum and SIF coefficients are fractions of that continuum. In radiance space, multiply them, their σ and the matching covariance rows and columns by the window's `radiance_scale_photons` (equal to `continuum_radiance_scale` for native OCO) to obtain photon radiance. This rule applies to radiance space only. In log-radiance fits the continuum coefficients are log-continuum coefficients (`log_continuum_coefficient`) of the normalized radiance: add `log(radiance_scale_photons)` to `P0` (every family has φ₀ = 1) to obtain the log of photon radiance, and leave the higher coefficients, their σ and the covariance unchanged, since adding a constant does not change their uncertainty. The relative SIF `f` is dimensionless and also unchanged (see below).

In memory, `covariance` and `averaging_kernel` keep the working precision: Float64 for CPU Float64 fits and Float32 for Float32 device fits. The product stores both in Float32. The covariance is the linearized (Gauss–Newton) posterior at the returned state. The solvers do not form it from separate linear and nonlinear blocks. Both the batched solver and the dense per-sounding solver invert the R factor of the joint whitened Jacobian of all p + q states at the returned state, including the prior rows. At an active bound it is the local, untruncated covariance. Storing a Float32 factorization in Float64 would add no accuracy, so it is not widened. On the synthetic 758 nm truth scene, the CPU and CUDA covariances agree with a dense Float64 Laplace reference, `inv(KᵀK + S_a⁻¹)`, built from finite differences of the forward model. The largest entry difference relative to σᵢσⱼ is 2 × 10⁻⁷ in Float64 and 9 × 10⁻⁷ in Float32. A Float32 covariance is symmetric but is not guaranteed positive semidefinite at roundoff, so a combination of states correlated by ρ near one has a relative precision of about 10⁻⁶/(1 − ρ). The covariance includes correlations between gas, continuum and SIF. The averaging kernel measures the local sensitivity of the retrieved state to the true state: `A[i,j] = ∂x̂ᵢ/∂xⱼ` with `i` the retrieved and `j` the true state, in Julia (column-major) indexing. `A = I − Ŝ S_a⁻¹`, so a state with a flat prior has a unit column (`A[:,j] = eⱼ`), and an entry carries the units of state `i` per unit of state `j`: compare rows and columns of states with different units only after scaling.

In the product, `<group>__averaging_kernel` has Julia dimensions `(<group>__states_true, <group>__states, sounding)`, so row-major readers (netCDF4-python, xarray, NumPy, C) read `A[sounding, i, j] = ∂x̂ᵢ/∂xⱼ` without a transpose. The packed covariance is the lower triangle in NumPy `tril_indices` order over `<group>__state_pairs`. The global attribute `matrix_convention` states both. In Julia, `read_averaging_kernel(format, path, group)` returns `A[i, j, row]` and `read_covariance(format, path, group)` the full `S[i, j, row]`; `read_fit` returns both for one row.

Gas column diagnostics weight the retrieved layer mole fractions by dry-air column and propagate the state covariance to the dry mole fraction.

### Fitted continuum

For each window, the fit group stores the fitted continuum level at the window's polynomial reference, in window order, twice: without and with the fitted fluorescence. Both are levels at zero optical depth.

| Variable (`<group>__…`, one entry per window) | Content |
|---|---|
| `continuum_no_sif_radiance`, `continuum_no_sif_radiance_sigma` | The continuum polynomial alone, `P(0)` in radiance space or `exp(P(0))` in log space, in scene radiance, and its 1σ. |
| `continuum_no_sif_normalized`, `continuum_no_sif_normalized_sigma` | The same in fit units. |
| `continuum_with_sif_radiance`, `continuum_with_sif_radiance_sigma` | The continuum plus the fitted fluorescence: `P(0) + F·shape(λ₀)` in radiance space, `exp(P(0))·(1 + f)` in log space, and its 1σ from the joint covariance of the continuum and fluorescence coefficients. Equal to the SIF-free level in windows without emission. |
| `continuum_with_sif_normalized`, `continuum_with_sif_normalized_sigma` | The same in fit units. |
| `continuum_wavelength_nm` | The reference wavelength `λ₀` of both levels. |
| `continuum_radiance_scale` | The factor from fit units to scene radiance: the scene's `radiance_scale_photons`, one when the scene has none. The native OCO reader sets it to the L1B band continuum in photons s⁻¹ m⁻² sr⁻¹ µm⁻¹. |

The level excludes gas absorption, Fraunhofer lines, the potassium line and detector offsets. In an absorbing window, `continuum_with_sif` therefore exceeds the observed level between lines by the factor 1/T of the transmission T of any absorption the gas tables carry there; the SIF-free level can lie below the observed level (see below). In post-ILS radiance windows the SIF shape is sampled in the atmospheric frame while the polynomial is in the detector frame; the difference is negligible. In strong bands it is correlated with the gas and pressure states, and the joint covariance records this.

The polynomial multiplies the solar spectrum. Every built-in solar source is a transmission with unit continuum, so the normalized level is the continuum radiance in fit units. For native OCO this is the ratio to the L1B band continuum, which OCO derives per band from each sounding's own spectrum, so the ratio need not be one.

**Which level to compare with the measurement.** In a SIF window the SIF-free level `continuum_no_sif` lies below the observed level outside the lines by the fitted SIF, about SIF/continuum = 1.6–2.2 % on orbit 58704a. Its departure from one is that fitted SIF, not a calibration disagreement. The fitted SIF of the modern recipe holds a zero-level offset of about that size: on SIF-free ocean, barren and snow scenes of orbits 58704a and 34792a it is 1.5–1.8 % (757 nm) and 1.9–2.2 % (771 nm) of the continuum, and it exceeds the unadjusted operational Lite SIF by 0.8–0.9 % of the continuum, so the fitted SIF needs a zero-level correction before use. The difference from Lite is expected and is not a retrieval error: IMAP-DOAS uses a newer solar spectrum, and with the older table the two agree (see the [solar control](../../examples/oco2/legacy/README.md#Solar-reference-controls)). Compare `continuum_with_sif` with observed radiance: in the physics review of orbit 58704a, its ratio to the brightest 5 % of the measured channels was 1.0007–1.0020 in the SIF windows (before the 757 nm window held O₂ at its Met column instead of fitting its scale, which lowered that window's level by 0.9 % in the median), its σ about 8 times smaller than that of the SIF-free level, because the continuum and SIF coefficients are anticorrelated (ρ ≈ −0.99) and their sum is what the data constrain.

The full-orbit CUDA Float32 run of the capped 771 nm recipe on orbit 58704a (53,080 accepted fits) gives, as medians with 5th and 95th percentiles:

| Capped 771 nm, 53,080 accepted fits | `continuum_no_sif` | `continuum_with_sif` |
|---|---|---|
| Level / L1B band continuum | 0.980 [0.909, 0.996] | 0.996 [0.957, 1.002] |
| Level / brightest 5 % of measured channels | 0.983 [0.932, 0.998] | 0.999 [0.984, 1.002] |
| σ / level | 6.4 × 10⁻³ | 8.3 × 10⁻⁴ |

The SIF-inclusive level exceeds the SIF-free one by a median 1.6 % (5th–95th percentile 0.0–5.9 %), the fitted SIF, zero-level offset included.

| Orbit 58704a | Median `continuum_no_sif_normalized` | SIF-free level / brightest 5 % of measured channels |
|---|---|---|
| Capped 771 nm (radiance) | 0.980 | 0.984 |
| Heritage 757 nm (log radiance) | 0.992 | 0.981 |
| Heritage 771 nm (log radiance) | 0.976 | 0.978 |
| Weak CO₂ band | 1.004 | 1.012 |
| Strong CO₂ band | 1.004 | 1.13 |

The strong CO₂ continuum lies 13 % above the brightest channels, which are themselves absorbed. CPU Float64 and CUDA Float32 levels agree fit by fit in every window, to 10⁻⁵ relative (7.9 × 10⁻⁶ at most in the strong band). Medians over the accepted fits can still differ where the two runs accept different fits: in the strong band the device run rejected one stalled fit (127 against 128 accepted), which moved the median level from 1.0035 to 1.0053; over the 127 fits both accepted the medians agree to 10⁻⁷.

**Heritage 757 nm continuum.** In the heritage 757 nm window the continuum level and its σ follow the O₂ scale. On orbit 58704a, `continuum_no_sif` and the `oxygen_757` state correlate with ρ = 0.966, and the O₂ scale ends at one of its bounds in 678 of 997 fits. The median level is 0.987 for fits at the lower bound, 0.996 for interior fits and 1.013 at the upper bound. Read the 757 nm continuum together with `oxygen_757` and its `nonlinear_at_bound` flag; the recipe is the archived one and is left unchanged.

**SIF relative to the continuum.** In radiance space the relative SIF at the continuum reference is `r = F·shape(λ₀)/C₀` with `C₀ = Σₖ cₖ φₖ(0)`; propagate it with the gradient `∂r/∂cₖ = −F·shape(λ₀)·φₖ(0)/C₀²`, `∂r/∂F = shape(λ₀)/C₀` and the joint covariance block, `σ_r² = gᵀ Σ g`. With a flat shape, or at the shape's reference wavelength, `shape(λ₀) = 1`. In log space the relative SIF is the state `f` itself, and the absolute SIF `exp(P(0))·f` has gradient `exp(P(0))·f·φₖ(0)` for `cₖ` and `exp(P(0))` for `f`. Evaluate continuum and SIF at the same wavelength: the capped 771 nm recipe normalizes its SIF shape at `reference_nm = 771.405` nm, while its continuum level is stored at the window midpoint, 771.69 nm. Across those 0.285 nm the continuum changes by about 0.2 % (median +0.18 % on orbit 58704a, 5th–95th percentile −0.20 % to +0.71 %), so dividing the stored SIF by the stored level misplaces the relative SIF by about 0.2 % of itself: a median of 2 × 10⁻⁵ and up to 3 × 10⁻⁴ in absolute relative-SIF units. [`fitted_continuum`](@ref) at 771.405 nm gives the matching level. In log-radiance windows the SIF shape is flat and `f` is relative to the continuum at every wavelength, so no such choice arises; their `sif_reference_nm` (757.0 and 771.0 nm in the heritage recipes) lies outside the window and is not a place to evaluate the continuum. Absolute SIF there refers to the reported detector pixel (`<group>__sif_continuum`); `sif_reference_nm` labels it and sets the photon energy h c / λ of the conversion to mW m⁻² sr⁻¹ nm⁻¹ (heritage label convention; the heritage windows span 758.12–759.25 and 769.55–770.35 nm, so the photon energy differs from that at the window centre by 0.2 % and 0.1 %).

`<group>__sif_continuum` of a log-radiance fit is the normalized continuum at the reported detector pixel (`<group>__sif_reference_pixel`), the reference for absolute SIF there. For wavelength polynomial families, that pixel is not at the window midpoint.

#### The continuum at any wavelength

[`fitted_continuum`](@ref) returns the fitted continuum at any wavelength in the window (a number or a vector), in scene radiance units, and [`fitted_continuum_sigma`](@ref) its 1σ, from a product or from an in-memory fit:

```julia
using IMAPDOAS
const RetrievalIO = IMAPDOAS.RetrievalIO

m = continuum_model(RetrievalIO.CDF5(),"orbit.nc",2,"fluorescence_771nm") # row 2 of the product
λ = range(771.1,772.3;length=50)
level = fitted_continuum(m,λ)                                     # SIF-free
with_sif = fitted_continuum(m,λ,WithFluorescence())              # what the detector sees outside lines
sigma = fitted_continuum_sigma(m,λ,WithFluorescence())
beyond = fitted_continuum(m,772.5,ContinuumOnly(),Extrapolate())   # outside range_nm only on request

# In memory: one fit of a group and its prepared window.
fit = only(only(retrieve(recipe,scene)).fits)
m = continuum_model(fit,only(only(scene.groups)))
```

At its reference wavelength it reproduces the stored levels. Read from a product, its σ agrees with the stored σ to Float32 precision, because the product stores the covariance in Float32; prefer the stored σ there. A wavelength outside the window's `range_nm` throws unless [`Extrapolate`](@ref) is passed. The wavelength is the one the polynomial was fitted in: for continuum placed before the instrument response (`continuum = "pre_ils"`) with a wavelength family, the atmospheric-frame vacuum wavelength, that is the detector wavelength after the fitted shift, wavelength calibration and Doppler mapping; for `post_ils` and for detector polynomials, the detector vacuum wavelength of the sounding. The frames differ by the fitted shift and the Doppler mapping, a few to a few tens of pm; at the capped window's continuum slope of about 0.6 % per nm that changes the level by 10⁻⁵ to 2 × 10⁻⁴ of itself.

**Product layout.** Products are self-contained. The global attribute `continuum_windows_toml` holds one TOML table per window with `basis` (`legendre`, `chebyshev`, `monomial` or `detector`), `degree`, `fit_space`, `placement`, `emission`, `range_nm`, `center_nm`, `half_width_nm`, `coordinate` and `frame` (what a wavelength means), `sif_shape` (`none`, `flat`, `tabulated` or `scene`) and `sif_reference_nm`; a tabulated recipe shape adds `sif_shape_offset_nm` (relative to `center_nm`) and `sif_shape_values`. The global attribute `spectral_interpolation` names the interpolation of tabulated shapes. For a scheme defined outside IMAPDOAS it is only the scheme's type name; pass the scheme to the reader, `continuum_model(format, path, row, window; spectral_interpolant=scheme)`, which rebuilds the shape from the stored samples. Without it the reader throws and names the recorded scheme. Per fit, detector polynomials store `<group>__continuum_detector_reference_id`, and with the spectra the per-pixel `<group>__continuum_detector_nm` and `<group>__continuum_detector_id`. A SIF shape supplied by the scene input is not stored: `<group>__continuum_scene_sif_shape` flags it, and `continuum_model` throws for that window; rebuild such a model from the fit in memory. The coefficients and their covariance are the fit's `<group>__state` and `<group>__covariance` entries named `<window>.P0 … P<degree>`, then `<window>.sif` (radiance space) or the `relative_sif` state of the window (log space, found through `<group>__state_kind` and `<group>__state_window`).

**Formulas, for readers in other languages.** With `s = continuum_radiance_scale` and `c` the window's coefficients:

- Coordinate. Wavelength families: `x = (λ − center_nm)/half_width_nm`. Detector polynomials: `x = id(λ) − continuum_detector_reference_id`, with `id(λ)` the linear interpolation of `continuum_detector_id` against `continuum_detector_nm` (sorted by wavelength, continued linearly beyond the ends).
- Basis `φₖ(x)`. Legendre `Pₖ(x)`, Chebyshev `Tₖ(x)`, monomial `xᵏ`, detector polynomial `φ₀ = 1`, `φₙ = x·(x/1000)ⁿ⁻¹`. Let `P = Σₖ cₖ φₖ(x)`.
- Radiance space: `C(λ) = s·P`; with SIF `s·(P + F·shape(λ))`, where `shape` is one (`flat`), or the tabulated shape at `λ − center_nm` interpolated with `spectral_interpolation`.
- Log space: `C(λ) = s·exp(P)`; with SIF `s·exp(P)·(1 + f)`.
- 1σ: `s·√(gᵀ Σ g)`, with `Σ` the covariance block of the coefficients (and `F` or `f`) and `g` the gradient of the level: `φ` (and `shape(λ)`) in radiance space; `exp(P)·φ` in log space, or `exp(P)(1 + f)·φ` and `exp(P)` with SIF. In log space this is the first-order (delta-method) σ.

Read `<group>__state` and the coefficient indices from `<group>__states`. Unpack the covariance as in the [Python example](products.md#Reading), or use `read_covariance`.

## Historical OCO 757 nm fit

The archived log-radiance model predicts `P(d) + log(t + f)` on the detector. Here `t` is the unit-continuum solar transmission propagated through the atmosphere and convolved with the measured ILS. The signed relative offset `f` has prior 0 ± 1. The quadratic detector polynomial has basis `1, d, d²/1000`, with `d` the one-based detector ID minus the upper-middle selected ID. Removing a bad measurement leaves that origin fixed. On the historical pixels 30–92 the origin is 61.

Select `fit_space = "log_radiance"`, `continuum = "post_ils"`, `emission = "apparent"` and a `relative_sif` state. Prepared solar spectra for this model must supply dimensionless transmission on the same scale as `f`. The likelihood uses natural logs of positive measured radiance with fixed standard deviation σ/y. The solver projects out the continuum at each trial and fits the nonlinear offset, gas and wavelength states jointly. A safeguarded step can backtrack if `t + f` becomes nonpositive on a retained channel. Existing recipes default to radiance.

The absolute SIF amplitude is `exp(P₀) f` in scene radiance units. Its posterior uncertainty includes continuum–offset covariance. The output also gives the archived uncertainty convention `sigma_legacy = exp(P₀) sigma_f`. At a gas-state bound these local uncertainties do not account for posterior truncation. See the staged recipe, run command and B11.2 comparison in `examples/oco2/legacy/README.md`.

## Validation coverage

Two synthetic experiments test convergence on CPU and CUDA. In the 758 nm case, analytic solar and H₂O lines, a finite instrument response and a known SIF offset define the spectrum independently of the retrieval. The noiseless case checks absolute recovery from a displaced start. A second spectrum adds deterministic detector noise and checks parameter errors against the fitted covariance. In the direct-sun CO₂ case, two line widths separate two pressure groups. Removing one group’s absorption returns its scale to the prior, with its original uncertainty and zero averaging-kernel response. Removing its prior as well must produce a rank-deficient fit. The [repository guide](../../AGENTS.md) gives the command for both experiments.

The bundled OCO-2 golden replay checks raw apparent SIF on five soundings in two windows. The [expanded validation](../oco-sif-validation.md) compares 117 additional soundings against mechanistic and operational fits, and tests the fire and ocean classifications on real spectra. The Park Falls example tests direct-sun CO₂ on a measured FTS spectrum. These comparisons address spectral fitting. Mission-product corrections and scattering require separate validation.

## Potassium emission in the 770 nm SIF window

The optional `[windows.w770.potassium]` table adds a unit-area Voigt source at 770.108 nm in vacuum. It follows the telluric Doppler shift. A surface line passes through the viewing leg of the atmosphere before the instrument convolves and samples the radiance. Set `plane = "apparent"` for a line specified at the sensor.

The detection recipe fits each trial width with a separate flat broadband term, the reflected continuum and the window's gas and shift states. A candidate needs positive area at or above the configured area-to-uncertainty threshold and enough independently usable detector channels in the convolved core. A SpikeEOF crossing in a template's core disqualifies that template. Taking the best of several widths makes this score a screening statistic. Its false-alarm rate needs independent calibration.

A candidate suppresses broadband SIF in every requested window. The final line fit jointly estimates signed integrated area and intrinsic Lorentz HWHM with the Gaussian HWHM fixed. The total intrinsic Voigt FWHM comes from solving for half height before instrument convolution. Report it with its propagated posterior uncertainty, area–width covariance, reduced χ² and bound flag. It describes the effective emitting profile within the footprint. Inferring gas temperature requires an independent constraint on broadening and radiative transfer. The Washington measurement has independently corroborating imagery. [OCO-2 fire measurements](https://doi.org/10.1016/j.rse.2026.115542)

A core-spike ambiguity keeps the ordinary weighted fit available and marks
its SIF products unusable. The catalog flag is independent of screening.
A catalogued fire can receive a line fit even when the area or width is
poorly constrained. With a detection policy, a usable width also requires
the final signed area divided by its posterior error to reach the recipe's
screening threshold.
