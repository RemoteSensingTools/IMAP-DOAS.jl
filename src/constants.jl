# Named constants of IMAP-DOAS, in one place: physical constants, unit
# conversions, instrument facts, numerical tolerances, GPU launch shapes and
# the heritage values of the archived OCO processing. Function bodies refer to
# these names instead of literals.
#
# Not here: tunable science parameters, which live in TOML with a typed
# parameter struct (`src/parameters/potassium.toml`, `PotassiumScreenParameters`,
# `PotassiumDetection`; `src/parameters/atmospheric_velocity.toml`,
# `AtmosphericVelocityDefaults`), the layout constants of the product files
# (`src/io/writers/constants.jl`), and defaults that belong to one type, which
# its constructor or `state_defaults` method holds next to the type. Values
# marked ARCHIVE_* reproduce the archived OCO processing on purpose and are not
# merged with the modern values. The model defaults below are values a recipe
# gets when it leaves a key out.

## Physical constants (SI, exact where the SI defines them)

"""Speed of light in vacuum in m s⁻¹."""
const SPEED_OF_LIGHT_M_S = 299792458.0
"""Planck constant in J s."""
const PLANCK_CONSTANT_J_S = 6.62607015e-34
"""Avogadro constant in molecules mol⁻¹."""
const AVOGADRO_PER_MOL = 6.02214076e23
"""Molar gas constant in J mol⁻¹ K⁻¹."""
const MOLAR_GAS_CONSTANT_J_MOL_K = 8.31446261815324
"""Semi-major axis (m) of the WGS 84 ellipsoid, a defining parameter (NIMA TR8350.2, as the WGS 84 constants below)."""
const WGS84_SEMIMAJOR_AXIS_M = 6378137.0
"""Flattening of the WGS 84 ellipsoid, a defining parameter."""
const WGS84_FLATTENING = 1/298.257223563
"""First eccentricity squared of the WGS 84 ellipsoid, `f (2 − f)`."""
const WGS84_ECCENTRICITY_SQUARED = WGS84_FLATTENING * (2 - WGS84_FLATTENING)
"""Normal gravity (m s⁻²) at the equator on the WGS 84 ellipsoid."""
const WGS84_EQUATORIAL_GRAVITY_M_S2 = 9.7803253359
"""Constant `k` of Somigliana's formula for normal gravity on the WGS 84 ellipsoid."""
const WGS84_SOMIGLIANA_CONSTANT = 0.00193185265241
"""Ratio `m = ω² a² b / GM` of centrifugal to gravitational acceleration at the WGS 84 equator."""
const WGS84_GRAVITY_RATIO = 0.00344978650684
"""
Molar mass of dry air in kg mol⁻¹: 28.9647 g mol⁻¹, a common handbook value
kept for reproducibility of the native dry-air columns. The authoritative
value is that of the CIPM-2007 air density formula (Picard et al., Metrologia
45, 149, 2008): 28.96546 g mol⁻¹ + 12.011 (x_CO₂ − 0.0004) g mol⁻¹, which at
its reference composition is 2.6 × 10⁻⁵ larger than 28.9647 (the U.S.
Standard Atmosphere 1976 uses 28.9644). Using it would lower the dry-air
columns by 2.6 × 10⁻⁵ of themselves.
"""
const DRY_AIR_MOLAR_MASS_KG_MOL = 0.0289647
"""
Molar mass of water vapour in kg mol⁻¹: 2 × 1.00794 + 15.9994 g mol⁻¹ from
the IUPAC standard atomic weights of H and O (Wieser, Pure Appl. Chem. 78,
2051, 2006).
"""
const WATER_MOLAR_MASS_KG_MOL = 0.01801528
"""
Vacuum rest wavelength of the K I D1 line in nm: the default
`potassium.center_nm` of a recipe window and the `center_nm` of the quick K I
screen (`PotassiumScreenParameters`).
"""
const POTASSIUM_D1_VACUUM_NM = 770.108

## Unit conversions


"""Wavelength in nm per picometer of a fitted shift, calibration or potassium width state."""
const NANOMETERS_PER_PICOMETER = 0.001

"""
    pm_to_nm(x, T=Float64)

Length `x` in pm converted to nm, with the factor `NANOMETERS_PER_PICOMETER`
in precision `T`: device code passes its working precision, host code keeps
the Float64 factor. Every pm-to-nm conversion goes through this function,
except where the factor is fused into a `muladd` or is the derivative of
the conversion in a Jacobian, which use the constant itself.
"""
@inline pm_to_nm(x, ::Type{T}=Float64) where T = x*T(NANOMETERS_PER_PICOMETER)

"""Product of a vacuum wavenumber in cm⁻¹ and its wavelength in nm: ν = 1e7 / λ."""
const WAVENUMBER_WAVELENGTH_PRODUCT = 1e7

"""Wavenumber in cm⁻¹ of a wavelength in nm, and back (the same reciprocal)."""
nm_to_cm1(x) = WAVENUMBER_WAVELENGTH_PRODUCT / x

"""Meters per nm."""
const METERS_PER_NANOMETER = 1e-9
"""mW per W."""
const MILLIWATTS_PER_WATT = 1000.0
"""nm per µm (OCO L1B dispersion and ILS offsets are in µm)."""
const NANOMETERS_PER_MICROMETER = 1000.0
"""Pascal per hPa."""
const PASCAL_PER_HECTOPASCAL = 100
"""cm² per m²."""
const SQUARE_CM_PER_SQUARE_M = 1e4
"""Mole fraction per ppm, for pressure tables given in ppm."""
const MOLE_FRACTION_PER_PPM = 1e-6

"""Energy in J of a photon of vacuum wavelength `λ_nm` (nm): h c / λ."""
photon_energy_j(λ_nm) = PLANCK_CONSTANT_J_S * SPEED_OF_LIGHT_M_S / (λ_nm * METERS_PER_NANOMETER)
"""
    photon_to_mw_m2_sr_nm(λ_nm)

Factor from photon spectral radiance in photons s⁻¹ m⁻² sr⁻¹ µm⁻¹ (the native
OCO L1B unit) to energy spectral radiance in mW m⁻² sr⁻¹ nm⁻¹ at vacuum
wavelength `λ_nm`: the photon energy h c / λ in J, times 10³ mW per W, divided
by 10³ nm per µm. The two powers of ten cancel.

It converts units only. The result is in the polarization the scene radiance
represents (OCO L1B: one linear polarization; the total intensity of
unpolarized SIF is twice this).
"""
photon_to_mw_m2_sr_nm(λ_nm) = photon_energy_j(λ_nm) * (MILLIWATTS_PER_WATT / NANOMETERS_PER_MICROMETER)

## Instrument

"""
Percent scale of the OCO L1B noise model (L1B ATBD §3.7.1, Eq. 3-8), which
expresses radiance in percent of `Metadata/MaxMS`:
σ = (MaxMS/100) · √(100 · L/MaxMS · C_ph² + C_bkg²), with the photon and
background coefficients C_ph, C_bkg of `InstrumentHeader/snr_coef`.
"""
const OCO_NOISE_PERCENT_SCALE = 100
"""Cross-track footprints of an OCO frame, numbered 1 through 8 (0 selects every footprint)."""
const OCO_FOOTPRINTS = 8
"""Largest accepted magnitude of an OCO sounding's spacecraft line-of-sight velocity in m/s."""
const MAX_SPACECRAFT_LOS_VELOCITY_M_S = 1e4
"""
Largest accepted magnitude of an OCO sounding's solar relative velocity in m/s:
a fill-value guard; physical Sun–target velocities are below about 1 km/s.
"""
const MAX_SOLAR_RELATIVE_VELOCITY_M_S = 3.5e4
"""
Farthest a window's reporting wavelength `reference_nm` may lie outside its
`range_nm` (nm). The archived OCO windows report SIF at 757 and 771 nm from
1.3 nm outside. The photon-to-energy factor of SIF changes by 0.13 % per nm
there; a wavelength farther away is a mistyped one, or needs a tabulated SIF
shape that covers it.
"""
const MAX_REFERENCE_DISTANCE_NM = 10.0
"""
Divisor of the detector-polynomial coordinate per order: the archived OCO
continuum polynomial in pixel offset `x` uses `x·(x/1000)ⁿ⁻¹` for order `n`.
"""
const DETECTOR_POLYNOMIAL_PIXEL_SCALE = 1000
"""Names of the OCO bands 1, 2 and 3 in L1B dataset names (`radiance_o2`) and run keys."""
const OCO_BAND_NAMES = ("o2", "weak_co2", "strong_co2")
"""Spectral pixels of each OCO band, numbered 1 through 1016."""
const OCO_DETECTOR_PIXELS = 1016
"""OCO band number of the O₂ A band; bands 2 and 3 are the weak and strong CO₂ bands."""
const OCO_O2_BAND = 1
"""OCO band numbers of the two gas bands (weak and strong CO₂)."""
const OCO_GAS_BANDS = (2, 3)
"""L1B detector quality flag value that marks a spatial-only anomaly."""
const OCO_SPATIAL_ONLY_FLAG = 2
"""
Frames the native block reader reads at once from an L1B whose radiance is
not chunked (it otherwise reads one chunk of frames). 419 is the frame extent
of an OCO-2 B11 radiance chunk.
"""
const NATIVE_CONTIGUOUS_BLOCK_FRAMES = 419

"""Reused buffer sets of the native block reader: one being read while the caller uses the other."""
const NATIVE_BLOCK_BUFFERS = 2

## Plausibility limits of native meteorology and geometry
# A native sounding outside these limits is not fitted
# (`InvalidSounding(:invalid_meteorology)`); in `effective_oxygen_slab` a
# temperature outside `MET_TEMPERATURE_LIMITS_K` throws an `ArgumentError`.
# They catch fill values and broken profiles; they are not physical bounds.

"""Open interval (K) of an accepted Met layer temperature."""
const MET_TEMPERATURE_LIMITS_K = (100, 400)
"""Interval (m) of an accepted surface altitude: below the Dead Sea shore to above Mount Everest."""
const SURFACE_ALTITUDE_LIMITS_M = (-1000, 10000)
"""
Smallest accepted Met specific humidity (kg kg⁻¹). Slightly negative values,
an artefact of the Met analysis, are accepted and set to zero.
"""
const MIN_MET_SPECIFIC_HUMIDITY = -1e-6

## Model defaults
# The value a recipe gets when it leaves the key out.

"""Dry-air mole fraction of O₂ used when a native window has no O₂ profile (`DefaultDryOxygen`)."""
const NATIVE_O2_DRY_VMR = 0.2095
"""Default fine-grid spacing (nm) of a native OCO window (`oco.grid_step_nm`)."""
const DEFAULT_GRID_STEP_NM = 0.002
"""Default `solver.tolerance` of a recipe (and of the keyword `Recipe`)."""
const DEFAULT_SOLVER_TOLERANCE = 1e-4
"""Default `solver.max_iter` of a recipe (and of the keyword `Recipe`)."""
const DEFAULT_SOLVER_MAX_ITERATIONS = 20
"""
Default `maximum_pressure_factor` of an `effective_oxygen_path_pressure`
state: the upper bound of the reflecting pressure may reach this multiple of
the Met surface pressure.
"""
const DEFAULT_MAXIMUM_PRESSURE_FACTOR = 1.3

## Error messages

"""Valid names an error message lists for an unknown one, closest first."""
const SUGGESTED_NAMES = 3

## Numerical tolerances

"""Rounding allowance, in units of eps of the support bounds, of `check_spectral_support`."""
const SPECTRAL_SUPPORT_ULPS = 16
"""
Largest fraction of a detector's instrument response that may lie more than one
node spacing beyond the ends of a solar or absorption table, where the spectrum
is held at its end value (`check_response_coverage`). The far wings of the measured OCO-2 line
shape leave 0.5 % there in the bundled OCO-2 scene; a table that ends at the
last detector's center leaves half.
"""
const MAX_HELD_RESPONSE = 0.01
"""
Smallest node spacing of an interpolation grid relative to its mean spacing.
Bessel tangents divide node differences by the spacing, so near-duplicate
nodes would amplify rounding of the node values into the interpolant.
"""
const MIN_RELATIVE_NODE_SPACING = 1e-3
"""Relative tolerance that recognizes the archive's inflated noise value (`ARCHIVE_SPIKE_EOF_NOISE_INFLATION`)."""
const SPIKE_EOF_INFLATION_RTOL = 1e-5
"""
Rounding allowance, in eps of the shifted line center, of the largest fine-grid
spacing that still resolves the K I line (`check_line_sampling`).
"""
const LINE_SAMPLING_ULPS = 4
"""
Rounding allowance, in eps of one, of the most negative scaled profile a mode
box may produce (`valid_mode_box`: the profile scale stays at or above −1).
"""
const MODE_BOX_ULPS = 8
"""
Rounding steps beyond one per calibration term in the reduced-precision bound
of the detector wavelength calibration (`detector_calibration_bounds_nm`): the
signed products and the final sum.
"""
const CALIBRATION_BOUND_EXTRA_ULPS = 2
"""
Rounding allowance, in eps of the working precision, of the rest-frame solar
support under a reduced-precision wavelength calibration (`rest_support_margin`).
"""
const REST_SUPPORT_ULPS = 8
"""Relative tolerance of a SIF shape's unit value at the reporting wavelength."""
const SIF_SHAPE_NORMALIZATION_RTOL = 1e-8
"""
Multiple of the sample precision's `eps` accepted around unit SIF-shape
amplitude, for scene-file templates stored in single precision.
"""
const SIF_SHAPE_NORMALIZATION_ULPS = 64
"""Absolute tolerance on the unit row sums of a prepared instrument response (a constant spectrum is preserved)."""
const RESPONSE_NORMALIZATION_ATOL = 2e-4
"""Absolute tolerance (nm) when a run's detector map repeats the recipe's `range_nm`."""
const RANGE_MATCH_ATOL_NM = 1e-9
"""
Fraction of a finite state interval at each end that counts as at the bound:
a fit there seeds neither a walking prior nor a carried first guess, and its
product flags the state in `nonlinear_at_bound`.
"""
const WALK_BOUND_MARGIN_FRACTION = 0.025
"""Bisection steps for the K I intrinsic FWHM: 2⁻⁵⁴ of the bracket, below Float64 resolution."""
const INTRINSIC_FWHM_BISECTION_STEPS = 54
"""A fitted K I width within this fraction of its finite-difference step of a bound is at that bound."""
const WIDTH_BOUND_STEP_FRACTION = 1e-3
"""A fitted K I width within this many eps of its value of a bound (or `WIDTH_BOUND_STEP_FRACTION` of its step, whichever is larger) is at that bound."""
const WIDTH_BOUND_ULPS = 16

# Technical constants of the CUDA footprint convolution (`ext/footprint_response.jl`).
# They describe the device and the kernel's launch shape, not the retrieval.

"""Threads of one CUDA warp. A warp integrates one detector row for one spectrum
and reduces its lanes with warp shuffles; the size is fixed by the hardware."""
const CUDA_WARP_LANES = Int32(32)
"""Warps per block of the footprint kernel: neighbouring spectra of one detector
row share a block, so its weights are read once into cache for eight spectra
(256 threads per block, a block size every CUDA device supports)."""
const FOOTPRINT_WARPS_PER_BLOCK = Int32(8)
"""Lane distances of the warp reduction: each step adds the partial sum of the
lane that many places up, halving the active lanes from `CUDA_WARP_LANES` to one."""
const CUDA_WARP_REDUCTION_STEPS = (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
"""Mask selecting every lane of a warp in `shfl_down_sync`."""
const CUDA_FULL_WARP_MASK = 0xffffffff
"""Largest second dimension of a CUDA launch grid (blocks). The footprint
kernel launches one grid row per detector pixel."""
const CUDA_MAX_GRID_ROWS = 65535
"""Largest fine-grid length or stored weight count of a footprint response:
the kernel indexes with `Int32` and steps one warp past the last weight."""
const FOOTPRINT_MAX_INDEX = typemax(Int32) - CUDA_WARP_LANES

# Technical constants of the quick K I D1 residual screen
# (`src/retrieval/quick_potassium.jl`; its parameters are in
# `quick_potassium_parameters.jl`). They bound numerical work and
# approximation error; the science thresholds are `PotassiumScreenParameters`.

"""Terms fitted to the local residual: baseline offset, baseline slope and line area.
The matched filter needs more usable pixels than this, and its χ² has `n - 3` degrees of freedom."""
const QUICK_POTASSIUM_FITTED_TERMS = 3
"""Smallest factor applied to the formal area variance: a residual scatter below
the supplied detector noise never makes the line look more significant than that noise allows."""
const QUICK_POTASSIUM_MIN_VARIANCE_SCALE = 1.0
"""A core pixel counts only if its weight exceeds this fraction of the mean flank
weight, so a pixel whose noise was inflated by many orders of magnitude (spike
downweighting) is not counted as line-core support."""
const QUICK_POTASSIUM_MIN_RELATIVE_WEIGHT = 1e-10
"""Bisection steps that invert a quadratic or higher wavelength calibration for
the line center: 2⁻³² of the detector range, far below a fine-grid cell."""
const QUICK_POTASSIUM_BISECTION_STEPS = 32
"""Extra detector range (nm) of a cached per-footprint template beyond the fit
half-window, so one template serves soundings whose line center moved by up to
this much through Doppler shift and fitted wavelength shift."""
const QUICK_POTASSIUM_CACHE_MARGIN_NM = 0.08
"""Line-center spacing (nm) of the cached detector-convolved profiles; profiles
are interpolated linearly between these centers."""
const QUICK_POTASSIUM_BANK_STEP_NM = 0.0005
"""Largest |telluric Doppler factor − 1| for which cached profiles are used: they
are built for a unit factor, and beyond this the line-width stretch is evaluated exactly."""
const QUICK_POTASSIUM_BANK_DOPPLER_LIMIT = 5e-5
"""An interpolated profile within this fraction of its peak of a core-membership
boundary (half maximum, or the minimum core sensitivity) is replaced by the exact profile."""
const QUICK_POTASSIUM_BANK_PROFILE_TOLERANCE = 0.0005
"""An interpolated-profile score within this many σ of a decision threshold is
recomputed with the exact profile, so the bank never changes a status."""
const QUICK_POTASSIUM_BANK_SNR_TOLERANCE = 0.01

## Heritage values of the archived OCO processing
# These reproduce the archive on purpose: the archived OCO v42_4 processing
# (for example CAtmosStateOCO.cpp) and, for ARCHIVE_IDP_*, the IDP
# postProcessing_OCO2.py cloud screen. The modern constants above are
# authoritative; ARCHIVE_* values are used only by the archived-atmosphere and
# heritage paths and never in place of a modern value.

"""The first this many O₂ A-band pixels keep nominal noise under the spatial-only flag in the archived early-A-band SIF window."""
const ARCHIVE_EARLY_O2_SPATIAL_PIXELS = 100
"""Prior standard deviation of the log-continuum coefficients: the archive uses variance 10³⁰."""
const ARCHIVE_LOG_CONTINUUM_LINEAR_SIGMA = 1e15
"""
Factor from specific humidity `q` (kg kg⁻¹) to the wet H₂O mole fraction of
the archived OCO atmosphere (CAtmosStateOCO.cpp): `x_wet = 1.6068 q`. 1.6068
equals 28.9467 / 18.01528, apparently a digit transposition of the dry-air
molar mass 28.9647 (whose ratio, 1.6078, it is not a rounding of). The archive
also neglects the denominator of the exact conversion
`x_wet = (M_d/M_w) q / (1 + (M_d/M_w − 1) q)`; at q = 0.02 the archived
`x_wet` is 1.15 % high.
"""
const ARCHIVE_WET_MOLE_FRACTION_PER_SPECIFIC_HUMIDITY = 1.6068
"""
Molar mass of water (kg mol⁻¹) of the archived H₂O slant-column anchor in
kg m⁻². The same digits as `WATER_MOLAR_MASS_KG_MOL`; kept apart so that a
change of the modern value does not change the archived anchor.
"""
const ARCHIVE_WATER_MOLAR_MASS_KG_MOL = 0.01801528
"""
Avogadro constant (CODATA 2002, molecules mol⁻¹) of the archived OCO layer
columns (CAtmosStateOCO.cpp). It differs from `AVOGADRO_PER_MOL` in the
seventh digit. The H₂O slant-column anchor divides by the same value, so it
cancels there; replacing it by the SI value changes the archived columns.
"""
const ARCHIVE_AVOGADRO_PER_MOL = 6.0221415e23
"""Molar gas constant (CODATA 2002, J mol⁻¹ K⁻¹) of the archived OCO layer columns."""
const ARCHIVE_GAS_CONSTANT_J_MOL_K = 8.314472
"""Specific gas constant of dry air (J kg⁻¹ K⁻¹) of the archived hydrostatic layer thickness."""
const ARCHIVE_DRY_AIR_GAS_CONSTANT_J_KG_K = 287.04
"""Virtual-temperature coefficient `Tv = T (1 + 0.608 q)` of the archived layer thickness."""
const ARCHIVE_VIRTUAL_TEMPERATURE_FACTOR = 0.608
"""Largest solar zenith angle (degrees, exclusive) of the archived OCO air mass."""
const ARCHIVE_MAX_SOLAR_ZENITH_DEG = 85
"""
Excess H₂O self-broadening of the archived water subcolumns: the archive
looks up and selects H₂O layers at the effective pressure `p (1 + 4 x)`, with
`x` the H₂O dry-air mole fraction, i.e. self broadening `γ_self/γ_air ≈ 5`.
"""
const ARCHIVE_H2O_SELF_BROADENING_EXCESS = 4
"""Pressure (hPa) of the archived atmosphere's top interface."""
const ARCHIVE_TOP_EDGE_HPA = 0.0001
"""
Equatorial surface gravity (m s⁻²) of the archived latitude-dependent gravity
formula `g = g_e (1 + a sin²φ − b sin²2φ)`. With the two coefficients below
it is the short form of the GRS 80 normal gravity formula (9.780327,
0.0053024, 0.0000058); some references call this set the International
Gravity Formula 1967, whose own short form has 9.780318 and 0.0000059.
"""
const ARCHIVE_EQUATORIAL_GRAVITY_M_S2 = 9.780327
"""Coefficient of sin²(latitude) in the archived surface gravity."""
const ARCHIVE_GRAVITY_SIN2_LATITUDE = 5.3024e-3
"""Coefficient of sin²(2·latitude) in the archived surface gravity."""
const ARCHIVE_GRAVITY_SIN2_TWICE_LATITUDE = 5.8e-6
"""Equatorial Earth radius (m) of the archived gravity height correction."""
const ARCHIVE_EARTH_RADIUS_M = 6378137.0
"""
Terms `a − b sin²(latitude)` dividing `ARCHIVE_EARTH_RADIUS_M` in the archived
radius `r` of the height dependence of gravity, `g(z) = g_s (r / (r + z))²`:
an effective radius for that purpose (6335 km at the equator, 6378 km at the
poles), not the geometric local radius of the ellipsoid.
"""
const ARCHIVE_EARTH_RADIUS_DIVISOR = (1.006803, 0.006706)
"""
Archived OCO air mass: `1 / (cos z + a (b − z)^(−c))` with `(a, b, c)` and the
zenith angle `z` in degrees, the coefficients of Kasten and Young (Appl. Opt.
28, 4735, 1989).
"""
const ARCHIVE_AIR_MASS_COEFFICIENTS = (0.50572, 96.07995, 1.6364)
"""Spike EOF score above which the archive inflates a detector's noise (SpikeEOF screening)."""
const ARCHIVE_SPIKE_EOF_SCORE_THRESHOLD = 6
"""Factor by which the archive inflates the noise of a spike-triggered detector."""
const ARCHIVE_SPIKE_EOF_NOISE_INFLATION = 1e6
"""IDP cloud screen (postProcessing_OCO2.py): O₂ ratio below which a sounding is cloudy (category 0)."""
const ARCHIVE_IDP_MIN_O2_RATIO = 0.9
"""IDP cloud screen: CO₂ ratio interval of the loose test (outside: category 1)."""
const ARCHIVE_IDP_LOOSE_CO2_RATIO = (0.98, 1.02)
"""IDP cloud screen: H₂O ratio interval of the loose test (outside: category 1)."""
const ARCHIVE_IDP_LOOSE_H2O_RATIO = (0.5, 1.5)
"""IDP cloud screen: CO₂ ratio interval of the strict test (outside either strict interval: category 2; strictly inside both: 3; on a boundary: unclassified)."""
const ARCHIVE_IDP_STRICT_CO2_RATIO = (0.99, 1.01)
"""IDP cloud screen: H₂O ratio interval of the strict test (outside either strict interval: category 2; strictly inside both: 3; on a boundary: unclassified)."""
const ARCHIVE_IDP_STRICT_H2O_RATIO = (0.8, 1.2)
