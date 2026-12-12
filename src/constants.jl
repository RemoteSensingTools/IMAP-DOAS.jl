# Named constants of IMAP-DOAS, in one place: physical constants, unit
# conversions, instrument facts, numerical tolerances, GPU launch shapes and
# the heritage values of the archived OCO processing. Function bodies refer to
# these names instead of literals.
#
# Not here: tunable science parameters, which live in TOML with a typed
# parameter struct (`src/parameters/potassium.toml`, `PotassiumScreenParameters`,
# `PotassiumDetection`), and the layout constants of the product files
# (`src/io/writers/constants.jl`). Values marked ARCHIVE_* reproduce the OCO
# v42_4 processing on purpose and are not merged with the modern values.

## Physical constants (SI, exact where the SI defines them)

"""Speed of light in vacuum in m s⁻¹."""
const SPEED_OF_LIGHT_M_S = 299792458.0
"""Planck constant in J s."""
const PLANCK_CONSTANT_J_S = 6.62607015e-34
"""Avogadro constant in molecules mol⁻¹."""
const AVOGADRO_PER_MOL = 6.02214076e23
"""Standard gravity in m s⁻²."""
const STANDARD_GRAVITY_M_S2 = 9.80665
"""Molar mass of dry air in kg mol⁻¹."""
const DRY_AIR_MOLAR_MASS_KG_MOL = 0.0289647
"""Molar mass of water vapour in kg mol⁻¹."""
const WATER_MOLAR_MASS_KG_MOL = 0.01801528
"""Dry-air mole fraction of O₂ used when a native window has no O₂ profile."""
const NATIVE_O2_DRY_VMR = 0.2095
"""Vacuum rest wavelength of the K I D1 line in nm (default `potassium.center_nm` of a recipe window)."""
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
"""nm per µm (OCO L1B dispersion and ILS offsets are in µm)."""
const NANOMETERS_PER_MICROMETER = 1000.0
"""Pascal per hPa."""
const PASCAL_PER_HECTOPASCAL = 100
"""cm² per m²."""
const SQUARE_CM_PER_SQUARE_M = 1e4
"""Mole fraction per ppm, for pressure tables given in ppm."""
const MOLE_FRACTION_PER_PPM = 1e-6

## Instrument

"""Cross-track footprints of an OCO frame, numbered 1 through 8 (0 selects every footprint)."""
const OCO_FOOTPRINTS = 8
"""Largest accepted magnitude of an OCO sounding's spacecraft line-of-sight velocity in m/s."""
const MAX_SPACECRAFT_LOS_VELOCITY_M_S = 1e4
"""Largest accepted magnitude of an OCO sounding's solar relative velocity in m/s."""
const MAX_SOLAR_RELATIVE_VELOCITY_M_S = 3.5e4
"""
Divisor of the detector-polynomial coordinate per order: the archived OCO
continuum polynomial in pixel offset `x` uses `x·(x/1000)ⁿ⁻¹` for order `n`.
"""
const DETECTOR_POLYNOMIAL_PIXEL_SCALE = 1000
"""OCO band number of the O₂ A band; bands 2 and 3 are the weak and strong CO₂ bands."""
const OCO_O2_BAND = 1
"""OCO band numbers of the two gas bands (weak and strong CO₂)."""
const OCO_GAS_BANDS = (2, 3)
"""L1B detector quality flag value that marks a spatial-only anomaly."""
const OCO_SPATIAL_ONLY_FLAG = 2

## Numerical tolerances

"""Rounding allowance, in units of eps of the support bounds, of `check_spectral_support`."""
const SPECTRAL_SUPPORT_ULPS = 16
"""
Smallest node spacing of an interpolation grid relative to its mean spacing.
Bessel tangents divide node differences by the spacing, so near-duplicate
nodes would amplify rounding of the node values into the interpolant.
"""
const MIN_RELATIVE_NODE_SPACING = 1e-3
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
# (`src/retrieval/quick_potassium.jl`). They bound numerical work and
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

## Heritage values of the archived OCO processing (v42_4)
# These reproduce the archive on purpose. Where a modern value exists it is
# defined above and is not used in their place.

"""The first this many O₂ A-band pixels keep nominal noise under the spatial-only flag in the archived early-A-band SIF window."""
const ARCHIVE_EARLY_O2_SPATIAL_PIXELS = 100
"""Prior standard deviation of the log-continuum coefficients: the archive uses variance 10³⁰."""
const LOG_CONTINUUM_LINEAR_SIGMA = 1e15
"""Wet-to-dry mole fraction factor of the archived OCO atmosphere (CAtmosStateOCO.cpp)."""
const OCO_V42_4_WET_MOLE_FRACTION_FACTOR = 1.6068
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
"""Pressure (hPa) of the archived atmosphere's top interface."""
const ARCHIVE_TOP_EDGE_HPA = 0.0001
"""Equatorial surface gravity (m s⁻²) of the archived latitude-dependent gravity formula."""
const ARCHIVE_EQUATORIAL_GRAVITY_M_S2 = 9.780327
"""Coefficient of sin²(latitude) in the archived surface gravity."""
const ARCHIVE_GRAVITY_SIN2_LATITUDE = 5.3024e-3
"""Coefficient of sin²(2·latitude) in the archived surface gravity."""
const ARCHIVE_GRAVITY_SIN2_TWICE_LATITUDE = 5.8e-6
"""Equatorial Earth radius (m) of the archived gravity height correction."""
const ARCHIVE_EARTH_RADIUS_M = 6378137.0
"""Terms `a - b sin²(latitude)` dividing `ARCHIVE_EARTH_RADIUS_M` in the archived local radius."""
const ARCHIVE_EARTH_RADIUS_DIVISOR = (1.006803, 0.006706)
"""
Archived OCO air mass (Kasten–Young form): `1 / (cos z + a (b - z)^(-c))` with
`(a, b, c)` and the zenith angle `z` in degrees.
"""
const ARCHIVE_AIR_MASS_COEFFICIENTS = (0.50572, 96.07995, 1.6364)
"""Spike EOF score above which the archive inflates a detector's noise (SpikeEOF screening)."""
const ARCHIVE_SPIKE_EOF_SCORE_THRESHOLD = 6
"""Factor by which the archive inflates the noise of a spike-triggered detector."""
const ARCHIVE_SPIKE_EOF_NOISE_INFLATION = 1e6
"""Relative tolerance that recognizes the archive's inflated noise value."""
const SPIKE_EOF_INFLATION_RTOL = 1e-5
"""
A core channel corroborates K I emission only if its noise is below this
multiple of the sounding's typical noise, which excludes archive-inflated channels.
"""
const POTASSIUM_CLEAN_NOISE_RATIO = 1e5
"""IDP cloud screen (postProcessing_OCO2.py): O₂ ratio below which a sounding is cloudy (category 0)."""
const ARCHIVE_IDP_MIN_O2_RATIO = 0.9
"""IDP cloud screen: CO₂ and H₂O ratio intervals of the loose test (outside: category 1)."""
const ARCHIVE_IDP_LOOSE_CO2_RATIO = (0.98, 1.02)
const ARCHIVE_IDP_LOOSE_H2O_RATIO = (0.5, 1.5)
"""IDP cloud screen: CO₂ and H₂O ratio intervals of the strict test (category 2 or 3)."""
const ARCHIVE_IDP_STRICT_CO2_RATIO = (0.99, 1.01)
const ARCHIVE_IDP_STRICT_H2O_RATIO = (0.8, 1.2)
