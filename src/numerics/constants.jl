# Unit conversions used throughout the package. Physical and numerical
# constants of one component stay next to it; these are shared.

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
