# Unit conversions used throughout the package. Physical and numerical
# constants of one component stay next to it; these are shared.

"""Wavelength in nm per picometer of a fitted shift, calibration or potassium width state."""
const NANOMETERS_PER_PICOMETER = 0.001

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
