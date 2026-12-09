# Interpolation of tabulated spectra to the sample wavelengths of the forward model.
#
# A scheme is a type. It owns three functions, selected by dispatch:
#   prepare_interpolant(scheme, grid, lengths, values) -> prepared
#   interpolant_value(scheme, grid, prepared, k, f, b)
#   interpolant_slope(scheme, grid, prepared, k, f, x, b)
# and the trait `stencil_reach(scheme)`. A scheme with precomputed coefficients
# also defines `interpolant_workspace(scheme, values)` and
# `prepare_interpolant!(workspace, scheme, grid, lengths, values)`, which the
# forward model calls for the optical depths at every evaluation. `bracket(grid, x)` supplies the node
# index `k` and fraction `f`; `b` selects the sounding of stacked values. The
# forward kernels evaluate only prepared values, so a scheme with precomputed
# coefficients (such as a C2 spline) adds its preparation methods and
# needs no change to the kernels or their callers. `interpolation_name` names a
# scheme in products; registering it in `SPECTRAL_INTERPOLANTS` lets recipes
# select it.

"""
    SpectralInterpolant

Interpolation scheme of the optical depths, solar spectrum, emission shape and
surface optical depth, all evaluated at shifted or stretched wavelengths. A
scheme defines [`prepare_interpolant`](@ref IMAPDOAS.prepare_interpolant),
[`interpolant_value`](@ref IMAPDOAS.interpolant_value),
[`interpolant_slope`](@ref IMAPDOAS.interpolant_slope) and
[`stencil_reach`](@ref IMAPDOAS.stencil_reach). Recipes select one with the
top-level `spectral_interpolation` key.
"""
abstract type SpectralInterpolant end

"""
    LinearInterpolant()

Linear interpolation between adjacent nodes. Its slope is that of the
interpolant smoothed over one node spacing (see `interpolant_slope`), because
the exact slope jumps at every node. The finite-difference golden reference
uses this scheme.
"""
struct LinearInterpolant <: SpectralInterpolant end

"""
    CatmullRomInterpolant()

Local cubic Hermite interpolation: on the bracket `[k, k+1]` it uses the node
values `k-1` to `k+2`. The tangent at a node is the slope of the parabola
through it and its two neighbours (the Bessel tangent), which on a uniform
grid is the Catmull–Rom tangent. It passes through every node, reproduces
quadratics, is continuously differentiable on any strictly increasing grid,
and its slope is the exact derivative of the interpolated value. The default.
"""
struct CatmullRomInterpolant <: SpectralInterpolant end

"""Name of an interpolation scheme in recipes and products; the type name unless a scheme defines one."""
interpolation_name(scheme::SpectralInterpolant) = string(nameof(typeof(scheme)))
interpolation_name(::LinearInterpolant) = "linear"
interpolation_name(::CatmullRomInterpolant) = "catmull_rom"

"""Interpolation schemes accepted by the recipe key `spectral_interpolation`."""
const SPECTRAL_INTERPOLANTS = Dict(interpolation_name(s) => s for s in (LinearInterpolant(),CatmullRomInterpolant()))

"""Interpolation scheme of a recipe without `spectral_interpolation`."""
const DEFAULT_SPECTRAL_INTERPOLANT = CatmullRomInterpolant()

# ABSCO table lookup in wavenumber. This is a separate step from
# `spectral_interpolation`: AtmosphericAbsorption fills the absorption grid
# from the table nodes with the selected stencil, and the spectral interpolant
# then carries those optical depths to the shifted sample wavelengths.
"""Name of an ABSCO spectral interpolation scheme in recipes and products."""
absco_interpolation_name(scheme::AA.AbstractSpectralInterpolation) = string(nameof(typeof(scheme)))
absco_interpolation_name(::AA.LinearSpectralInterpolation) = "linear"
absco_interpolation_name(::AA.CatmullRomSpectralInterpolation) = "catmull_rom"

"""ABSCO spectral interpolation schemes accepted by the recipe key `absco_interpolation`."""
const ABSCO_INTERPOLATIONS = Dict(absco_interpolation_name(s) => s
                                  for s in (AA.LinearSpectralInterpolation(),AA.CatmullRomSpectralInterpolation()))

"""ABSCO spectral interpolation of a recipe without `absco_interpolation`."""
const DEFAULT_ABSCO_INTERPOLATION = AA.CatmullRomSpectralInterpolation()

"""
    prepare_interpolant(scheme, grid, lengths, values) -> prepared

Values in the form `interpolant_value` evaluates. The nodes run along the
first dimension of `values`; further dimensions hold soundings, or columns
(states or layers) and soundings. With `lengths === nothing`, `grid` is one
vector of nodes for every column. Otherwise the soundings are stacked: `grid`
is a padded matrix, and sounding `b` (the last index of `values`) uses the
nodes `grid[1:lengths[b], b]`; values beyond them are padding and must not
enter the preparation.

The analytic Jacobian interpolates node derivatives of the optical depth with
the same scheme, which is exact when the preparation and the interpolated
value are linear in the node values. Linear and Catmull–Rom interpolation
evaluate the node values themselves and return `values` without a copy.
"""
prepare_interpolant(::Union{LinearInterpolant,CatmullRomInterpolant},grid,lengths,values) = values

"""
    interpolant_workspace(scheme, values) -> workspace

Storage that [`prepare_interpolant!`](@ref IMAPDOAS.prepare_interpolant!)
fills for `values` of this shape, allocated once when a design is built. A
scheme whose preparation evaluates the node values themselves needs none
(`nothing`, the default); a scheme with precomputed coefficients returns
arrays like `values` on the same backend.
"""
interpolant_workspace(scheme::SpectralInterpolant,values) = nothing

"""
    prepare_interpolant!(workspace, scheme, grid, lengths, values) -> prepared

`prepare_interpolant` into the storage of `interpolant_workspace(scheme,
values)`, for tables that change at every evaluation, such as the optical
depths. It must not allocate. Without a workspace it is `prepare_interpolant`.
"""
prepare_interpolant!(::Nothing,scheme::SpectralInterpolant,grid,lengths,values) =
    prepare_interpolant(scheme,grid,lengths,values)

# Optional tables, such as the surface optical depth, stay `nothing`.
prepare_optional(scheme,grid,lengths,::Nothing) = nothing
prepare_optional(scheme,grid,lengths,values) = prepare_interpolant(scheme,grid,lengths,values)

"""
    stencil_reach(scheme) -> (left, right)

Nodes read to the left of `k` and to the right of `k` for a sample in the
bracket `[k, k+1]`, by the value or the slope. Every interpolation grid must
keep this many nodes beyond its spectral support (`check_spectral_support`):
the solar grids IMAP-DOAS builds are padded by it, and supplied solar,
absorption and emission grids are checked for it, so no sample reaches held
grid-end values.
"""
stencil_reach(::LinearInterpolant) = (1,2)        # the smoothed slope reads both neighbouring brackets
stencil_reach(::CatmullRomInterpolant) = (1,2)

"""
    interpolant_value(scheme, grid, prepared, k, f, b)

Interpolated value in the bracket `(k, f)` of `grid` for sounding `b`.
"""
@inline interpolant_value(::LinearInterpolant,grid,values,k,f,b) = lerp(at_sounding(values,k,b),at_sounding(values,k+1,b),f)

# Hermite cubic on [k, k+1] with Bessel tangents in node units of the bracket:
# value = p0 + f*(m0 + f*(c2 + f*c3)). The tangent at a node blends the slopes
# of its two brackets, each weighted by the other bracket's width. Beyond an end
# node the value is held, so the missing bracket has zero difference and, by
# convention, the width of the bracket inside: the end tangent is then half the
# end bracket's slope, as with Catmull–Rom tangents of a clamped neighbour.
@inline function catmull_rom_coefficients(grid,values,k,b)
    n = length(grid)
    p0, p1 = at_sounding(values,k,b), at_sounding(values,k+1,b)
    h = grid[k+1]-grid[k]
    d = p1-p0
    left, right = k > 1, k+1 < n
    h_left = left ? grid[k]-grid[k-1] : h
    h_right = right ? grid[k+2]-grid[k+1] : h
    d_left = left ? p0-at_sounding(values,k-1,b) : zero(d)
    d_right = right ? at_sounding(values,k+2,b)-p1 : zero(d)
    m0 = muladd(h_left,d,(h/h_left)*h*d_left)/(h_left+h)
    m1 = muladd(h_right,d,(h/h_right)*h*d_right)/(h+h_right)
    return p0, m0, 3d-2m0-m1, m0+m1-2d
end
@inline function interpolant_value(::CatmullRomInterpolant,grid,values,k,f,b)
    p0, m0, c2, c3 = catmull_rom_coefficients(grid,values,k,b)
    return muladd(f,muladd(f,muladd(f,c3,c2),m0),p0)
end

# Slope of the linear interpolant on the bracket `k`.
@inline interval_slope(grid,values,k,b) =
    (at_sounding(values,k+1,b)-at_sounding(values,k,b))/(grid[k+1]-grid[k])

# Bracket fraction of `x`, continued linearly beyond the grid ends.
@inline function continued_fraction(grid,f,x)
    n = length(grid)
    return x < grid[1] ? (x-grid[1])/(grid[2]-grid[1]) :
           x > grid[n] ? one(f)+(x-grid[n])/(grid[n]-grid[n-1]) : f
end

"""
    interpolant_slope(scheme, grid, prepared, k, f, x, b)

Wavelength derivative used by the analytic Jacobian at `x`, bracketed as
`(k, f)` by `bracket`.

For [`CatmullRomInterpolant`](@ref) it is the exact derivative of
`interpolant_value`, and zero outside the grid, where the value is held.

For [`LinearInterpolant`](@ref) it is the exact slope of the interpolant
smoothed with a box of one node spacing (a quadratic B-spline): with the
fraction `u` of `x` in its bracket, the bracket slope blended with the left
neighbour's slope by weight `1/2 - u` for `u < 1/2` and with the right
neighbour's by `u - 1/2` for `u > 1/2`. It is continuous, equals the mean of
both adjacent slopes on a node and the bracket slope at its centre. The exact
slope of the linear interpolant jumps at every node, which makes Gauss–Newton
steps on a shift alternate across nodes where absorption and sample grids
coincide. Beyond the grid, where the value is held, the slope of the missing
bracket is zero and `u` continues linearly, so the slope falls to zero half a
node spacing beyond the end node.
"""
@inline function interpolant_slope(::LinearInterpolant,grid,values,k,f,x,b)
    n = length(grid)
    half = one(f)/2
    u = continued_fraction(grid,f,x)
    slope = interval_slope(grid,values,k,b)
    if u < half
        weight = min(half-u,one(f))
        neighbour = k > 1 ? interval_slope(grid,values,k-1,b) : zero(slope)
    else
        weight = min(u-half,one(f))
        neighbour = k+1 < n ? interval_slope(grid,values,k+1,b) : zero(slope)
    end
    return muladd(weight,neighbour-slope,slope)
end
@inline function interpolant_slope(::CatmullRomInterpolant,grid,values,k,f,x,b)
    _, m0, c2, c3 = catmull_rom_coefficients(grid,values,k,b)
    inside = grid[1] <= x <= grid[length(grid)]
    slope = muladd(f,muladd(3f,c3,2c2),m0)/(grid[k+1]-grid[k])
    return ifelse(inside,slope,zero(slope))
end
