# Continuum polynomial bases (Legendre, Chebyshev, monomial and the archived detector
# polynomial) and their evaluation.

"""Family of functions used to expand a spectral continuum."""
abstract type PolynomialBasis end
"""Legendre polynomials on the normalized wavelength interval."""
struct Legendre <: PolynomialBasis end
"""Chebyshev polynomials of the first kind on the normalized wavelength interval."""
struct Chebyshev <: PolynomialBasis end
"""Ordinary powers of normalized wavelength, starting with the constant one."""
struct Monomial <: PolynomialBasis end
"""Archived IDP powers in detector pixels, centered on the upper-middle selected pixel."""
struct DetectorPolynomial <: PolynomialBasis end

"""
    Polynomial(family, degree)

Include orders zero through `degree` of a continuum family. For example,
`Polynomial(Chebyshev(), 2)` fits the columns 1, x and 2x²−1.
Wavelength families use the midpoint and half-width of the nominal fit interval.
"""
struct Polynomial{B<:PolynomialBasis}
    basis::B
    degree::Int
    function Polynomial(basis::B, degree) where B<:PolynomialBasis
        degree isa Integer && !(degree isa Bool) && degree >= 0 ||
            throw(ArgumentError("polynomial degree must be a nonnegative integer"))
        new{B}(basis, degree)
    end
end

# Given orders n−1 and n, form order n+1. The fine-grid kernel emits all
# columns in a single pass, sharing the same solar and atmospheric samples.
@inline next_term(::Legendre,n,x,a,b) = ((2n+1)*x*b-n*a)/(n+1)
@inline next_term(::Chebyshev,n,x,a,b) = 2x*b-a
@inline next_term(::Monomial,n,x,a,b) = x*b
@inline next_term(::DetectorPolynomial,n,x,a,b) = (x/oftype(x,DETECTOR_POLYNOMIAL_PIXEL_SCALE))*b
# Each recurrence is linear in the two previous terms and enters x only as x·b,
# so its derivative recurs with the term derivatives da, db plus ∂/∂x at fixed a, b.
# A family with another recurrence defines its own method.
@inline next_term_derivative(family::PolynomialBasis,n,x,a,b,da,db) =
    next_term(family,n,x,da,db) + next_term(family,n,one(x),zero(x),b)

function basis_value(basis::PolynomialBasis,n,x)
    n == 0 && return one(x)
    a,b = one(x),x
    for k in 1:n-1
        a,b = b,next_term(basis,k,x,a,b)
    end
    return b
end
# Keep the historical rounding and scaling for archived detector polynomials.
basis_value(::DetectorPolynomial,n,x) = n == 0 ? one(x) : x*(x/oftype(x,DETECTOR_POLYNOMIAL_PIXEL_SCALE))^(n-1)
legendre(n,x) = basis_value(Legendre(),n,x)

basis_name(b::PolynomialBasis) = lowercase(string(nameof(typeof(b))))
basis_name(::DetectorPolynomial) = "detector"
"""Continuum polynomial families accepted by the recipe key `polynomial.basis`."""
const POLYNOMIAL_BASES = label_table(basis_name, (Legendre(), Chebyshev(), Monomial(), DetectorPolynomial()))
