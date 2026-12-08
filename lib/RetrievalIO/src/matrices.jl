# Symmetric matrices (covariances) per row are stored as their packed lower
# triangle: element (i, j), i ≥ j, at position i(i-1)/2 + j (one-based).
# This is row-major lower-triangle order, the order of NumPy's
# `np.tril_indices(n)`, and equally column-major upper-triangle order:
#
#     (1,1), (2,1), (2,2), (3,1), (3,2), (3,3), …
#
# NumPy: `i, j = np.tril_indices(n); A = np.empty((n, n)); A[i, j] = v; A[j, i] = v`.

"""Number of stored elements of a packed symmetric `n × n` matrix: `n(n+1)/2`."""
packed_length(n::Integer) = n * (n + 1) ÷ 2

"""
    packed_index(i, j)

One-based position of element `(i, j)` (`i ≥ j ≥ 1`) in the packed lower
triangle: `i(i-1)/2 + j`.
"""
function packed_index(i::Integer, j::Integer)
    i >= j >= 1 || throw(ArgumentError("packed_index needs i ≥ j ≥ 1, got ($i, $j)"))
    return i * (i - 1) ÷ 2 + j
end

"""
    pack_lower!(dest, A) -> dest

Store the lower triangle of the square matrix `A` in `dest` (length
`packed_length(size(A, 1))`), in [`packed_index`](@ref) order.
"""
function pack_lower!(dest::AbstractVector, A::AbstractMatrix)
    n = checksquare(A)
    length(dest) == packed_length(n) ||
        throw(DimensionMismatch("packed storage of a $n×$n matrix has $(packed_length(n)) elements, got $(length(dest))"))
    k = firstindex(dest)
    for i in 1:n, j in 1:i
        dest[k] = A[i, j]
        k += 1
    end
    return dest
end

"""
    unpack_lower(v) -> Matrix

The full symmetric matrix whose packed lower triangle is `v`; `n` follows from
`length(v) = n(n+1)/2` (any other length is an error).
"""
function unpack_lower(v::AbstractVector{T}) where {T}
    n = packed_order(length(v))
    A = Matrix{T}(undef, n, n)
    for i in 1:n, j in 1:i
        A[i, j] = A[j, i] = v[firstindex(v)+packed_index(i, j)-1]
    end
    return A
end

"""Order `n` of a packed matrix with `m` stored elements, or an error if `m` is not triangular."""
function packed_order(m::Integer)
    n = (isqrt(8m + 1) - 1) ÷ 2
    packed_length(n) == m || throw(DimensionMismatch("$m elements are not the packed triangle of a square matrix"))
    return n
end

function checksquare(A::AbstractMatrix)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("matrix is $(size(A, 1))×$(size(A, 2)), not square"))
    return size(A, 1)
end
