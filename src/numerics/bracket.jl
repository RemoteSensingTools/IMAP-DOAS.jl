# Interval search on spectral grids for interpolation inside the kernels.

# One bracket serves every component of an optical depth.
@inline function bracket(grid,x)
    n = length(grid)
    x <= grid[1] && return (1,zero(x))
    x >= grid[n] && return (n-1,one(x))
    # Uniform and nearly uniform spectral grids usually give the exact interval
    # in one step. Verify it against the stored knots before using the shortcut.
    position = ((x-grid[1])/(grid[n]-grid[1]))*(n-1)
    if 0 <= position < n-1
        i = 1 + unsafe_trunc(Int,position)
        if grid[i] <= x < grid[i+1]
            return i,(x-grid[i])/(grid[i+1]-grid[i])
        end
    end
    i,j = 1,n
    while j-i>1
        k = (i+j) >>> 1
        if grid[k] <= x
            i=k
        else
            j=k
        end
    end
    (i,(x-grid[i])/(grid[i+1]-grid[i]))
end
@inline lerp(a,b,f) = muladd(f,b-a,a)
