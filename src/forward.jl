using LinearAlgebra: mul!

scale(::GasScale,x) = x
scale(::GasLogScale,x) = exp(x)
function legendre(n,x)
    n == 0 && return one(x)
    a,b = one(x),x
    for k in 2:n
        a,b = b,((2k-1)*x*b-(k-1)*a)/k
    end
    b
end

# Linear interpolation shares brackets across all components of an optical depth.
@inline function bracket(grid,x)
    n = length(grid)
    x <= grid[1] && return (1,zero(x))
    x >= grid[n] && return (n-1,one(x))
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
fine_order(::BeforeILS, degree) = degree
fine_order(::AfterILS, degree) = 0
@inline emitted(::SurfaceSIF,τ,m) = exp(-τ*m)
@inline emitted(::ApparentSIF,τ,m) = one(τ)
@inline emitted(::NoEmission,τ,m) = zero(τ)
nlinear(w) = w.degree+1+!(w.emission isa NoEmission)

# τ is a dimensionless vertical optical depth. A partial reflecting layer integrates
# the supplied within-layer quadratic; complete layers contribute their full τ.
@kernel function optical_layers!(depth, fixed, coefficients, state, codes, indices,
                                edges, layer_depth, curvature, pressure_index)
    i,b = @index(Global,NTuple)
    τ = fixed[i]
    for j in eachindex(codes)
        if codes[j] == 1
            τ = muladd(coefficients[i,j],state[indices[j],b],τ)
        elseif codes[j] == 2
            τ = muladd(coefficients[i,j],exp(state[indices[j],b]),τ)
        end
    end
    if pressure_index != 0
        p = state[pressure_index,b]
        for k in axes(layer_depth,2)
            fraction = clamp((p-edges[k])/(edges[k+1]-edges[k]),zero(τ),one(τ))
            τ += fraction * (layer_depth[i,k] + (fraction-one(τ))*curvature[i,k])
        end
    end
    depth[i,b] = τ
end

# High-resolution radiance at λ (nm) is
# S(λ_sun) exp[-(m_sun + m_view) τ(λ_atm)] P(λ_atm) + F_ref f(λ_atm) T_emit.
# f is normalized at the SIF reporting wavelength. F_ref is in the scene's
# radiance units; T_emit = 1 for apparent SIF, exp(-m_view τ) for surface SIF.
# For a detector-space continuum we convolve the reflected beam once, then apply P.
@kernel function radiance_basis!(basis, λ, solar_grid, solar, gas_grid, depth, emission_shape,
                                columns, state, shift_index, order, sun_path, view_path,
                                telluric_factor, solar_factor, telluric_offset, solar_offset,
                                half_width, plane)
    i,b = @index(Global,NTuple)
    j = columns[b]
    # All wavelength grids are centered before conversion to the working precision.
    shift_nm = shift_index == 0 ? zero(eltype(basis)) : state[shift_index,b]*eltype(basis)(0.001)
    observed = λ[i] + shift_nm
    atm_wavelength = (observed + telluric_offset[j]) / telluric_factor[j]
    sun_wavelength = (observed + solar_offset[j]) / solar_factor[j]
    k, f = bracket(gas_grid,atm_wavelength)
    τ = lerp(depth[k,b],depth[k+1,b],f)
    k, f = bracket(solar_grid,sun_wavelength)
    irradiance = lerp(solar[k],solar[k+1],f)
    reflected = irradiance * exp(-τ * (sun_path[j] + view_path[j]))
    basis[i,1,b] = reflected
    # Generate each Legendre term once on [-1,1] across the fit interval.
    x = atm_wavelength / half_width
    previous, current = one(x), x
    for n in 1:order
        basis[i,n+1,b] = reflected * current
        previous, current = current, ((2n+1)*x*current - n*previous)/(n+1)
    end
    if !(plane isa NoEmission)
        k, f = bracket(λ,atm_wavelength)
        basis[i,end,b] = lerp(emission_shape[k],emission_shape[k+1],f) * emitted(plane,τ,view_path[j])
    end
end
gascode(::GasScale) = 1
gascode(::GasLogScale) = 2
gascode(::StateKind) = 0

struct WindowDesign{A,W,C,E,T}
    arrays::A
    work::W
    nstates::Int
    order::Int
    shift_index::Int
    pressure_index::Int
    half_width::T
    placement::C
    plane::E
end

function window_design(w,ids,backend,cols)
    put(x) = to_backend(backend,x)
    pos(s) = only(findall(==(s.id),ids))
    position(K) = sum((pos(s) for s in w.states if s.kind isa K);init=0)
    arrays = (;λ=put(w.λ),solar_wl=put(w.solar_wl),solar=put(w.solar),abs_wl=put(w.abs_wl),
        emission=put(w.emission),R=put(w.R),fixed=put(w.fixed),coeff=put(w.coefficients),
        codes=put(Int[gascode(s.kind) for s in w.states]),indices=put(Int[pos(s) for s in w.states]),
        edges=put(w.edges),tot=put(w.pressure_depth),quad=put(w.curvature),sun=put(w.sun),
        view=put(w.view),tel=put(w.tel),sol=put(w.sol),toff=put(w.tel_offset),soff=put(w.sol_offset),
        cols=put(collect(cols)),post=put([legendre(k,x/eltype(w.d)((w.w.range_nm[2]-w.w.range_nm[1])/2)) for x in w.d,k in 0:w.w.degree]))
    half = eltype(w.λ)((w.w.range_nm[2]-w.w.range_nm[1])/2)
    # Each solve constructs its own design and calls it sequentially for the same columns.
    # Both matrix views share their underlying buffers with the 3-D kernel layout.
    b = length(cols)
    p = nlinear(w.w)
    order = fine_order(w.w.continuum,w.w.degree)
    sources = order + 1 + !(w.w.emission isa NoEmission)
    depth = similar(arrays.λ, length(arrays.abs_wl), b)
    fine = similar(arrays.λ, length(arrays.λ), sources, b)
    convolved = similar(arrays.λ, length(w.d), sources, b)
    detector = w.w.continuum isa BeforeILS ? convolved : similar(arrays.λ,length(w.d),p,b)
    work = (; depth, fine, convolved, detector, fine_matrix=reshape(fine, length(w.λ), sources*b),
            convolved_matrix=reshape(convolved, length(w.d), sources*b))
    WindowDesign(arrays,work,length(ids),order,position(Shift),position(ReflectorPressure),
                 half,w.w.continuum,w.w.emission)
end
detector_basis!(work,post,::BeforeILS,plane) = work.convolved
function detector_basis!(work,post,::AfterILS,plane)
    @views work.detector[:,axes(post,2),:] .= work.convolved[:,1:1,:] .* reshape(post,size(post)...,1)
    if !(plane isa NoEmission)
        @views work.detector[:,end,:] .= work.convolved[:,end,:]
    end
    work.detector
end

model_backend(::Array) = KA.CPU()
model_backend(x::Union{SubArray,Base.ReshapedArray}) = model_backend(parent(x))

function (w::WindowDesign)(θ)
    a = w.arrays
    backend = model_backend(θ)
    work = w.work
    size(θ) == (w.nstates,size(work.depth,2)) || throw(DimensionMismatch("state matrix must match the prepared states and sounding columns"))
    depth = work.depth
    optical_layers!(backend)(depth,a.fixed,a.coeff,θ,a.codes,a.indices,a.edges,a.tot,a.quad,w.pressure_index;ndrange=size(depth))
    fine = work.fine
    radiance_basis!(backend)(fine,a.λ,a.solar_wl,a.solar,a.abs_wl,depth,a.emission,a.cols,θ,
        w.shift_index,w.order,a.sun,a.view,a.tel,a.sol,a.toff,a.soff,w.half_width,w.plane;
        ndrange=(size(fine,1),size(fine,3)))
    mul!(work.convolved_matrix, a.R, work.fine_matrix)
    detector_basis!(work,a.post,w.placement,w.plane)
end

function layout(group)
    states = Tuple(unique(s->s.id,[s for w in group for s in w.states]))
    linear = String[]
    for w in group
        append!(linear,["$(w.w.id).P$k" for k in 0:w.w.degree])
        w.w.emission isa NoEmission || push!(linear,"$(w.w.id).sif")
    end
    linear,states
end
function group_design(group,states,backend,cols)
    ids = [s.id for s in states]
    designs = map(w->window_design(w,ids,backend,cols),group)
    function design!(D,θ)
        fill!(D,0)
        r,c = 0,0
        for design in designs
            block = design(θ)
            n,p,_ = size(block)
            @views D[r+1:r+n,c+1:c+p,:] .= block
            r += n
            c += p
        end
        D
    end
end

"""Simulate one independent or jointly fitted group. Coefficients use the order printed by inspect."""
function simulate(scene::SpectralScene,coefficients,state;group=1,sounding=1)
    windows = scene.groups[group]
    linear,states = layout(windows)
    length(coefficients)==length(linear) && length(state)==length(states) || throw(DimensionMismatch("state layout"))
    T = eltype(first(windows).y)
    D = zeros(T,sum(w->length(w.d),windows),length(linear),1)
    group_design(windows,states,CPU(),sounding:sounding)(D,reshape(T.(state),:,1))
    D[:,:,1]*coefficients
end
