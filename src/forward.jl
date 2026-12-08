using LinearAlgebra: mul!


scale(::GasScale,x) = x
scale(::GasLogScale,x) = exp(x)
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

fine_order(::BeforeILS, degree) = degree
fine_order(::AfterILS, degree) = 0
@inline emitted(::SurfaceSIF,τ,m) = exp(-τ*m)
@inline emitted(::ApparentSIF,τ,m) = one(τ)
@inline emitted(::NoEmission,τ,m) = zero(τ)
# A design either shares one atmosphere across its sounding columns or stacks
# independently prepared soundings. Stacked inputs carry the sounding as their
# last axis. Their padded spectral grids record the length used by each sounding.
@inline at_sounding(x::AbstractVector,i,b) = x[i]
@inline at_sounding(x::AbstractMatrix,i,b) = x[i,b]
@inline at_sounding(x::AbstractMatrix,i,j,b) = x[i,j]
@inline at_sounding(x::AbstractArray{<:Any,3},i,j,b) = x[i,j,b]
@inline sounding_grid(grid::AbstractVector,::Nothing,b) = grid
@inline sounding_grid(grid::AbstractMatrix,lengths,b) = @inbounds view(grid,1:lengths[b],b)
@inline surface_depth(scheme, grid, ::Nothing, k, f, b, reflected_depth) = reflected_depth
@inline surface_depth(scheme, grid, depth, k, f, b, reflected_depth) = interpolant_value(scheme,grid,depth,k,f,b)
linear_emission(w) = w.fit_space isa RadianceSpace && !(w.emission isa NoEmission)
emission_count(w) = linear_emission(w) + !isnothing(w.potassium)
nlinear(w) = w.degree + 1 + emission_count(w)

kernel_line(::Nothing, ref, T) = nothing
kernel_line(k::PotassiumLine, ref, T) =
    PotassiumLine(T(k.center_nm-ref),T(k.gaussian_hwhm_nm),T(k.lorentz_hwhm_nm),k.plane)

"""
Complex probability function of the potassium Voigt line. The profile and its
analytic derivatives (`potassium_profile_derivatives`) both use it.
"""
const POTASSIUM_CPF = AA.LineShapes.HumlicekWeideman32()
# √ln2 converts a Gaussian half width to the Voigt argument scale, and
# √(ln2/π) normalizes the profile to unit area. Both are converted to the
# working precision at the call, so no Float64 arithmetic reaches a device.
const SQRT_LN2 = AA.Constants.SQRT_LN2
const VOIGT_NORMALIZATION = AA.Constants.SQRT_LN2_OVER_SQRT_PI

# The Voigt profile integrates to one in wavelength; its coefficient is radiance × nm.
@inline function potassium_profile(offset, gaussian, lorentz)
    ratio = oftype(gaussian,SQRT_LN2) * lorentz / gaussian
    return AA.LineShapes.voigt(POTASSIUM_CPF,offset,gaussian,ratio)
end
@inline potassium_basis(k::PotassiumLine,wavelength,τ,view,lorentz=k.lorentz_hwhm_nm) =
    potassium_profile(wavelength-k.center_nm,k.gaussian_hwhm_nm,lorentz) * emitted(k.plane,τ,view)

"""
    StateRow(row) / NoStateRow()

Row of an optional window state (shift, solar wavelength, potassium width,
relative SIF) in the group state matrix, or its absence. The type carries the
choice, so the kernels compile only the branch a window uses. `row` is an index
position and reaches the device as `Int32`.
"""
struct StateRow
    row::Int32
end
StateRow(row::Integer) = StateRow(Int32(row))
struct NoStateRow end
const OptionalStateRow = Union{StateRow,NoStateRow}

@inline state_value(r::StateRow,state,b) = state[r.row,b]

# Detector wavelength shift in nm; zero without a shift state.
@inline shift_nm(::NoStateRow,state,b,::Type{T}) where T = zero(T)
@inline shift_nm(r::StateRow,state,b,::Type{T}) where T = state_value(r,state,b)*T(NANOMETERS_PER_PICOMETER)

# Solar wavelength and its relative change δ; the unstretched wavelength without a solar state.
@inline solar_wavelength(::NoStateRow,kind,state,b,unstretched,center) = (unstretched,zero(unstretched))
@inline function solar_wavelength(r::StateRow,kind,state,b,unstretched,center)
    delta = solar_wavelength_delta(kind,state_value(r,state,b))
    # Preserve a small coordinate through subtraction of the reference wavelength.
    return muladd(delta,unstretched+center,unstretched), delta
end

# Lorentz half-width of the potassium line in nm: fixed, or the fitted state in pm.
@inline lorentz_width(k,::NoStateRow,state,b,::Type{T}) where T = k.lorentz_hwhm_nm
@inline lorentz_width(k,r::StateRow,state,b,::Type{T}) where T = state_value(r,state,b)*T(NANOMETERS_PER_PICOMETER)

"""
    add_optical_depth(term, τ, i, b, layers) -> τ

Add the vertical optical depth of one window state at fine sample `i` of
sounding `b` to `τ`. `layers` holds the gas coefficients, the state matrix and
the reflecting-layer edges, depths and curvatures. Terms that do not change the
optical depth return `τ`. A new optical-depth state defines a term (see
`depth_term`) and this method.
"""
@inline add_optical_depth(term,τ,i,b,layers) = τ
@inline add_optical_depth(t::GasTerm,τ,i,b,a) = muladd(at_sounding(a.coefficients,i,t.column,b),a.state[t.position,b],τ)
@inline add_optical_depth(t::LogGasTerm,τ,i,b,a) = muladd(at_sounding(a.coefficients,i,t.column,b),exp(a.state[t.position,b]),τ)
# A partial reflecting layer integrates the supplied within-layer quadratic;
# complete layers contribute their full τ.
@inline function add_optical_depth(t::PressureTerm,τ,i,b,a)
    p = a.state[t.position,b]
    for k in axes(a.layer_depth,2)
        lower, upper = at_sounding(a.edges,k,b), at_sounding(a.edges,k+1,b)
        fraction = clamp((p-lower)/(upper-lower),zero(τ),one(τ))
        τ += fraction * (at_sounding(a.layer_depth,i,k,b) + (fraction-one(τ))*at_sounding(a.curvature,i,k,b))
    end
    return τ
end
# Unrolled over the heterogeneous tuple of the window's optical-depth terms.
@inline add_optical_depths(::Tuple{},τ,i,b,a) = τ
@inline add_optical_depths(terms::Tuple,τ,i,b,a) =
    add_optical_depths(Base.tail(terms),add_optical_depth(first(terms),τ,i,b,a),i,b,a)

# τ is a dimensionless vertical optical depth: the fixed depth plus one
# contribution per optical-depth term of the window.
@kernel function optical_layers!(depth, fixed, coefficients, state, terms, edges, layer_depth, curvature)
    i,b = @index(Global,NTuple)
    depth[i,b] = add_optical_depths(terms,at_sounding(fixed,i,b),i,b,(; coefficients, state, edges, layer_depth, curvature))
end

# High-resolution radiance at λ (nm) is
# S(λ_sun) exp[-(m_sun + m_view) τ(λ_atm)] P(λ_atm) + F_ref f(λ_atm) T_emit.
# f is normalized at the SIF reporting wavelength. F_ref is in the scene's
# radiance units; T_emit = 1 for apparent SIF, exp(-m_view τ) for surface SIF.
# For a detector-space continuum we convolve the reflected beam once, then apply P.
@kernel function radiance_basis!(basis, λ, solar_grid, solar, solar_lengths, gas_grid, gas_lengths, depth, surface_optical_depth,
                                emission_grid, emission_shape,
                                columns, state, shift_row, solar_row, solar_state_kind, basis_family, order, sun_path, view_path,
                                telluric_factor, solar_factor, telluric_offset, solar_offset,
                                calibration_basis, calibration_indices,
                                grid_center_nm, half_width, plane, potassium, width_row, interpolant, jacobian)
    i,b = @index(Global,NTuple)
    j = columns[b]
    # All wavelength grids are centered before conversion to the working precision.
    shift = shift_nm(shift_row,state,b,eltype(basis))
    calibration_pm = zero(eltype(basis))
    for term in eachindex(calibration_indices)
        calibration_pm = muladd(calibration_basis[i,term],state[calibration_indices[term],b],calibration_pm)
    end
    observed = λ[i] + shift
    observed = muladd(eltype(basis)(NANOMETERS_PER_PICOMETER),calibration_pm,observed)
    atm_wavelength = (observed + telluric_offset[j]) / telluric_factor[j]
    unstretched = (observed + solar_offset[j]) / solar_factor[j]
    sun_wavelength, delta = solar_wavelength(solar_row,solar_state_kind,state,b,unstretched,grid_center_nm)
    gas = sounding_grid(gas_grid,gas_lengths,b)
    ka, fa = bracket(gas,atm_wavelength)
    τ = interpolant_value(interpolant,gas,depth,ka,fa,b)
    τ_surface = surface_depth(interpolant,gas,surface_optical_depth,ka,fa,b,τ)
    sun_grid = sounding_grid(solar_grid,solar_lengths,b)
    ks, fs = bracket(sun_grid,sun_wavelength)
    irradiance = interpolant_value(interpolant,sun_grid,solar,ks,fs,b)
    attenuation = exp(-τ * (sun_path[j] + view_path[j]))
    reflected = irradiance * attenuation
    basis[i,1,b] = reflected
    # Generate each polynomial term once on [-1,1] across the fit interval.
    x = atm_wavelength / half_width
    previous, current = one(x), x
    for n in 1:order
        basis[i,n+1,b] = reflected * current
        previous, current = current, next_term(basis_family,n,x,previous,current)
    end
    emission_at = emission_bracket(plane,emission_grid,atm_wavelength)
    emission_basis!(plane,basis,i,b,order,interpolant,emission_grid,emission_shape,emission_at,τ_surface,view_path[j])
    line_basis!(potassium,basis,i,b,state,width_row,atm_wavelength,τ_surface,view_path[j])
    # The analytic Jacobian reuses this sample's brackets and interpolated inputs.
    radiance_derivatives!(jacobian,i,b,j,
        (; gas, ka, fa, depth, surface_optical_depth, sun_grid, ks, fs, solar, emission_grid, emission_shape, emission_at,
           state, solar_state_kind, basis_family, order, sun_path, view_path, telluric_factor, solar_factor,
           calibration_basis, grid_center_nm, half_width, plane, potassium, width_row, interpolant,
           atm_wavelength, sun_wavelength, unstretched, delta, τ_surface, irradiance, attenuation, reflected))
end
# The emission-grid bracket of one sample, found once for its forward and
# Jacobian columns; none without emission.
@inline emission_bracket(plane,emission_grid,atm_wavelength) = bracket(emission_grid,atm_wavelength)
@inline emission_bracket(::NoEmission,emission_grid,atm_wavelength) = nothing
# The linear emission column of one sample; none without emission.
@inline function emission_basis!(plane,basis,i,b,order,interpolant,emission_grid,emission_shape,(k,f),τ_surface,view_path)
    basis[i,order+2,b] = interpolant_value(interpolant,emission_grid,emission_shape,k,f,b) * emitted(plane,τ_surface,view_path)
    return nothing
end
@inline emission_basis!(::NoEmission,basis,i,b,order,interpolant,emission_grid,emission_shape,emission_at,τ_surface,view_path) = nothing

# The potassium line column of one sample, with a fitted or fixed Lorentz width; none without a line.
@inline function line_basis!(potassium::PotassiumLine,basis,i,b,state,width_row,atm_wavelength,τ_surface,view_path)
    width_nm = lorentz_width(potassium,width_row,state,b,eltype(basis))
    basis[i,size(basis,2),b] = potassium_basis(potassium,atm_wavelength,τ_surface,view_path,width_nm)
    return nothing
end
@inline line_basis!(::Nothing,basis,i,b,state,width_row,atm_wavelength,τ_surface,view_path) = nothing

struct WindowDesign{A,W,C,E,T,K,F,B,S,I<:SpectralInterpolant,D<:Tuple,R1<:OptionalStateRow,R2<:OptionalStateRow,
                    R3<:OptionalStateRow,R4<:OptionalStateRow,P}
    arrays::A
    work::W
    nstates::Int
    basis_family::B
    order::Int
    depth_terms::D
    shift_row::R1
    solar_row::R2
    solar_state_kind::S
    width_row::R3
    relative_sif_row::R4
    grid_center_nm::T
    half_width::T
    placement::C
    plane::E
    potassium::K
    fit_space::F
    interpolant::I
    depth_workspace::P
end

# Native detector IDs preserve gaps even when some channels are masked.
historical_reference_pixel(w) = middle_detector_id(w.detector_ids)
# Index of the reference detector, where a detector polynomial's coordinate is zero.
middle_index(v) = length(v) ÷ 2 + 1
middle_detector_id(ids) = ids[middle_index(ids)]
continuum_coordinate(::PolynomialBasis,d,ids,i,half) = d[i]/half
continuum_coordinate(::DetectorPolynomial,d,ids,i,half) = eltype(d)(ids[i] - middle_detector_id(ids))
continuum_coordinate(family,w,i,half) = continuum_coordinate(family,w.d,w.detector_ids,i,half)

continuum_basis(w,half) = continuum_basis(w.w.polynomial,w.d,w.detector_ids,half)
function continuum_basis(polynomial::Polynomial,d,ids,half)
    family = polynomial.basis
    [basis_value(family,k,continuum_coordinate(family,d,ids,i,half)) for i in eachindex(d), k in 0:polynomial.degree]
end

function continuum_basis(polynomial::Polynomial{<:Union{Legendre,Chebyshev,Monomial,DetectorPolynomial}},
                         d::AbstractVector{T},ids,half::T) where {T<:Union{Float32,Float64}}
    family = polynomial.basis
    basis = Matrix{T}(undef,length(d),polynomial.degree+1)
    for (row,i) in enumerate(eachindex(d))
        x = continuum_coordinate(family,d,ids,i,half)
        for k in 0:polynomial.degree
            basis[row,k+1] = basis_value(family,k,x)
        end
    end
    return basis
end

window_design(w,ids,backend,cols) = window_design(w.transport,w,ids,backend,cols)

window_design(::NonScattering,w,ids,backend,cols) =
    nonscattering_design(w,ids,backend,design_response(backend,w),sounding_arrays(w,backend,cols),length(cols))

# These inputs follow each sounding's atmosphere, geometry and solar Doppler
# shift. Columns of one prepared window share its atmosphere and spectral grids.
function sounding_arrays(w,backend,cols)
    put(x) = to_backend(backend,x)
    surface_optical_depth = get(w,:surface_optical_depth,nothing)
    return (; abs_wl=put(w.abs_wl), abs_len=nothing, solar_wl=put(w.solar_wl), solar=put(w.solar), solar_len=nothing,
              fixed=put(w.fixed), coeff=put(w.coefficients),
              surface_optical_depth=isnothing(surface_optical_depth) ? nothing : put(surface_optical_depth),
              edges=put(w.edges), tot=put(w.pressure_depth), quad=put(w.curvature),
              sun=put(w.sun), view=put(w.view), tel=put(w.tel), sol=put(w.sol), toff=put(w.tel_offset), soff=put(w.sol_offset),
              cols=put(collect(cols)))
end

# Pad per-sounding spectra to a common length. Kernels read only each
# sounding's own samples; padded grid entries are never bracketed.
function stack_columns(::Type{T},columns) where T
    out = zeros(T,maximum(length,columns),length(columns))
    for (b,column) in pairs(columns)
        copyto!(view(out,1:length(column),b),column)
    end
    return out
end
function stack_layers(::Type{T},matrices,rows) where T
    out = zeros(T,rows,size(first(matrices),2),length(matrices))
    for (b,matrix) in pairs(matrices)
        copyto!(view(out,1:size(matrix,1),:,b),matrix)
    end
    return out
end

"""
Stack the sounding-specific inputs of single-sounding windows with one shared
detector sampling. Each sounding keeps its own absorption and solar grids,
layer optical depths, reflecting-boundary layers, air masses and Doppler factors.
"""
function stacked_sounding_arrays(ws::AbstractVector,backend)
    put(x) = to_backend(backend,x)
    w = first(ws)
    T = eltype(w.λ)
    nabs = maximum(v -> length(v.abs_wl),ws)
    single(field) = T[only(getfield(v,field)) for v in ws]
    surface = get(w,:surface_optical_depth,nothing)
    fixed, coeff = stacked_layer_sums([v.fixed for v in ws],[v.coefficients for v in ws],nabs,T,backend)
    return (; abs_wl=put(stack_columns(T,[v.abs_wl for v in ws])), abs_len=put([length(v.abs_wl) for v in ws]),
              solar_wl=put(stack_columns(T,[v.solar_wl for v in ws])), solar=put(stack_columns(T,[v.solar for v in ws])),
              solar_len=put([length(v.solar_wl) for v in ws]), fixed, coeff,
              surface_optical_depth=isnothing(surface) ? nothing : put(stack_columns(T,[v.surface_optical_depth for v in ws])),
              # Without a reflecting boundary these have zero layers per sounding.
              edges=put(stack_columns(T,[v.edges for v in ws])),
              tot=put(stack_layers(T,[v.pressure_depth for v in ws],nabs)),
              quad=put(stack_layers(T,[v.curvature for v in ws],nabs)),
              sun=put(single(:sun)), view=put(single(:view)), tel=put(single(:tel)), sol=put(single(:sol)),
              toff=put(single(:tel_offset)), soff=put(single(:sol_offset)), cols=put(collect(eachindex(ws))))
end

# Host layer optics are stacked and uploaded; deferred windows evaluate theirs on the device.
stacked_layer_sums(fixed,coefficients,rows,::Type{T},backend) where T =
    to_backend(backend,stack_columns(T,fixed)), to_backend(backend,stack_layers(T,coefficients,rows))
stacked_layer_sums(sums::AbstractVector{<:DeferredLayerSums},coefficients,rows,::Type{T},backend) where T =
    batched_layer_sums(sums,rows,T,backend)

"""The kind of a window's solar wavelength state, resolved from the state types (a stretch of one when absent)."""
solar_wavelength_kind() = SolarStretch()
solar_wavelength_kind(s::State{<:SolarWavelengthState},rest...) = s.kind
solar_wavelength_kind(s,rest...) = solar_wavelength_kind(rest...)

# Transport models with a stacked design also define `stackable(transport) = true`.
stacked_window_design(ws::AbstractVector,ids,backend,response) =
    stacked_window_design(first(ws).transport,ws,ids,backend,response)
stacked_window_design(::NonScattering,ws::AbstractVector,ids,backend,response) =
    nonscattering_design(first(ws),ids,backend,response,stacked_sounding_arrays(ws,backend),length(ws))

function nonscattering_design(w,ids,backend,response,sounding,nsounding)
    put(x) = to_backend(backend,x)
    pos(s) = only(findall(==(s.id),ids))
    fit_space = w.w.fit_space
    T = eltype(w.λ)
    half = T((w.w.range_nm[2]-w.w.range_nm[1])/2)
    calibration = filter(s -> s.kind isa WavelengthCalibration,w.states)
    calibration_basis = T[(x/half)^s.kind.order for x in w.λ, s in calibration]
    arrays = (;λ=put(w.λ),emission=put(w.emission),emission_wl=put(w.emission_wl),R=response,
        calibration_basis=put(calibration_basis),calibration_indices=put(Int[pos(s) for s in calibration]),
        post=put(continuum_basis(w,half)),sounding...)
    # Static tables are prepared once for the window's interpolation scheme.
    scheme = w.interpolant
    arrays = (; arrays..., solar=prepare_interpolant(scheme,arrays.solar_wl,arrays.solar_len,arrays.solar),
                emission=prepare_interpolant(scheme,arrays.emission_wl,nothing,arrays.emission),
                surface_optical_depth=prepare_optional(scheme,arrays.abs_wl,arrays.abs_len,arrays.surface_optical_depth))
    # Each solve constructs its own design and calls it sequentially for the same columns.
    # Both matrix views share their underlying buffers with the 3-D kernel layout.
    b = nsounding
    p = nlinear(w.w)
    order = fit_space isa LogRadianceSpace ? 0 : fine_order(w.w.continuum,w.w.degree)
    sources = order + 1 + emission_count(w.w)
    depth = similar(arrays.λ, size(arrays.abs_wl,1), b)
    fine = similar(arrays.λ, length(arrays.λ), sources, b)
    convolved = similar(arrays.λ, length(w.d), sources, b)
    detector = fit_space isa RadianceSpace && w.w.continuum isa BeforeILS ?
               convolved : similar(arrays.λ,length(w.d),p,b)
    if fit_space isa LogRadianceSpace
        detector .= reshape(arrays.post,size(arrays.post)...,1)
    end
    work = (; depth, fine, convolved, detector, fine_matrix=reshape(fine, length(w.λ), sources*b),
            convolved_matrix=reshape(convolved, length(w.d), sources*b))
    plane = linear_emission(w.w) ? w.w.emission : NoEmission()
    solar_kind = solar_wavelength_kind(w.states...)
    row(K) = optional_state_row(K,w.states,pos)
    WindowDesign(arrays,work,length(ids),w.w.polynomial.basis,order,window_terms(depth_term,w.states,pos),
                 row(Shift),row(SolarWavelengthState),solar_kind,row(PotassiumWidth),row(RelativeSIF),
                 eltype(w.λ)(w.ref),half,w.w.continuum,plane,kernel_line(w.w.potassium,w.ref,eltype(w.λ)),fit_space,
                 scheme,interpolant_workspace(scheme,depth))
end

"""
    optional_state_row(K, states, pos) -> StateRow or NoStateRow

Row of the window's state of kind `K`, parsed once when the design is built.
A window has at most one state of each optional kind.
"""
# Resolved from the state types, so the design type is inferred.
optional_state_row(::Type{K},states::Tuple,pos) where K = state_row(K,pos,states...)
optional_state_row(::Type{K},states,pos) where K = optional_state_row(K,Tuple(states),pos)
state_row(::Type{K},pos) where K = NoStateRow()
function state_row(::Type{K},pos,s::State{<:K},rest...) where K
    state_row(K,pos,rest...) isa NoStateRow || throw(ArgumentError("a window has more than one $K state"))
    return StateRow(pos(s))
end
state_row(::Type{K},pos,s,rest...) where K = state_row(K,pos,rest...)

struct TransportWindowDesign{E,R,W,P,C}
    evaluate!::E
    response::R
    work::W
    post::P
    placement::C
    nstates::Int
end

backend_response(backend,w) = backend_response(backend,w.w.instrument,w.R,w.λ,w.d)
backend_response(backend,instrument,R,λ,d) = to_backend(backend,R)
backend_response(::CPU,instrument,response::CachedNativeResponse,λ,d) = response.operator
backend_response(backend,instrument,response::CachedNativeResponse,λ,d) =
    backend_response(backend,instrument,response.matrix,λ,d)

design_response(backend,w) = design_response(backend,w.w.instrument,w.R,w.λ,w.d)
design_response(backend,instrument,R,λ,d) = backend_response(backend,instrument,R,λ,d)

convolve_response!(out,R,spectra) = mul!(out,R,spectra)

function window_design(transport::PreparedTransport,w,ids,backend,cols)
    T = eltype(w.λ)
    half = T((w.w.range_nm[2]-w.w.range_nm[1])/2)
    order = fine_order(w.w.continuum,w.w.degree)
    context = (; window=w.w, states=w.states, state_ids=ids, columns=cols,
                wavelength_nm=w.λ, solar_wavelength_nm=w.solar_wl, absorption_wavelength_nm=w.abs_wl,
                grid_center_nm=T(w.ref), half_width_nm=half, polynomial_order=order,
                solar=w.solar, sif_shape=w.emission,sif_wavelength_offset_nm=w.emission_wl, incident_airmass=w.sun, viewing_airmass=w.view,
                telluric_factor=w.tel, solar_factor=w.sol, telluric_offset_nm=w.tel_offset, solar_offset_nm=w.sol_offset,
                spectral_interpolant=w.interpolant)
    evaluate! = transport_evaluator(transport.model,transport.data,backend,context)
    λ = to_backend(backend,w.λ)
    ndetector, nfine, nsounding = length(w.d),length(w.λ),length(cols)
    ncolumns = order + 2 + emission_count(w.w)
    fine = similar(λ,nfine,ncolumns,nsounding)
    convolved = similar(λ,ndetector,ncolumns,nsounding)
    responses = view(convolved,:,1:ncolumns-1,:)
    detector = w.w.continuum isa BeforeILS ? responses : similar(λ,ndetector,nlinear(w.w),nsounding)
    work = (; fine, convolved=responses, detector, offset=view(convolved,:,ncolumns,:),
            fine_matrix=reshape(fine,nfine,ncolumns*nsounding),
            convolved_matrix=reshape(convolved,ndetector,ncolumns*nsounding))
    TransportWindowDesign(evaluate!,design_response(backend,w),work,to_backend(backend,continuum_basis(w,half)),
                          w.w.continuum,length(ids))
end

detector_basis!(work,post,::BeforeILS,::RadianceSpace) = work.convolved
function detector_basis!(work,post,::AfterILS,::RadianceSpace)
    @views work.detector[:,axes(post,2),:] .= work.convolved[:,1:1,:] .* reshape(post,size(post)...,1)
    for c in 2:size(work.convolved,2)
        @views work.detector[:,size(post,2)+c-1,:] .= work.convolved[:,c,:]
    end
    work.detector
end
detector_basis!(work,post,placement,::LogRadianceSpace) = work.detector

model_backend(::Array) = KA.CPU()
model_backend(x::Union{SubArray,Base.ReshapedArray}) = model_backend(parent(x))

(w::WindowDesign)(θ) = window_basis!(w,θ,nothing)

# `jacobian` is `nothing` for the design alone; see `WindowJacobian`.
function window_basis!(w::WindowDesign,θ,jacobian)
    a = w.arrays
    backend = model_backend(θ)
    work = w.work
    size(θ) == (w.nstates,size(work.depth,2)) || throw(DimensionMismatch("state matrix must match the prepared states and sounding columns"))
    depth = work.depth
    optical_layers!(backend)(depth,a.fixed,a.coeff,θ,w.depth_terms,a.edges,a.tot,a.quad;ndrange=size(depth))
    # Optical depths follow the states, so they are prepared at every evaluation,
    # into the workspace allocated with the design.
    prepared_depth = prepare_interpolant!(w.depth_workspace,w.interpolant,a.abs_wl,a.abs_len,depth)
    fine = work.fine
    radiance_basis!(backend)(fine,a.λ,a.solar_wl,a.solar,a.solar_len,a.abs_wl,a.abs_len,prepared_depth,a.surface_optical_depth,
        a.emission_wl,a.emission,a.cols,θ,
        w.shift_row,w.solar_row,w.solar_state_kind,w.basis_family,w.order,a.sun,a.view,a.tel,a.sol,a.toff,a.soff,
        a.calibration_basis,a.calibration_indices,
        w.grid_center_nm,w.half_width,w.plane,w.potassium,w.width_row,w.interpolant,jacobian;
        ndrange=(size(fine,1),size(fine,3)))
    convolve_response!(work.convolved_matrix, a.R, work.fine_matrix)
    detector_basis!(work,a.post,w.placement,w.fit_space)
end

function (w::TransportWindowDesign)(θ)
    work = w.work
    size(θ) == (w.nstates,size(work.fine,3)) || throw(DimensionMismatch("state matrix must match the prepared states and sounding columns"))
    w.evaluate!(work.fine,θ)
    convolve_response!(work.convolved_matrix,w.response,work.fine_matrix)
    detector_basis!(work,w.post,w.placement,RadianceSpace())
end

# Invalid trials give a nonfinite model on the affected detector.
@inline transmission_log(x) = log(ifelse(x > zero(x),x,oftype(x,NaN)))

affine_offset!(out,design,state,::RadianceSpace) = nothing
affine_offset!(out,design,state,::LogRadianceSpace) =
    (out .= transmission_log.(offset_radiance(view(design.work.convolved,:,1,:),design.relative_sif_row,state)); nothing)
# Reflected radiance plus the relative fluorescence offset of log-radiance fits,
# as a lazy broadcast; the reflected radiance alone without that state.
offset_radiance(reflected,::NoStateRow,state) = reflected
offset_radiance(reflected,r::StateRow,state) = Base.broadcasted(+,reflected,view(state,r.row:r.row,:))
affine_offset!(out,design::WindowDesign,state) = affine_offset!(out,design,state,design.fit_space)
affine_offset!(out,design::TransportWindowDesign,state) = (out .= design.work.offset)

requires_affine(w) = w.transport isa PreparedTransport || w.w.fit_space isa LogRadianceSpace

function ordered_states(group::Tuple)
    states = reduce((a,b) -> (a...,b...),map(w -> w.states,group);init=())
    # State IDs deduplicate at runtime. Keep the possible concrete state types
    # from the prepared windows even when the vector's length varies.
    element = Union{map(typeof,states)...}
    return unique!(s -> s.id,collect(element,states))
end

function ordered_states(group)
    return unique!(s -> s.id,State[s for w in group for s in w.states])
end

"""
    linear_terms(group)

The generated linear coefficients of `group` in solver order: per window, the
continuum polynomial orders, the linear emission amplitude, the potassium
line area and the detector offsets. Each term has its `name`, the product
label of its `kind` and the `window` that owns it.
"""
function linear_terms(group)
    terms = @NamedTuple{name::String,kind::String,window::String}[]
    for w in group
        id = w.w.id
        append!(terms,[(name="$id.P$k",kind="continuum_polynomial",window=id) for k in 0:w.w.degree])
        linear_emission(w.w) && push!(terms,(name="$id.sif",kind="emission",window=id))
        isnothing(w.w.potassium) || push!(terms,(name="$id.potassium_area",kind="potassium_area",window=id))
        append!(terms,((name="$id.$(offset.id)",kind="detector_offset",window=id) for offset in w.w.detector_offsets))
    end
    return terms
end

function layout(group)
    states = ordered_states(group)
    linear = [term.name for term in linear_terms(group)]
    any(s -> s.id in linear,states) && throw(ArgumentError("a state ID collides with a generated continuum or emission coefficient"))
    linear,states
end
window_designs(group,states,backend,cols) =
    window_designs(group,String[s.id for s in states],backend,cols)
window_designs(group,ids::Vector{String},backend,cols) = map(w->window_design(w,ids,backend,cols),group)

group_design(group,states,backend,cols;affine_offset=false) =
    group_design(window_designs(group,states,backend,cols),group,backend;affine_offset)

# Detector offsets depend only on the shared detector wavelengths of `group`.
detector_offset_shapes(group,backend) = map(group) do w
    isempty(w.w.detector_offsets) && return nothing
    to_backend(backend,eltype(w.d)[shape_at(o.shape,d) for d in w.detector_nm, o in w.w.detector_offsets])
end

# Write one window's detector basis, detector offsets and affine offset to the
# group design at row offset `r` and column offset `c`; return the next column.
function write_block!(D,block,offset,design,θ,r,c,affine_offset)
    n,p,_ = size(block)
    @views D[r+1:r+n,c+1:c+p,:] .= block
    if !isnothing(offset)
        nterms = size(offset,2)
        @views D[r+1:r+n,c+p+1:c+p+nterms,:] .= reshape(offset,n,nterms,1)
        p += nterms
    end
    if affine_offset
        affine_offset!(view(D,r+1:r+n,size(D,2),:),design,θ)
    end
    return c + p
end

function group_design(designs,group,backend;affine_offset=false)
    offsets = detector_offset_shapes(group,backend)
    function design!(D,θ)
        fill!(D,0)
        r,c = 0,0
        for (design,offset) in zip(designs,offsets)
            block = design(θ)
            c = write_block!(D,block,offset,design,θ,r,c,affine_offset)
            r += size(block,1)
        end
        D
    end
end

"""Simulate physical radiance for a fit group. Coefficients use the order printed by inspect."""
function simulate(scene::SpectralScene,coefficients,state;group=1,sounding=1)
    windows = scene.groups[group]
    linear,states = layout(windows)
    length(coefficients)==length(linear) && length(state)==length(states) || throw(DimensionMismatch("state layout"))
    T = eltype(first(windows).y)
    p = length(linear)
    D = zeros(T,sum(w->length(w.d),windows),p+1,1)
    # Subtract the fitted origins in Float64 before rounding to the working precision.
    fitted = T.(fitted_state(states,Float64.(state)))
    group_design(windows,states,CPU(),sounding:sounding;affine_offset=true)(D,reshape(fitted,:,1))
    modeled = @views D[:,1:p,1]*coefficients + D[:,end,1]
    r = 0
    for window in windows
        n = length(window.d)
        if window.w.fit_space isa LogRadianceSpace
            @views modeled[r+1:r+n] .= exp.(modeled[r+1:r+n])
        end
        r += n
    end
    modeled
end
