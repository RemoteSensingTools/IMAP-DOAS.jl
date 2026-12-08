using LinearAlgebra: mul!

scale(::GasScale,x) = x
scale(::GasLogScale,x) = exp(x)
# Linear interpolation shares brackets across all components of an optical depth.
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
@inline surface_depth(::Nothing, k, f, reflected_depth) = reflected_depth
@inline surface_depth(depth::AbstractVector, k, f, reflected_depth) = lerp(depth[k],depth[k+1],f)
linear_emission(w) = w.fit_space isa RadianceSpace && !(w.emission isa NoEmission)
emission_count(w) = linear_emission(w) + !isnothing(w.potassium)
nlinear(w) = w.degree + 1 + emission_count(w)

kernel_line(::Nothing, ref, T) = nothing
kernel_line(k::PotassiumLine, ref, T) =
    PotassiumLine(T(k.center_nm-ref),T(k.gaussian_hwhm_nm),T(k.lorentz_hwhm_nm),k.plane)

# The Voigt profile integrates to one in wavelength; its coefficient is radiance × nm.
@inline function potassium_profile(offset, gaussian, lorentz)
    ratio = oftype(gaussian,sqrt(log(2))) * lorentz / gaussian
    return AA.LineShapes.voigt(AA.LineShapes.HumlicekWeideman32(),offset,gaussian,ratio)
end
@inline potassium_basis(k::PotassiumLine,wavelength,τ,view,lorentz=k.lorentz_hwhm_nm) =
    potassium_profile(wavelength-k.center_nm,k.gaussian_hwhm_nm,lorentz) * emitted(k.plane,τ,view)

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
@kernel function radiance_basis!(basis, λ, solar_grid, solar, gas_grid, depth, surface_optical_depth, emission_grid, emission_shape,
                                columns, state, shift_index, solar_stretch_index, solar_state_kind, basis_family, order, sun_path, view_path,
                                telluric_factor, solar_factor, telluric_offset, solar_offset,
                                calibration_basis, calibration_indices,
                                grid_center_nm, half_width, plane, potassium, width_index)
    i,b = @index(Global,NTuple)
    j = columns[b]
    # All wavelength grids are centered before conversion to the working precision.
    shift_nm = shift_index == 0 ? zero(eltype(basis)) : state[shift_index,b]*eltype(basis)(0.001)
    calibration_pm = zero(eltype(basis))
    for term in eachindex(calibration_indices)
        calibration_pm = muladd(calibration_basis[i,term],state[calibration_indices[term],b],calibration_pm)
    end
    observed = λ[i] + shift_nm
    observed = muladd(eltype(basis)(0.001),calibration_pm,observed)
    atm_wavelength = (observed + telluric_offset[j]) / telluric_factor[j]
    sun_wavelength = (observed + solar_offset[j]) / solar_factor[j]
    if solar_stretch_index != 0
        delta = solar_wavelength_delta(solar_state_kind,state[solar_stretch_index,b])
        # Preserve a small coordinate through subtraction of the reference wavelength.
        sun_wavelength = muladd(delta,sun_wavelength+grid_center_nm,sun_wavelength)
    end
    k, f = bracket(gas_grid,atm_wavelength)
    τ = lerp(depth[k,b],depth[k+1,b],f)
    τ_surface = surface_depth(surface_optical_depth,k,f,τ)
    k, f = bracket(solar_grid,sun_wavelength)
    irradiance = lerp(solar[k],solar[k+1],f)
    reflected = irradiance * exp(-τ * (sun_path[j] + view_path[j]))
    basis[i,1,b] = reflected
    # Generate each polynomial term once on [-1,1] across the fit interval.
    x = atm_wavelength / half_width
    previous, current = one(x), x
    for n in 1:order
        basis[i,n+1,b] = reflected * current
        previous, current = current, next_term(basis_family,n,x,previous,current)
    end
    if !(plane isa NoEmission)
        k, f = bracket(emission_grid,atm_wavelength)
        basis[i,order+2,b] = lerp(emission_shape[k],emission_shape[k+1],f) * emitted(plane,τ_surface,view_path[j])
    end
    if !isnothing(potassium)
        width_nm = width_index == 0 ? potassium.lorentz_hwhm_nm : state[width_index,b]*eltype(basis)(0.001)
        basis[i,end,b] = potassium_basis(potassium,atm_wavelength,τ_surface,view_path[j],width_nm)
    end
end
gascode(::GasScale) = 1
gascode(::ArchivedOCOSubcolumn) = 1
gascode(::ProfileMode) = 1
gascode(::GasLogScale) = 2
gascode(::StateKind) = 0

struct WindowDesign{A,W,C,E,T,K,F,B,S}
    arrays::A
    work::W
    nstates::Int
    basis_family::B
    order::Int
    shift_index::Int
    solar_stretch_index::Int
    solar_state_kind::S
    pressure_index::Int
    width_index::Int
    relative_sif_index::Int
    grid_center_nm::T
    half_width::T
    placement::C
    plane::E
    potassium::K
    fit_space::F
end

# Native detector IDs preserve gaps even when some channels are masked.
historical_reference_pixel(w) = middle_detector_id(w.detector_ids)
middle_detector_id(ids) = ids[length(ids) ÷ 2 + 1]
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

function window_design(::NonScattering,w,ids,backend,cols)
    put(x) = to_backend(backend,x)
    pos(s) = only(findall(==(s.id),ids))
    function position(::Type{K}) where K
        index = 0
        for s in w.states
            s.kind isa K && (index += pos(s))
        end
        return index
    end
    fit_space = w.w.fit_space
    T = eltype(w.λ)
    half = T((w.w.range_nm[2]-w.w.range_nm[1])/2)
    calibration = filter(s -> s.kind isa WavelengthCalibration,w.states)
    calibration_basis = T[(x/half)^s.kind.order for x in w.λ, s in calibration]
    surface_optical_depth = get(w,:surface_optical_depth,nothing)
    codes = map(s -> gascode(s.kind),w.states)
    arrays = (;λ=put(w.λ),solar_wl=put(w.solar_wl),solar=put(w.solar),abs_wl=put(w.abs_wl),
        emission=put(w.emission),emission_wl=put(w.emission_wl),R=design_response(backend,w),fixed=put(w.fixed),coeff=put(w.coefficients),
        surface_optical_depth=isnothing(surface_optical_depth) ? nothing : put(surface_optical_depth),
        codes=put(collect(Int,codes)),indices=put(Int[pos(s) for s in w.states]),
        edges=put(w.edges),tot=put(w.pressure_depth),quad=put(w.curvature),sun=put(w.sun),
        view=put(w.view),tel=put(w.tel),sol=put(w.sol),toff=put(w.tel_offset),soff=put(w.sol_offset),
        calibration_basis=put(calibration_basis),calibration_indices=put(Int[pos(s) for s in calibration]),
        cols=put(collect(cols)),post=put(continuum_basis(w,half)))
    # Each solve constructs its own design and calls it sequentially for the same columns.
    # Both matrix views share their underlying buffers with the 3-D kernel layout.
    b = length(cols)
    p = nlinear(w.w)
    order = fit_space isa LogRadianceSpace ? 0 : fine_order(w.w.continuum,w.w.degree)
    sources = order + 1 + emission_count(w.w)
    depth = similar(arrays.λ, length(arrays.abs_wl), b)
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
    solar_index = findfirst(s -> s.kind isa SolarWavelengthState, w.states)
    solar_kind = isnothing(solar_index) ? SolarStretch() : w.states[solar_index].kind
    WindowDesign(arrays,work,length(ids),w.w.polynomial.basis,order,position(Shift),position(SolarWavelengthState),
                 solar_kind,position(ReflectorPressure),
                 position(PotassiumWidth),position(RelativeSIF),eltype(w.λ)(w.ref),half,
                 w.w.continuum,plane,kernel_line(w.w.potassium,w.ref,eltype(w.λ)),fit_space)
end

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
                telluric_factor=w.tel, solar_factor=w.sol, telluric_offset_nm=w.tel_offset, solar_offset_nm=w.sol_offset)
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

function (w::WindowDesign)(θ)
    a = w.arrays
    backend = model_backend(θ)
    work = w.work
    size(θ) == (w.nstates,size(work.depth,2)) || throw(DimensionMismatch("state matrix must match the prepared states and sounding columns"))
    depth = work.depth
    optical_layers!(backend)(depth,a.fixed,a.coeff,θ,a.codes,a.indices,a.edges,a.tot,a.quad,w.pressure_index;ndrange=size(depth))
    fine = work.fine
    radiance_basis!(backend)(fine,a.λ,a.solar_wl,a.solar,a.abs_wl,depth,a.surface_optical_depth,a.emission_wl,a.emission,a.cols,θ,
        w.shift_index,w.solar_stretch_index,w.solar_state_kind,w.basis_family,w.order,a.sun,a.view,a.tel,a.sol,a.toff,a.soff,
        a.calibration_basis,a.calibration_indices,
        w.grid_center_nm,w.half_width,w.plane,w.potassium,w.width_index;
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
function affine_offset!(out,design,state,::LogRadianceSpace)
    reflected = view(design.work.convolved,:,1,:)
    index = design.relative_sif_index
    if iszero(index)
        out .= transmission_log.(reflected)
    else
        out .= transmission_log.(reflected .+ view(state,index:index,:))
    end
    nothing
end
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

function layout(group)
    states = ordered_states(group)
    linear = String[]
    for w in group
        append!(linear,["$(w.w.id).P$k" for k in 0:w.w.degree])
        linear_emission(w.w) && push!(linear,"$(w.w.id).sif")
        isnothing(w.w.potassium) || push!(linear,"$(w.w.id).potassium_area")
        append!(linear,("$(w.w.id).$(offset.id)" for offset in w.w.detector_offsets))
    end
    any(s -> s.id in linear,states) && throw(ArgumentError("a state ID collides with a generated continuum or emission coefficient"))
    linear,states
end
function group_design(group,states,backend,cols;affine_offset=false)
    ids = String[s.id for s in states]
    designs = map(w->window_design(w,ids,backend,cols),group)
    offsets = map(group) do w
        isempty(w.w.detector_offsets) && return nothing
        to_backend(backend,eltype(w.d)[shape_at(o.shape,d) for d in w.detector_nm, o in w.w.detector_offsets])
    end
    function design!(D,θ)
        fill!(D,0)
        r,c = 0,0
        for (design,offset) in zip(designs,offsets)
            block = design(θ)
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
            r += n
            c += p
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
    group_design(windows,states,CPU(),sounding:sounding;affine_offset=true)(D,reshape(T.(state),:,1))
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
