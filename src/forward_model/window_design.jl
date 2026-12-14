# The design of one window: device arrays of a prepared sounding (`sounding_arrays`),
# the fine-grid basis and its detector integration (`window_basis!`) and the continuum terms.

"""
    WindowDesign

The prepared non-scattering design of one window: device `arrays` and `work`
buffers, the window's optical-depth terms, and `kernel`, the input groups of
`radiance_basis!` built once by `nonscattering_design` under the names the
kernel reads (`solar_table`, `absorption`, `emission_table`, `geometry`,
`calibration`, `rows`, `spectral`). Only the vertical optical depth of the
trial state is added to `absorption` at each evaluation (`window_basis!`).
"""
struct WindowDesign{A,W,G<:NamedTuple,C,F,I<:SpectralInterpolant,D<:Tuple,R<:OptionalStateRow,P}
    arrays::A
    work::W
    nstates::Int
    depth_terms::D
    kernel::G
    relative_sif_row::R
    placement::C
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
continuum_coordinate(family,w,i,half) = continuum_coordinate(family,w.detector_offset_nm,w.detector_ids,i,half)

continuum_basis(w,half) = continuum_basis(w.window.polynomial,w.detector_offset_nm,w.detector_ids,half)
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

# A separately prepared surface column exists only under a fitted reflector
# (`surface_depth`); without one the design holds `nothing`.
optional_column(put,::Nothing) = nothing
optional_column(put,column) = put(column)
stacked_surface_column(::Nothing,ws,T,put,fixed,reflector) = nothing
stacked_surface_column(surface,ws,T,put,fixed,reflector) = put(stack_columns(T,[v.surface_optical_depth for v in ws]))
# Deferred sums: τ_s = τ_fixed + Σ_k τ_k over the Met layers of the evaluated batch.
stacked_surface_column(surface::DeferredSurfaceColumn,ws,T,put,fixed,reflector) =
    fixed .+ dropdims(sum(view(reflector,:,1:surface.met_layers,:);dims=2);dims=2)

# These inputs follow each sounding's atmosphere, geometry and solar Doppler
# shift. Columns of one prepared window share its atmosphere and spectral grids.
function sounding_arrays(w,backend,cols)
    put(x) = to_backend(backend,x)
    surface_optical_depth = get(w,:surface_optical_depth,nothing)
    return (; absorption_wavelength_nm=put(w.absorption_wavelength_nm), absorption_lengths=nothing,
              solar_wavelength_nm=put(w.solar_wavelength_nm), solar=put(w.solar), solar_lengths=nothing,
              fixed=put(w.fixed), coefficients=put(w.coefficients),
              surface_optical_depth=optional_column(put,surface_optical_depth),
              reflector_edges_hpa=put(w.reflector_edges_hpa), reflector_layer_depth=put(w.reflector_layer_depth),
              reflector_layer_curvature=put(w.reflector_layer_curvature),
              incident_airmass=put(w.incident_airmass), viewing_airmass=put(w.viewing_airmass),
              telluric_doppler_factor=put(w.telluric_doppler_factor),
              solar_to_instrument_doppler_factor=put(w.solar_to_instrument_doppler_factor),
              telluric_offset_nm=put(w.telluric_offset_nm), solar_offset_nm=put(w.solar_offset_nm),
              columns=put(collect(cols)))
end

# Pad per-sounding spectra to a common length. Kernels read only each
# sounding's own samples; padded grid entries are never bracketed.
# `stack_columns` builds a padded batch on the host: the stacked columns,
# uploaded in one copy per array (many small transfers stall concurrent
# processes sharing a GPU), and the weights of deferred layer sums. A
# chunk-fitting task writes its batches into reused storage instead
# (`stage_columns` in chunk_staging.jl).
# `stack_layers` is the host reference of `stacked_layers`.
stack_columns(::Type{T},columns) where T = fill_columns!(Matrix{T}(undef,maximum(length,columns),length(columns)),columns)
"""Write `columns` into the columns of `out`, each followed by zeros to the bottom of `out`."""
function fill_columns!(out,columns)
    for (b,column) in pairs(columns)
        n = length(column)
        copyto!(view(out,1:n,b),column)
        fill!(view(out,n+1:size(out,1),b),zero(eltype(out)))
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
    stacked_layers(T, matrices, rows, backend)

`stack_layers` allocated on `backend` without a host copy of the whole batch:
each sounding is padded in one reused host matrix and copied to its own
contiguous slice. A batch that holds only positive zeros, such as the layer
curvature of soundings without quadratic optical depths, stays the backend's
zero fill and is not transferred.
"""
function stacked_layers(::Type{T},matrices,rows,backend) where T
    layers = size(first(matrices),2)
    all(m -> size(m,2) == layers,matrices) || throw(DimensionMismatch("stacked soundings need one layer count"))
    out = KA.zeros(model_backend(to_backend(backend,T[])),T,rows,layers,length(matrices))
    all(positive_zeros,matrices) && return out
    staged = Matrix{T}(undef,rows,layers)
    for (b,matrix) in pairs(matrices)
        n = size(matrix,1)
        copyto!(view(staged,1:n,:),matrix)
        fill!(view(staged,n+1:rows,:),zero(T))
        copyto!(out,(b-1)*length(staged)+1,staged,1,length(staged))
    end
    return out
end
positive_zeros(x) = all(v -> iszero(v) && !signbit(v),x)

"""
Stack the sounding-specific inputs of single-sounding windows with one shared
detector sampling. Each sounding keeps its own absorption and solar grids,
layer optical depths, reflecting-boundary layers, air masses and Doppler factors.
"""
function stacked_sounding_arrays(ws::AbstractVector,backend,staged=NO_STAGING)
    put(x) = to_backend(backend,x)
    w = first(ws)
    T = eltype(w.λ)
    stage(vector,columns) = stage_columns(vector,backend,T,columns)
    nabs = maximum(v -> length(v.absorption_wavelength_nm),ws)
    single(field) = T[only(getfield(v,field)) for v in ws]
    surface = get(w,:surface_optical_depth,nothing)
    fixed, coefficients, reflector_layer_depth = stacked_layer_sums([v.fixed for v in ws],[v.coefficients for v in ws],
                                                                    [v.reflector_layer_depth for v in ws],nabs,T,backend,
                                                                    staged.stencils)
    return (; absorption_wavelength_nm=stage(staged.absorption_wavelength_nm,[v.absorption_wavelength_nm for v in ws]),
              absorption_lengths=put([length(v.absorption_wavelength_nm) for v in ws]),
              solar_wavelength_nm=stage(staged.solar_wavelength_nm,[v.solar_wavelength_nm for v in ws]),
              solar=stage(staged.solar,[v.solar for v in ws]),
              solar_lengths=put([length(v.solar_wavelength_nm) for v in ws]), fixed, coefficients,
              surface_optical_depth=stacked_surface_column(surface,ws,T,put,fixed,reflector_layer_depth),
              # Without a reflecting boundary these have zero layers per sounding.
              reflector_edges_hpa=stage(staged.reflector_edges_hpa,[v.reflector_edges_hpa for v in ws]),
              reflector_layer_depth,
              reflector_layer_curvature=stacked_layers(T,[v.reflector_layer_curvature for v in ws],nabs,backend),
              incident_airmass=put(single(:incident_airmass)), viewing_airmass=put(single(:viewing_airmass)),
              telluric_doppler_factor=put(single(:telluric_doppler_factor)),
              solar_to_instrument_doppler_factor=put(single(:solar_to_instrument_doppler_factor)),
              telluric_offset_nm=put(single(:telluric_offset_nm)), solar_offset_nm=put(single(:solar_offset_nm)),
              columns=put(collect(eachindex(ws))))
end

# Host layer optics are stacked and uploaded; deferred windows evaluate theirs on
# the device, including the reflecting layers of a fitted boundary.
stacked_layer_sums(fixed,coefficients,reflector,rows,::Type{T},backend,staged=nothing) where T =
    to_backend(backend,stack_columns(T,fixed)), stacked_layers(T,coefficients,rows,backend),
    stacked_layers(T,reflector,rows,backend)
function stacked_layer_sums(sums::AbstractVector{<:DeferredLayerSums},coefficients,reflector,rows,::Type{T},backend,
                            staged=nothing) where T
    batch = batched_layer_sums(sums,rows,T,backend;staged)
    return batch.fixed, batch.coefficients, stacked_reflector(reflector,batch,rows,T,backend)
end
stacked_reflector(reflector,batch,rows,::Type{T},backend) where T = stacked_layers(T,reflector,rows,backend)
stacked_reflector(::AbstractVector{<:DeferredLayerSums},batch,rows,::Type{T},backend) where T = batch.reflector

"""The kind of a window's solar wavelength state, resolved from the state types (a stretch of one when absent)."""
solar_wavelength_kind() = SolarStretch()
solar_wavelength_kind(s::State{<:SolarWavelengthState},rest...) = s.kind
solar_wavelength_kind(s,rest...) = solar_wavelength_kind(rest...)

# Transport models with a stacked design also define `stackable(transport) = true`.
# Their method takes the keyword `staged`: the window's reused host batches
# (`window_staging`, a `WindowStaging`), which it may pass to `stacked_sounding_arrays`.
stacked_window_design(ws::AbstractVector,ids,backend,response;staged=NO_STAGING) =
    stacked_window_design(first(ws).transport,ws,ids,backend,response;staged)
stacked_window_design(::NonScattering,ws::AbstractVector,ids,backend,response;staged=NO_STAGING) =
    nonscattering_design(first(ws),ids,backend,response,stacked_sounding_arrays(ws,backend,staged),length(ws))

function nonscattering_design(w,ids,backend,response,sounding,nsounding)
    put(x) = to_backend(backend,x)
    pos(s) = only(findall(==(s.id),ids))
    fit_space = w.window.fit_space
    T = eltype(w.λ)
    half = T(window_half_width_nm(w.window))
    calibration = filter(s -> s.kind isa WavelengthCalibration,w.states)
    calibration_basis = T[(x/half)^s.kind.order for x in w.λ, s in calibration]
    arrays = (;λ=put(w.λ),emission_shape=put(w.emission_shape),emission_wavelength_nm=put(w.emission_wavelength_nm),response,
        calibration_basis=put(calibration_basis),calibration_indices=put(Int[pos(s) for s in calibration]),
        post=put(continuum_basis(w,half)),sounding...)
    # Static tables are prepared once for the window's interpolation scheme.
    scheme = w.interpolant
    arrays = (; arrays..., solar=prepare_interpolant(scheme,arrays.solar_wavelength_nm,arrays.solar_lengths,arrays.solar),
                emission_shape=prepare_interpolant(scheme,arrays.emission_wavelength_nm,nothing,arrays.emission_shape),
                surface_optical_depth=prepare_optional(scheme,arrays.absorption_wavelength_nm,arrays.absorption_lengths,
                                                       arrays.surface_optical_depth))
    # Each solve constructs its own design and calls it sequentially for the same columns.
    # Both matrix views share their underlying buffers with the 3-D kernel layout.
    b = nsounding
    p = nlinear(w.window)
    order = fine_order(fit_space,w.window.continuum,w.window.degree)
    sources = order + 1 + emission_count(w.window)
    depth = similar(arrays.λ, size(arrays.absorption_wavelength_nm,1), b)
    fine = similar(arrays.λ, length(arrays.λ), sources, b)
    convolved = similar(arrays.λ, length(w.detector_offset_nm), sources, b)
    detector = detector_work(fit_space,w.window.continuum,convolved,arrays.post,p)
    work = (; depth, fine, convolved, detector, fine_matrix=reshape(fine, length(w.λ), sources*b),
            convolved_matrix=reshape(convolved, length(w.detector_offset_nm), sources*b))
    plane = linear_emission_plane(w.window)
    solar_kind = solar_wavelength_kind(w.states...)
    row(K) = optional_state_row(K,w.states,pos)
    WindowDesign(arrays,work,length(ids),window_terms(depth_term,w.states,pos),
                 kernel_groups(arrays,row,solar_kind,w.window.polynomial.basis,order,T(w.center_nm),half,plane,
                               kernel_line(w.window.potassium,w.center_nm,T),scheme),
                 row(RelativeSIF),w.window.continuum,fit_space,scheme,interpolant_workspace(scheme,depth))
end

"""
    kernel_groups(arrays, row, solar_state_kind, basis_family, order, grid_center_nm, half_width, plane, potassium, interpolant)

The input groups of `radiance_basis!` that do not change with the state,
under the names the kernel unpacks. Each group is a NamedTuple of the
design's device arrays and isbits values; `window_basis!` adds the trial
optical depth to `absorption`. A new optional state row (a nonlinear state
kind that moves wavelengths) is added to `rows` here.
"""
function kernel_groups(a,row,solar_state_kind,basis_family,order,grid_center_nm,half_width,plane,potassium,interpolant)
    return (; solar_table=(; solar_wavelength_nm=a.solar_wavelength_nm, solar=a.solar, solar_lengths=a.solar_lengths),
              absorption=(; absorption_wavelength_nm=a.absorption_wavelength_nm, absorption_lengths=a.absorption_lengths,
                            surface_optical_depth=a.surface_optical_depth),
              emission_table=(; emission_wavelength_nm=a.emission_wavelength_nm, emission_shape=a.emission_shape),
              geometry=(; columns=a.columns, incident_airmass=a.incident_airmass, viewing_airmass=a.viewing_airmass,
                          telluric_doppler_factor=a.telluric_doppler_factor,
                          solar_to_instrument_doppler_factor=a.solar_to_instrument_doppler_factor,
                          telluric_offset_nm=a.telluric_offset_nm, solar_offset_nm=a.solar_offset_nm),
              calibration=(; calibration_basis=a.calibration_basis, calibration_indices=a.calibration_indices),
              rows=(; shift_row=row(Shift), solar_row=row(SolarWavelengthState), solar_state_kind, width_row=row(PotassiumWidth),
                      atmosphere_row=row(ResidualAtmosphericVelocity)),
              spectral=(; basis_family, order, grid_center_nm, half_width, plane, potassium, interpolant))
end

"""
    detector_work(fit_space, continuum, convolved, post, p)

Detector basis of a design (detector × linear coefficient × sounding). A
radiance fit with the continuum on the fine grid uses the convolved columns
themselves. A continuum applied after the line shape needs its own array,
filled by `detector_basis!` at each evaluation; a log-radiance fit fills it
once with the continuum basis `post`, which does not change.
"""
detector_work(::RadianceSpace,::BeforeILS,convolved,post,p) = convolved
detector_work(::RadianceSpace,::AfterILS,convolved,post,p) =
    similar(convolved,size(convolved,1),p,size(convolved,3))
function detector_work(::LogRadianceSpace,continuum,convolved,post,p)
    detector = similar(convolved,size(convolved,1),p,size(convolved,3))
    detector .= reshape(post,size(post)...,1)
    return detector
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

function window_design(transport::PreparedTransport,w,ids,backend,cols)
    T = eltype(w.λ)
    half = T(window_half_width_nm(w.window))
    order = fine_order(w.window.continuum,w.window.degree)
    context = (; window=w.window, states=w.states, state_ids=ids, columns=cols,
                wavelength_nm=w.λ, solar_wavelength_nm=w.solar_wavelength_nm, absorption_wavelength_nm=w.absorption_wavelength_nm,
                grid_center_nm=T(w.center_nm), half_width_nm=half, polynomial_order=order,
                solar=w.solar, emission_shape=w.emission_shape, emission_wavelength_nm=w.emission_wavelength_nm,
                incident_airmass=w.incident_airmass, viewing_airmass=w.viewing_airmass,
                telluric_doppler_factor=w.telluric_doppler_factor,
                solar_to_instrument_doppler_factor=w.solar_to_instrument_doppler_factor,
                telluric_offset_nm=w.telluric_offset_nm, solar_offset_nm=w.solar_offset_nm,
                spectral_interpolant=w.interpolant)
    evaluate! = transport_evaluator(transport.model,transport.data,backend,context)
    λ = to_backend(backend,w.λ)
    ndetector, nfine, nsounding = length(w.detector_offset_nm),length(w.λ),length(cols)
    ncolumns = order + 2 + emission_count(w.window)
    fine = similar(λ,nfine,ncolumns,nsounding)
    convolved = similar(λ,ndetector,ncolumns,nsounding)
    responses = view(convolved,:,1:ncolumns-1,:)
    # Transport models fit radiance, never its logarithm.
    detector = detector_work(RadianceSpace(),w.window.continuum,responses,nothing,nlinear(w.window))
    work = (; fine, convolved=responses, detector, offset=view(convolved,:,ncolumns,:),
            fine_matrix=reshape(fine,nfine,ncolumns*nsounding),
            convolved_matrix=reshape(convolved,ndetector,ncolumns*nsounding))
    TransportWindowDesign(evaluate!,design_response(backend,w),work,to_backend(backend,continuum_basis(w,half)),
                          w.window.continuum,length(ids))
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

(w::WindowDesign)(θ) = window_basis!(w,θ,nothing)

trial_window_basis!(w,θ,trial) = w(θ)
trial_window_basis!(w::WindowDesign,θ,trial) = window_basis!(w,θ,nothing,trial)

"""
    window_basis!(design, θ, jacobian, trial=nothing)

Evaluate a prepared window at nonlinear states `θ` (state × sounding).
Assemble vertical optical depths, sample the high-resolution radiance
basis, then apply the detector response. The result is indexed by detector,
linear coefficient and sounding. With `jacobian = nothing`, evaluate only
the forward basis. During line search, `trial` lets the response skip
convolution for settled soundings. The design owns the scratch arrays.
"""
function window_basis!(w::WindowDesign,θ,jacobian,trial=nothing)
    a = w.arrays
    backend = model_backend(θ)
    work = w.work
    size(θ) == (w.nstates,size(work.depth,2)) || throw(DimensionMismatch("state matrix must match the prepared states and sounding columns"))
    depth = work.depth
    optical_layers!(backend)(depth,a.fixed,a.coefficients,θ,w.depth_terms,a.reflector_edges_hpa,a.reflector_layer_depth,
                             a.reflector_layer_curvature;ndrange=size(depth))
    # Optical depths follow the states, so they are prepared at every evaluation,
    # into the workspace allocated with the design.
    prepared_depth = prepare_interpolant!(w.depth_workspace,w.interpolant,a.absorption_wavelength_nm,a.absorption_lengths,depth)
    fine = work.fine
    # Inputs that travel together reach the kernel as the named groups built
    # with the design (isbits on the device once adapted).
    (; solar_table, emission_table, geometry, calibration, rows, spectral) = w.kernel
    absorption = (; w.kernel.absorption..., depth=prepared_depth)
    radiance_basis!(backend)(fine,a.λ,θ,solar_table,absorption,emission_table,geometry,calibration,rows,spectral,jacobian;
        ndrange=(size(fine,1),size(fine,3)))
    convolve_response!(work.convolved_matrix,a.response,work.fine_matrix,trial,size(fine,2))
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

"""
    requires_affine(w) -> Bool

Whether a prepared window's design carries an affine detector offset: a
prepared radiative-transfer model's offset column, or the log of the
reflected radiance plus the relative SIF offset in log-radiance space
(`affine_offset!`).
"""
requires_affine(w) = affine_transport(w.transport) || affine_fit_space(w.window.fit_space)
affine_transport(::NonScattering) = false
affine_transport(::PreparedTransport) = true
affine_fit_space(::RadianceSpace) = false
affine_fit_space(::LogRadianceSpace) = true
