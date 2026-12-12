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

# A separately prepared surface column exists only under a fitted reflector
# (`surface_depth`); without one the design holds `nothing`.
optional_column(put,::Nothing) = nothing
optional_column(put,column) = put(column)
stacked_surface_column(::Nothing,ws,T,put) = nothing
stacked_surface_column(surface,ws,T,put) = put(stack_columns(T,[v.surface_optical_depth for v in ws]))

# These inputs follow each sounding's atmosphere, geometry and solar Doppler
# shift. Columns of one prepared window share its atmosphere and spectral grids.
function sounding_arrays(w,backend,cols)
    put(x) = to_backend(backend,x)
    surface_optical_depth = get(w,:surface_optical_depth,nothing)
    return (; abs_wl=put(w.abs_wl), abs_len=nothing, solar_wl=put(w.solar_wl), solar=put(w.solar), solar_len=nothing,
              fixed=put(w.fixed), coeff=put(w.coefficients),
              surface_optical_depth=optional_column(put,surface_optical_depth),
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
              surface_optical_depth=stacked_surface_column(surface,ws,T,put),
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
    order = fine_order(fit_space,w.w.continuum,w.w.degree)
    sources = order + 1 + emission_count(w.w)
    depth = similar(arrays.λ, size(arrays.abs_wl,1), b)
    fine = similar(arrays.λ, length(arrays.λ), sources, b)
    convolved = similar(arrays.λ, length(w.d), sources, b)
    detector = detector_work(fit_space,w.w.continuum,convolved,arrays.post,p)
    work = (; depth, fine, convolved, detector, fine_matrix=reshape(fine, length(w.λ), sources*b),
            convolved_matrix=reshape(convolved, length(w.d), sources*b))
    plane = linear_emission_plane(w.w)
    solar_kind = solar_wavelength_kind(w.states...)
    row(K) = optional_state_row(K,w.states,pos)
    WindowDesign(arrays,work,length(ids),w.w.polynomial.basis,order,window_terms(depth_term,w.states,pos),
                 row(Shift),row(SolarWavelengthState),solar_kind,row(PotassiumWidth),row(RelativeSIF),
                 eltype(w.λ)(w.ref),half,w.w.continuum,plane,kernel_line(w.w.potassium,w.ref,eltype(w.λ)),fit_space,
                 scheme,interpolant_workspace(scheme,depth))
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

backend_response(backend,w) = backend_response(backend,w.w.instrument,w.R,w.λ,w.d)
backend_response(backend,instrument,R,λ,d) = to_backend(backend,R)
backend_response(::CPU,instrument,response::CachedNativeResponse,λ,d) = response.operator
backend_response(backend,instrument,response::CachedNativeResponse,λ,d) =
    backend_response(backend,instrument,response.matrix,λ,d)

# Every design of a run builds its response here, so the run counts what each one uses.
design_response(backend,w) = counted_response!(backend,design_response(backend,w.w.instrument,w.R,w.λ,w.d))
design_response(backend,instrument,R,λ,d) = backend_response(backend,instrument,R,λ,d)

"""
    ConvolutionTally()

Number of device response operators built during one run, by the convolution
that integrates them (`convolution_of`, a `DetectorConvolution`); its label
(`convolution_name`) is applied only in `detector_convolution_counts`. `run_retrieval` sets one for its soundings
(`CONVOLUTION_TALLY`); every design built for them records its operator in
`design_response`, whether it serves a batched solve (one cached operator per
footprint and window, shared by all batches) or a sounding fitted on its own
(one operator per window and fit). Tasks started by the run inherit it.
"""
struct ConvolutionTally
    counts::Dict{DetectorConvolution,Int}
    lock::ReentrantLock
end
ConvolutionTally() = ConvolutionTally(Dict{DetectorConvolution,Int}(),ReentrantLock())

"""The tally of the running `run_retrieval`; `nothing` outside a run, where nothing is counted."""
const CONVOLUTION_TALLY = Base.ScopedValues.ScopedValue{Union{Nothing,ConvolutionTally}}(nothing)

counted_response!(backend,operator) = counted_response!(CONVOLUTION_TALLY[],backend,operator)
counted_response!(::Nothing,backend,operator) = operator
# CPU runs convolve on the host and record nothing.
counted_response!(::ConvolutionTally,::CPU,operator) = operator
function counted_response!(tally::ConvolutionTally,::NVIDIA,operator)
    convolution = convolution_of(operator)
    @lock tally.lock tally.counts[convolution] = get(tally.counts,convolution,0) + 1
    return operator
end

"""
    convolve_response!(out, R, spectra[, trial, nsources])

Integrate fine-grid spectra over the instrument line shape:
`out[pixel,c] = Σₖ R[pixel,k] · spectra[k,c]`, with `R` the response operator
returned by `backend_response` (detector pixel × fine sample, rows of unit
sum, so `out` keeps the radiance units of `spectra`). An operator that can
skip the settled soundings of a line search adds the five-argument method.
"""
convolve_response!(out,R,spectra) = mul!(out,R,spectra)
convolve_response!(out,R,spectra,trial,nsources) = convolve_response!(out,R,spectra)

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
    # Transport models fit radiance, never its logarithm.
    detector = detector_work(RadianceSpace(),w.w.continuum,responses,nothing,nlinear(w.w))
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
    convolve_response!(work.convolved_matrix,a.R,work.fine_matrix,trial,size(fine,2))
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
requires_affine(w) = affine_transport(w.transport) || affine_fit_space(w.w.fit_space)
affine_transport(::NonScattering) = false
affine_transport(::PreparedTransport) = true
affine_fit_space(::RadianceSpace) = false
affine_fit_space(::LogRadianceSpace) = true
