# The analytic nonlinear Jacobian at detector samples: fine-grid derivatives integrated
# with the instrument response, with the chain rule of the window's fit space.

"""
Analytic Jacobian of one non-scattering `WindowDesign`. It evaluates the
design and its fine-grid derivatives in one kernel pass, integrates all state
derivatives with one batched convolution and maps them to the detector model.
"""
struct WindowJacobian{D,J,W,M}
    design::D
    kernel::J
    work::W
    mode::M
    positions::Vector{Int}
end

"""
    window_jacobian(design, w, ids, backend) -> WindowJacobian

Analytic Jacobian of one prepared window's design. Its fine-grid derivative
buffer holds one column per window state (two for a detector-space continuum)
per sounding, so a batched solve holds about `nfine × q × batch` more values
than with finite differences.
"""
function window_jacobian(design::WindowDesign,w,ids,backend)
    pos(s) = only(findall(==(s.id),ids))
    states = w.states
    slot(m,s) = StateSlot(m,pos(s),calibration_slot(s.kind,m,states))
    terms = Tuple(map((m,s) -> radiance_term(s.kind,slot(m,s)),ntuple(identity,length(states)),states))
    positions = Int[pos(s) for s in states]
    mode = derivative_mode(design.fit_space,design.placement)
    a, work = design.arrays, design.work
    nfine, sources, b = size(work.fine)
    ndetector, p = size(work.detector,1), size(work.detector,2)
    columns = derivative_columns(mode,length(terms))
    fine = similar(a.λ,nfine,columns,b)
    convolved = similar(a.λ,ndetector,columns,b)
    weights = similar(a.λ,sources,b)
    # Node derivatives of the optical depth, prepared like the depth itself.
    prepared(values) = prepare_interpolant(design.interpolant,a.absorption_wavelength_nm,a.absorption_lengths,values)
    kernel = (; out=fine, weights, terms, coefficients=prepared(a.coefficients), reflector_edges_hpa=a.reflector_edges_hpa,
                reflector_layer_depth=prepared(a.reflector_layer_depth), reflector_layer_curvature=prepared(a.reflector_layer_curvature),
                layers=size(a.reflector_layer_depth,2), mode)
    jwork = (; fine, convolved, fine_matrix=reshape(fine,nfine,columns*b), convolved_matrix=reshape(convolved,ndetector,columns*b),
               coefficients=similar(a.λ,p,b), continuum=similar(a.λ,ndetector,b), scale=similar(a.λ,ndetector,b))
    return WindowJacobian(design,kernel,jwork,mode,positions)
end
window_jacobian(::TransportWindowDesign,w,ids,backend) =
    throw(ArgumentError("prepared radiative transfer has no analytic window Jacobian"))

# Fine-grid coefficient of each radiance column.
function fine_weights!(::FoldedDerivative,J,c)
    J.kernel.weights .= c
end
function fine_weights!(::SplitDerivative,J,c)
    weights = J.kernel.weights
    J.work.coefficients .= c
    ncontinuum = size(J.design.arrays.post,2)
    view(weights,1:1,:) .= one(eltype(weights))
    view(weights,2:size(weights,1),:) .= view(J.work.coefficients,ncontinuum+1:size(c,1),:)
end
function fine_weights!(::ReflectedDerivative,J,c)
    weights = J.kernel.weights
    fill!(weights,zero(eltype(weights)))
    view(weights,1:1,:) .= one(eltype(weights))
end

"""
    offset_derivative!(G, term, position, scale)

Add the derivative of the log-radiance offset with respect to the state of
`term` at row `position` of `G`; `scale` is the inverse of the convolved beam plus relative SIF.
Only the relative fluorescence offset enters the offset.
"""
offset_derivative!(G,::RadianceTerm,position,scale) = nothing
offset_derivative!(G,::RelativeSIFTerm,position,scale) = (view(G,:,position,:) .+= scale; nothing)

@inline inverse_offset_radiance(x) = ifelse(x > zero(x),inv(x),oftype(x,NaN))

# Detector-space model derivatives of one window, written to its rows of G.
function model_derivative!(G,::FoldedDerivative,J,θ,c)
    for (m,position) in pairs(J.positions)
        view(G,:,position,:) .= view(J.work.convolved,:,m,:)
    end
end
function model_derivative!(G,::SplitDerivative,J,θ,c)
    post = J.design.arrays.post
    continuum = J.work.continuum
    mul!(continuum,post,view(J.work.coefficients,1:size(post,2),:))
    n = length(J.positions)
    for (m,position) in pairs(J.positions)
        view(G,:,position,:) .= view(J.work.convolved,:,m,:) .* continuum .+ view(J.work.convolved,:,n+m,:)
    end
end
function model_derivative!(G,::ReflectedDerivative,J,θ,c)
    reflected = view(J.design.work.convolved,:,1,:)
    scale = J.work.scale
    # d log(B + f) = (dB + df)/(B + f), with B already convolved.
    scale .= inverse_offset_radiance.(offset_radiance(reflected,J.design.relative_sif_row,θ))
    for (m,position) in pairs(J.positions)
        view(G,:,position,:) .= view(J.work.convolved,:,m,:) .* scale
    end
    foreach((term,position) -> offset_derivative!(G,term,position,scale),J.kernel.terms,J.positions)
end

"""Detector channels and linear coefficients of the window's detector basis."""
detector_size(J::WindowJacobian) = (size(J.design.work.detector,1),size(J.design.work.detector,2))

"""
    window_jacobian!(G, J::WindowJacobian, θ, c) -> block

Evaluate the window's detector basis `block`, exactly as `J.design(θ)` does,
and write ∂(block c + offset)/∂θ for coefficients `c` to `G`, the window's
rows of the group Jacobian. Columns of states outside the window are untouched.
"""
function window_jacobian!(G,J::WindowJacobian,θ,c)
    fine_weights!(J.mode,J,c)
    block = window_basis!(J.design,θ,J.kernel)
    convolve_response!(J.work.convolved_matrix,J.design.arrays.response,J.work.fine_matrix)
    model_derivative!(G,J.mode,J,θ,c)
    return block
end

"""
    group_jacobian(designs, group, ids, backend; affine_offset=false)

Analytic counterpart of `group_design` for the batched solver's
`nonlinear_jacobian(D, G, θ, c)`: fill `D` as the group design does and `G`
with ∂(D(θ)c + offset)/∂θ at fixed linear coefficients `c`.
"""
function group_jacobian(designs,group,ids,backend;affine_offset=false)
    affine_offset || !any(requires_affine,group) ||
        throw(ArgumentError("a log-radiance or prepared-transport group needs the affine offset column"))
    jacobians = map((design,w) -> window_jacobian(design,w,ids,backend),designs,group)
    offsets = detector_offset_shapes(group,backend)
    function jacobian!(D,G,θ,c)
        fill!(D,0)
        fill!(G,0)
        r, col = 0, 0
        for (J,offset) in zip(jacobians,offsets)
            n, p = detector_size(J)
            block = window_jacobian!(view(G,r+1:r+n,:,:),J,θ,view(c,col+1:col+p,:))
            col = write_block!(D,block,offset,J.design,θ,r,col,affine_offset)
            r += n
        end
        D
    end
    return jacobian!
end
