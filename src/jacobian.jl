# Analytic nonlinear Jacobian of the non-scattering forward model.
#
# The batched solver linearizes D(θ)c + offset(θ) at the current linear
# coefficients c. The fine-grid kernel differentiates every radiance column in
# the same pass that evaluates it and contracts the derivatives with c before
# instrument integration, so one batched convolution over the window's states
# replaces 2q finite-difference design evaluations.
#
# Each window state contributes one `RadianceTerm`, chosen by dispatch on its
# kind with `radiance_term`. The kernel unrolls the window's tuple of terms and
# calls one `radiance_derivative` method per term, so a new state kind adds a
# term type and these two methods without changing the kernel.

"""Whether the non-scattering forward model differentiates states of `kind` analytically."""
analytic_derivative(kind::StateKind) = radiance_term(kind,PROBE_SLOT) !== nothing

"""Whether a radiative transfer model supplies an analytic window Jacobian."""
analytic_transport(::AbstractRadiativeTransfer) = false
analytic_transport(::NonScattering) = true

"""
    analytic_jacobian_gaps(recipe) -> Vector{String}

Components of `recipe` without an analytic derivative. Empty when the analytic
Jacobian applies to every fit of the recipe.
"""
function analytic_jacobian_gaps(recipe)
    gaps = String[]
    transport = recipe.radiative_transfer
    analytic_transport(transport) || push!(gaps,"radiative_transfer $(transport_name(transport))")
    for s in recipe.states
        analytic_derivative(s.kind) || push!(gaps,"state $(s.id) ($(nameof(typeof(s.kind))))")
    end
    return gaps
end

"""
    nonlinear_jacobian(recipe) -> NonlinearJacobian

The Jacobian method used for every fit of `recipe`: `AnalyticJacobian()` when
it was requested and every component has an analytic derivative, otherwise
`FiniteDifferenceJacobian()`. A recipe never mixes the two.
"""
nonlinear_jacobian(recipe) = resolve_jacobian(recipe.nonlinear_jacobian,recipe)
resolve_jacobian(method::FiniteDifferenceJacobian,recipe) = method
resolve_jacobian(method::AnalyticJacobian,recipe) =
    isempty(analytic_jacobian_gaps(recipe)) ? method : FiniteDifferenceJacobian()

"""Why a recipe that requested the analytic Jacobian uses finite differences, or `nothing`."""
finite_difference_reason(recipe) = finite_difference_reason(recipe.nonlinear_jacobian,recipe)
finite_difference_reason(::NonlinearJacobian,recipe) = nothing
function finite_difference_reason(::AnalyticJacobian,recipe)
    gaps = analytic_jacobian_gaps(recipe)
    return isempty(gaps) ? nothing : "no analytic derivative for " * join(gaps,", ")
end

"""Whether one prepared window group can use the analytic Jacobian."""
analytic_group(group) = all(w -> analytic_transport(w.transport) && all(s -> analytic_derivative(s.kind),w.states),group)

"""
Whether a group fits with the analytic Jacobian, given the recipe's resolved
`nonlinear_jacobian`. A recipe resolved to `AnalyticJacobian()` never falls
back for one group: such a mismatch between the recipe and its prepared
windows is an error.
"""
use_analytic(::FiniteDifferenceJacobian,group) = false
function use_analytic(::AnalyticJacobian,group)
    analytic_group(group) || throw(ArgumentError("prepared windows $(join((w.w.id for w in group),"+")) have no analytic " *
                                                 "Jacobian although their recipe resolved to one"))
    return true
end

"""Marker for a solve that differences the group design with the state steps."""
struct DifferencedJacobian end

"""
    group_nonlinear_jacobian(method, designs, group, ids, backend; affine_offset)

The nonlinear Jacobian of a group's solve for the recipe's resolved `method`:
`DifferencedJacobian()`, or the analytic `group_jacobian`.
"""
group_nonlinear_jacobian(::FiniteDifferenceJacobian,designs,group,ids,backend;affine_offset) = DifferencedJacobian()
function group_nonlinear_jacobian(method::AnalyticJacobian,designs,group,ids,backend;affine_offset)
    use_analytic(method,group)
    return group_jacobian(designs,group,ids,backend;affine_offset)
end

# Storage of the contracted fine-grid derivatives. A detector-space continuum
# multiplies the reflected beam after integration, so its reflected and
# emission derivatives are convolved separately. Log radiance uses only the
# reflected beam, through the affine offset.
struct FoldedDerivative end
struct SplitDerivative end
struct ReflectedDerivative end
derivative_mode(::RadianceSpace,::BeforeILS) = FoldedDerivative()
derivative_mode(::RadianceSpace,::AfterILS) = SplitDerivative()
derivative_mode(::LogRadianceSpace,placement) = ReflectedDerivative()
derivative_columns(::SplitDerivative,n) = 2n
derivative_columns(mode,n) = n
@inline store_derivative!(::FoldedDerivative,out,i,m,b,n,reflected,emission) = (out[i,m,b] = reflected + emission; nothing)
@inline function store_derivative!(::SplitDerivative,out,i,m,b,n,reflected,emission)
    out[i,m,b] = reflected
    out[i,n+m,b] = emission
    return nothing
end
@inline store_derivative!(::ReflectedDerivative,out,i,m,b,n,reflected,emission) = (out[i,m,b] = reflected; nothing)

@inline emitted_derivative(::SurfaceSIF,τ,m) = -m*exp(-τ*m)
@inline emitted_derivative(::Union{ApparentSIF,NoEmission},τ,m) = zero(τ)

"""Derivative of `solar_wavelength_delta` with respect to the solar state."""
solar_wavelength_delta_derivative(::SolarStretch,value) = one(value)
function solar_wavelength_delta_derivative(::ResidualSolarVelocity,value)
    c = oftype(value,SPEED_OF_LIGHT_M_S)
    return -c/(c+value)^2
end

@inline surface_slope(scheme,::Nothing,grid,k,f,x,b,slope) = slope
@inline surface_slope(scheme,depth,grid,k,f,x,b,slope) = interpolant_slope(scheme,grid,depth,k,f,x,b)
# A prepared surface optical depth does not follow the fitted gas states.
@inline surface_follows_state(::Nothing) = true
@inline surface_follows_state(prepared) = false

"""
Voigt profile of `potassium_profile` with its derivatives with respect to the
wavelength offset and the Lorentz half-width, from the derivative of the same
complex probability function (`AtmosphericAbsorption.dw`).
"""
@inline function potassium_profile_derivatives(offset,gaussian,lorentz)
    scale = oftype(gaussian,SQRT_LN2)/gaussian
    z = complex(scale*offset,scale*lorentz)
    w, dw = AA.LineShapes.w(POTASSIUM_CPF,z), AA.LineShapes.dw(POTASSIUM_CPF,z)
    norm = oftype(gaussian,VOIGT_NORMALIZATION)/gaussian
    return norm*real(w), norm*scale*real(dw), -norm*scale*imag(dw)
end

"""
    NodeColumn(values, column)

Column `column` of node × column (× sounding) values, read by the
interpolation schemes as the node values of one quantity.
"""
struct NodeColumn{A}
    values::A
    column::Int32
end
@inline at_sounding(x::NodeColumn,i,b) = at_sounding(x.values,i,x.column,b)

# Column of prepared node values: a prepared array, or each array of a prepared
# tuple. A scheme whose prepared form is another type adds a method.
@inline node_column(values::AbstractArray,column) = NodeColumn(values,Int32(column))
@inline node_column(prepared::Union{Tuple,NamedTuple},column) = map(v -> node_column(v,column),prepared)

# ∂τ/∂p of a partial reflecting layer at the sample, as in `add_optical_depth`:
# the node derivatives of each layer are linear in its prepared total and
# curvature depths, so they are interpolated with the window's scheme. On a
# layer edge, such as the Met surface where an effective O₂ path prior starts,
# each adjacent layer contributes half its one-sided slope: the symmetric
# derivative that central differences see.
@inline function pressure_derivative(J,s,b,position)
    p = s.state[position,b]
    T = typeof(p)
    slope = zero(T)
    half = one(T)/2
    for l in Base.OneTo(J.layers)
        lower, upper = at_sounding(J.edges,l,b), at_sounding(J.edges,l+1,b)
        upper > lower || continue
        raw = (p-lower)/(upper-lower)
        if zero(T) <= raw <= one(T)
            weight = (raw == zero(T) || raw == one(T)) ? half : one(T)
            total = interpolant_value(s.interpolant,s.gas,node_column(J.tot,l),s.ka,s.fa,b)
            curvature = interpolant_value(s.interpolant,s.gas,node_column(J.quad,l),s.ka,s.fa,b)
            slope += weight*muladd(2raw-one(T),curvature,total)/(upper-lower)
        end
    end
    return slope
end

"""
    derivative_context(J, i, b, j, s) -> NamedTuple

Quantities shared by the `radiance_derivative` methods of one fine-grid
sample: its indices `i`, `b`, `j`; the two-way air mass `path` and
`view_path`; the wavelength slopes of the optical depth (`τ_slope`,
`τ_surface_slope`), solar spectrum (`solar_slope`) and emission shape
(`shape_slope`); the fine-grid continuum `P` and its derivative `dP` in the
normalized wavelength; and the weighted emission and potassium line values and
slopes. Terms that do not read a value leave its computation to be eliminated.
"""
@inline function derivative_context(J,i,b,j,s)
    T = typeof(s.reflected)
    scheme = s.interpolant
    path = s.sun_path[j] + s.view_path[j]
    view_path = s.view_path[j]
    τ_slope = interpolant_slope(scheme,s.gas,s.depth,s.ka,s.fa,s.atm_wavelength,b)
    τ_surface_slope = surface_slope(scheme,s.surface_optical_depth,s.gas,s.ka,s.fa,s.atm_wavelength,b,τ_slope)
    solar_slope = interpolant_slope(scheme,s.sun_grid,s.solar,s.ks,s.fs,s.sun_wavelength,b)
    weights = J.weights
    # Fine-grid continuum and its derivative in the normalized wavelength x.
    x = s.atm_wavelength/s.half_width
    P, dP = weights[1,b], zero(T)
    previous, current, dprevious, dcurrent = one(x), x, zero(x), one(x)
    for n in 1:s.order
        P = muladd(weights[n+1,b],current,P)
        dP = muladd(weights[n+1,b],dcurrent,dP)
        previous, current, dprevious, dcurrent = current, next_term(s.basis_family,n,x,previous,current),
            dcurrent, next_term_derivative(s.basis_family,n,x,previous,current,dprevious,dcurrent)
    end
    emission = emission_context(s.plane,J,b,view_path,s)
    line = line_context(s.potassium,J,b,view_path,s)
    return (; i, b, j, path, view_path, τ_slope, τ_surface_slope, solar_slope, P, dP, emission..., line...)
end

# Weighted emission shape and its transmission, with their wavelength and
# optical-depth derivatives; zero without linear emission.
@inline function emission_context(plane,J,b,view_path,s)
    ke, fe = s.emission_at
    return (; emission_weight=J.weights[s.order+2,b],
              shape=interpolant_value(s.interpolant,s.emission_grid,s.emission_shape,ke,fe,b),
              shape_slope=interpolant_slope(s.interpolant,s.emission_grid,s.emission_shape,ke,fe,s.atm_wavelength,b),
              emission=emitted(plane,s.τ_surface,view_path), emission_slope=emitted_derivative(plane,s.τ_surface,view_path))
end
@inline function emission_context(::NoEmission,J,b,view_path,s)
    z = zero(s.reflected)
    return (; emission_weight=z, shape=z, shape_slope=z, emission=z, emission_slope=z)
end

# Weighted potassium line profile with its offset and width derivatives and
# its transmission; zero without a line.
@inline function line_context(k::PotassiumLine,J,b,view_path,s)
    T = typeof(s.reflected)
    width = lorentz_width(k,s.width_row,s.state,b,T)
    line, line_offset_slope, line_width_slope = potassium_profile_derivatives(s.atm_wavelength-k.center_nm,k.gaussian_hwhm_nm,width)
    return (; line_weight=J.weights[size(J.weights,1),b], line, line_offset_slope, line_width_slope,
              line_emission=emitted(k.plane,s.τ_surface,view_path), line_emission_slope=emitted_derivative(k.plane,s.τ_surface,view_path))
end
@inline function line_context(::Nothing,J,b,view_path,s)
    z = zero(s.reflected)
    return (; line_weight=z, line=z, line_offset_slope=z, line_width_slope=z, line_emission=z, line_emission_slope=z)
end

@inline radiance_derivative(::RelativeSIFTerm,J,s,d) = (zero(d.P),zero(d.P))

"""
    offset_derivative!(G, term, position, scale)

Add the derivative of the log-radiance offset with respect to the state of
`term` at row `position` of `G`; `scale` is the inverse reflected radiance.
Only the relative fluorescence offset enters the offset.
"""
offset_derivative!(G,::RadianceTerm,position,scale) = nothing
offset_derivative!(G,::RelativeSIFTerm,position,scale) = (view(G,:,position,:) .+= scale; nothing)

"""
    optical_depth_derivative(g, s, d) -> (reflected, emitted)

Radiance derivative of a state that changes the vertical optical depth by `g`
per unit at the sample, on both the reflected path and the surface emission.
Public for terms of new optical-depth states.
"""
@inline function optical_depth_derivative(g,s,d)
    g_surface = surface_follows_state(s.surface_optical_depth) ? g : zero(g)
    reflected = -d.path*g*s.reflected*d.P
    emitted = (d.emission_weight*d.shape*d.emission_slope + d.line_weight*d.line*d.line_emission_slope)*g_surface
    return reflected, emitted
end
# Optical depth per unit of a gas state at the sample: the window's scheme
# applied to the prepared node coefficients, as to the optical depth itself.
@inline gas_coefficient(J,s,d,column) = interpolant_value(s.interpolant,s.gas,node_column(J.coeff,column),s.ka,s.fa,d.b)
@inline radiance_derivative(t::GasTerm,J,s,d) = optical_depth_derivative(gas_coefficient(J,s,d,t.column),s,d)
@inline radiance_derivative(t::LogGasTerm,J,s,d) =
    optical_depth_derivative(gas_coefficient(J,s,d,t.column)*exp(s.state[t.position,d.b]),s,d)
@inline radiance_derivative(t::PressureTerm,J,s,d) = optical_depth_derivative(pressure_derivative(J,s,d.b,t.position),s,d)

"""
    wavelength_derivative(h, s, d) -> (reflected, emitted)

Radiance derivative of a state that moves the observed wavelength by `h` nm
per unit, through the telluric and solar wavelengths, the continuum and the
emission.
"""
@inline function wavelength_derivative(h,s,d)
    u = h/s.telluric_factor[d.j]
    v = h/s.solar_factor[d.j]*(one(h)+s.delta)
    reflected = (d.solar_slope*v*s.attenuation - d.path*d.τ_slope*u*s.reflected)*d.P + s.reflected*d.dP*u/s.half_width
    emitted = (d.emission_weight*(d.shape_slope*d.emission + d.shape*d.emission_slope*d.τ_surface_slope) +
               d.line_weight*(d.line_offset_slope*d.line_emission + d.line*d.line_emission_slope*d.τ_surface_slope))*u
    return reflected, emitted
end
@inline radiance_derivative(::ShiftTerm,J,s,d) = wavelength_derivative(oftype(d.P,NANOMETERS_PER_PICOMETER),s,d)
@inline radiance_derivative(t::CalibrationTerm,J,s,d) =
    wavelength_derivative(oftype(d.P,NANOMETERS_PER_PICOMETER)*s.calibration_basis[d.i,t.calibration],s,d)
@inline function radiance_derivative(t::SolarTerm,J,s,d)
    v = solar_wavelength_delta_derivative(s.solar_state_kind,s.state[t.position,d.b])*(s.unstretched+s.grid_center_nm)
    return d.solar_slope*v*s.attenuation*d.P, zero(d.P)
end
@inline radiance_derivative(::WidthTerm,J,s,d) =
    (zero(d.P), d.line_weight*d.line_width_slope*oftype(d.P,NANOMETERS_PER_PICOMETER)*d.line_emission)

# Unrolled over the heterogeneous tuple of window terms.
@inline store_terms!(::Tuple{},m,n,J,s,d) = nothing
@inline function store_terms!(terms::Tuple,m,n,J,s,d)
    reflected, emitted = radiance_derivative(first(terms),J,s,d)
    store_derivative!(J.mode,J.out,d.i,m,d.b,n,reflected,emitted)
    return store_terms!(Base.tail(terms),m+1,n,J,s,d)
end

@inline radiance_derivatives!(::Nothing,i,b,j,s) = nothing

"""
Differentiate the fine-grid radiance columns of one sample with respect to the
window states and contract them with the linear coefficients in `J.weights`.
`s` holds the brackets and interpolated inputs of `radiance_basis!`.
"""
@inline function radiance_derivatives!(J,i,b,j,s)
    d = derivative_context(J,i,b,j,s)
    store_terms!(J.terms,1,length(J.terms),J,s,d)
    return nothing
end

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
    prepared(values) = prepare_interpolant(design.interpolant,a.abs_wl,a.abs_len,values)
    kernel = (; out=fine, weights, terms, coeff=prepared(a.coeff), edges=a.edges, tot=prepared(a.tot), quad=prepared(a.quad),
                layers=size(a.tot,2), mode)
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

@inline inverse_transmission(x) = ifelse(x > zero(x),inv(x),oftype(x,NaN))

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
    scale .= inverse_transmission.(offset_radiance(reflected,J.design.relative_sif_row,θ))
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
    convolve_response!(J.work.convolved_matrix,J.design.arrays.R,J.work.fine_matrix)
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
