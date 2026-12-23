# Gas profile priors: layered and EOF (profile-mode) states, their prior covariance and
# the coupled prior root passed to the solver.

using LinearAlgebra: cholesky, Symmetric, issymmetric, isposdef, eigen

"""
    ProfilePrior(mean, covariance; reason=nothing)

Gaussian prior in the *fitted coordinates*, in the declared order of the
pressure layers or modes. Supply a symmetric positive-definite covariance.
"""
struct ProfilePrior
    mean::Vector{Float64}
    covariance::Matrix{Float64}
    reason::Union{Nothing,String}
    function ProfilePrior(mean,covariance::AbstractMatrix;reason=nothing)
        μ, S = collect(Float64,mean), Matrix{Float64}(covariance)
        size(S)==(length(μ),length(μ)) && !isempty(μ) && all(isfinite,μ) &&
            all(isfinite,S) && issymmetric(S) && isposdef(S) ||
            throw(ArgumentError("profile prior requires finite means and a symmetric positive definite covariance of matching size"))
        return new(μ,S,reason)
    end
end

# The scalar view carries the block through state ordering, preparation and audit.
struct ProfileMarginal <: AbstractStatePrior
    profile::String
    block::ProfilePrior
    ids::Vector{String}
    index::Int
    reason::Union{Nothing,String}
end
configured_mean(p::ProfileMarginal,state) = p.block.mean[p.index]
configured_sigma(p::ProfileMarginal) = sqrt(p.block.covariance[p.index,p.index])
function resolve_base(p::ProfileMarginal,state,context,upper)
    (; mean=configured_mean(p,state), sigma=configured_sigma(p), mean_source="profile_prior:$(p.profile)",
       sigma_source="profile_covariance:$(p.profile)")
end
prior_description(p::ProfileMarginal) = "$(p.block.mean[p.index]) ± $(configured_sigma(p)) ($(p.profile) covariance)"

"""
    ColumnScale(id, gas; prior, kwargs...)

Fit one multiplier of the entire supplied gas profile. Equivalent to
`State(id, GasScale(); species=gas, prior, kwargs...)`.
"""
ColumnScale(id,gas;kwargs...) = State(id,GasScale();species=gas,kwargs...)

const GasProfileBasis = Union{PressureLayers,ProfileModes,ArchivedOCOSubcolumns}

"""
    GasProfile(id, gas, basis; prior, lower, upper, step)

Fit one multiplier per `PressureLayers` interval or `ArchivedOCOSubcolumns`
group, or one signed amplitude per column of `ProfileModes`. A modal profile
is `vmr_ref .* (1 .+ U*a)`. Physical pressure profiles retain the reference VMR
outside the declared range. Archived OCO spectra sum their declared groups. Use a scalar
state prior for independent coordinates or a `ProfilePrior` for covariance.
Set `step` to a positive finite difference increment in the dimensionless
profile coordinates to use that increment for every state in the profile.
Include the profile in the model and in each window's `states`.
"""
struct GasProfile{B<:GasProfileBasis,S<:Tuple}
    id::String
    basis::B
    states::S
end

function GasProfile(id,gas,basis::GasProfileBasis;prior=Uninformative(),lower=nothing,upper=nothing,step=nothing)
    isnothing(step) || (step isa Real && !(step isa Bool) && isfinite(step) && step > 0) ||
        throw(ArgumentError("a gas-profile step must be positive and finite"))
    modal = basis isa ProfileModes
    n = profile_size(basis)
    ids = [string(id,modal ? "_mode" : "_layer",j) for j in 1:n]
    prior isa Union{AbstractStatePrior,ProfilePrior} || throw(ArgumentError("expected a gas-profile prior"))
    prior isa ProfilePrior && length(prior.mean)!=n && throw(DimensionMismatch("one prior coordinate per layer or mode"))
    # This default rectangle bounds each mode contribution by 1/n. Scientists
    # can supply a different box when supported by their physical prior.
    radii = modal ? vec(1 ./ (n .* maximum(abs,basis.vectors;dims=1))) : fill(Inf,n)
    lo = expand_limit(lower,modal ? -radii : zeros(n),n)
    hi = expand_limit(upper,radii,n)
    if modal
        all(isfinite,lo) && all(isfinite,hi) || throw(ArgumentError("profile mode bounds must be finite"))
        valid_mode_box(basis.vectors,lo,hi) || throw(ArgumentError("mode bounds allow negative gas VMR"))
    else
        all(>=(0),lo) || throw(ArgumentError("layer scale bounds must preserve nonnegative gas VMR"))
    end
    states = ntuple(n) do j
        law = prior isa ProfilePrior ? ProfileMarginal(String(id),prior,ids,j,prior.reason) : prior
        kind,pressure = profile_coordinate(basis,j)
        increment = isnothing(step) ? state_defaults(kind).step : step
        State(ids[j],kind;species=gas,pressure_hpa=pressure,prior=law,lower=lo[j],upper=hi[j],step=increment)
    end
    return GasProfile(String(id),basis,states)
end
profile_size(b::PressureLayers) = length(b.edges_hpa)-1
profile_size(b::ArchivedOCOSubcolumns) = length(b.fractions)
profile_size(b::ProfileModes) = size(b.vectors,2)
profile_coordinate(b::PressureLayers,j) = GasScale(),(b.edges_hpa[j],b.edges_hpa[j+1])
profile_coordinate(b::ArchivedOCOSubcolumns,j) = ArchivedOCOSubcolumn(b.fractions[j]),nothing
profile_coordinate(b::ProfileModes,j) = ProfileMode(b,j),extrema(b.pressure_edges_hpa)
function valid_mode_box(U,lo,hi)
    worst = sum(min.(U .* lo',U .* hi');dims=2)
    return minimum(worst) >= -1-MODE_BOX_ULPS*eps()
end
function expand_limit(value,default,n)
    isnothing(value) && return default
    value isa Real && return fill(Float64(value),n)
    length(value)==n || throw(DimensionMismatch("one bound per profile coordinate"))
    return collect(Float64,value)
end

component_states(s::State) = (s,)
component_states(p::GasProfile) = p.states
component_states(::Window) = ()
function component_state_names(components,path)
    components isa Union{Tuple,AbstractVector} || throw(ArgumentError("$path must contain distinct names"))
    names = (name for c in components for name in (c isa Union{State,GasProfile} ? (s.id for s in component_states(c)) : (c,)))
    return distinct_names(collect(names),path)
end

function validate_profile_groups(windows,groups,states)
    for group in groups
        ids = Set(id for i in group for id in windows[i].states)
        for s in states
            s.id in ids || continue
            p = s.prior
            p isa ProfileMarginal && !issubset(p.ids,ids) &&
                throw(ArgumentError("all coordinates of correlated profile $(p.profile) must be fitted jointly"))
        end
    end
end

function profile_prior_root(states,σ::Matrix{T}) where T
    q,b = size(σ)
    root = zeros(T,q,q,b)
    for j in 1:b, i in 1:q
        root[i,i,j] = inv(σ[i,j])
    end
    for s in states
        p = s.prior
        p isa ProfileMarginal || continue
        p.index == 1 || continue
        ix = [only(findall(t->t.id==id,states)) for id in p.ids]
        block = T.(inv(cholesky(Symmetric(p.block.covariance)).L))
        for j in 1:b
            root[ix,ix,j] = block
        end
    end
    return root
end

function profile_matrix(rows,path)
    rows isa AbstractVector && !isempty(rows) && all(r->r isa AbstractVector && !isempty(r) &&
        length(r)==length(first(rows)) && all(x->x isa Real,r),rows) ||
        throw(ArgumentError("$path requires a rectangular array of numeric rows"))
    return Float64[rows[i][j] for i in eachindex(rows), j in eachindex(first(rows))]
end
function parse_profile(id,table,directory)
    path = "profiles.$id"
    fields(table,("species","pressure_edges_hpa","oco_pressure_fractions","modes","prior","lower","upper","step"),path)
    basis = if haskey(table,"oco_pressure_fractions")
        !(haskey(table,"pressure_edges_hpa") || haskey(table,"modes")) ||
            throw(ArgumentError("$path.oco_pressure_fractions is a separate profile basis"))
        ArchivedOCOSubcolumns(table["oco_pressure_fractions"])
    else
        edges = real_numbers(required(table,"pressure_edges_hpa",path),"$path.pressure_edges_hpa")
        haskey(table,"modes") ? ProfileModes(edges,profile_matrix(table["modes"],"$path.modes")) : PressureLayers(edges)
    end
    prior = if !haskey(table,"prior")
        Uninformative()
    elseif table["prior"] isa AbstractDict && get(table["prior"],"kind",nothing) == "profile_gaussian"
        spec = table["prior"]
        fields(spec,("kind","mean","covariance","reason"),"$path.prior")
        ProfilePrior(real_numbers(required(spec,"mean","$path.prior"),"$path.prior.mean"),
                     profile_matrix(required(spec,"covariance","$path.prior"),"$path.prior.covariance");reason=optional_text(spec,"reason","$path.prior"))
    else
        parse_prior(table["prior"],"$path.prior",directory)
    end
    return GasProfile(id,required(table,"species",path),basis;prior,lower=profile_limit(table,"lower",path),
        upper=profile_limit(table,"upper",path),step=get(table,"step",nothing))
end
"""The bounds under `key`: a list with one per layer or mode, one number for all, or `nothing` for the default."""
profile_limit(table,key,path) = profile_limit(get(table,key,nothing),"$path.$key")
profile_limit(::Nothing,path) = nothing
profile_limit(limits::AbstractVector,path) = real_numbers(limits,path)
profile_limit(limit,path) = real_number(limit,path)
function expand_profile_names(table,profiles)
    isempty(profiles) && return table
    names = get(table,"states",())
    names isa Union{Tuple,AbstractVector} || throw(ArgumentError("window states must be a list"))
    expanded = [get(profiles,id,id) for id in names]
    return merge(table,Dict("states"=>expanded))
end

"""
    eigenprofile(id, gas, layers::PressureLayers, covariance; nmodes, kwargs...)

Retain the leading eigenvectors of the supplied covariance of fractional VMR
perturbations about the reference profile. The eigenvectors are orthonormal
in the supplied pressure-bin coordinates. Mode centers are zero and their
prior variances are the corresponding eigenvalues. Supply already weighted
modes via `ProfileModes` for a different vertical metric.
"""
function eigenprofile(id,gas,layers::PressureLayers,covariance::AbstractMatrix;nmodes,kwargs...)
    n = length(layers.edges_hpa)-1
    size(covariance)==(n,n) && issymmetric(covariance) && all(isfinite,covariance) ||
        throw(ArgumentError("expected a finite symmetric covariance on the pressure intervals"))
    nmodes isa Integer && !(nmodes isa Bool) && 1<=nmodes<=n || throw(ArgumentError("invalid number of profile modes"))
    decomposition = eigen(Symmetric(Matrix{Float64}(covariance)))
    values = decomposition.values
    tol = n*eps(maximum(abs,values))
    first(values)>=-tol || throw(ArgumentError("mode covariance must be positive semidefinite"))
    ix = n:-1:n-nmodes+1
    minimum(values[ix])>tol || throw(ArgumentError("requested more modes than the covariance rank"))
    basis = ProfileModes(layers.edges_hpa,decomposition.vectors[:,ix])
    prior = ProfilePrior(zeros(nmodes),Diagonal(values[ix]);reason="leading eigenmodes of supplied fractional VMR covariance")
    return GasProfile(id,gas,basis;prior,kwargs...)
end
