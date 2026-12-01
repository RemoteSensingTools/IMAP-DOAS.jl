"""Prepared observation groups and their frame/footprint identities."""
struct SpectralScene{G}
    groups::G
    frame::Int
    footprint::Int
end

"""Construct wavelength-by-layer vertical optical depth from spectroscopy and columns."""
function optical_depth end
"""Construct a detector-by-fine-grid quadrature matrix from an instrument operator."""
function response_matrix end
to_backend(::CPU, a) = a
function to_backend(::NVIDIA, a)
    throw(ArgumentError("load CUDA in the active Julia environment to select backend=cuda"))
end

function sample(g::Union{Group,File},key)
    node = g[key]
    try
        node isa Dataset || throw(ArgumentError("$key must be a dataset"))
        read(node)
    finally
        close(node)
    end
end
sample(g::AbstractDict,key) = g[key]
function subgroup(g,key)
    node = g[key]
    node isa Union{AbstractDict,Group} || throw(ArgumentError("$key must be a group"))
    node
end
optional(g,k,default) = haskey(g,k) ? sample(g,k) : default
function quantity(g,k,default)
    haskey(g,k) && return sample(g,k)
    g isa AbstractDict && return default
    attrs = attributes(g)
    haskey(attrs,k) ? read(attrs[k]) : default
end
function grid(g,k)
    v = Vector{Float64}(sample(g,k))
    length(v)>=2 && all(isfinite,v) && all(diff(v).>0) || throw(ArgumentError("$k must increase strictly"))
    v
end

function response(g,n,m,::Type{T}) where T
    r = g["response"]
    if r isa Union{Group,AbstractDict}
        colptr = Int.(sample(r,"colptr"))
        rows = Int.(sample(r,"rowval"))
        vals = T.(sample(r,"nzval"))
        length(colptr)==m+1 && first(colptr)==1 && last(colptr)==length(rows)+1 &&
            issorted(colptr) && length(rows)==length(vals) && all(i->1<=i<=n,rows) ||
            throw(ArgumentError("invalid CSC instrument response"))
        a = SparseMatrixCSC(n,m,colptr,rows,vals)
    else
        a = T.(sample(g,"response"))
    end
    size(a)==(n,m) || throw(DimensionMismatch("response must be detector × wavelength"))
    all(isapprox.(vec(sum(a;dims=2)),1;atol=2e-4)) || throw(ArgumentError("instrument response does not preserve a constant spectrum"))
    a
end
function bycolumn(x,n,T)
    ndims(x) in (1,2) && size(x,1)==n || throw(DimensionMismatch("spectra must be detector × sounding"))
    m = reshape(T.(x),n,:)
    size(m,2)>0 || throw(ArgumentError("expected at least one observation"))
    m
end
function per_sounding(v,n,T)
    x = v isa Number ? fill(T(v),n) : vec(T.(v))
    length(x)==n || throw(DimensionMismatch("expected $n geometry values"))
    all(isfinite,x) || throw(ArgumentError("nonfinite sounding geometry"))
    x
end

function read_window(g,w,states,::Type{T},providers) where T
    λ = grid(g,"wavelength_nm")
    d = grid(g,"detector_nm")
    sel = findall(x->w.range_nm[1]<=x<=w.range_nm[2],d)
    isempty(sel) && throw(ArgumentError("windows.$(w.id).range_nm contains no detectors"))
    R = instrument_response(w.instrument,g,λ,d,T)[sel,:]
    y = bycolumn(sample(g,"radiance"),length(d),T)[sel,:]
    noise = bycolumn(sample(g,"noise_sigma"),length(d),T)[sel,:]
    size(y)==size(noise) || throw(DimensionMismatch("radiance and noise_sigma differ"))
    b = size(y,2)
    solar_wl = haskey(g,"solar_wavelength_nm") ? grid(g,"solar_wavelength_nm") : λ
    abs_wl = haskey(g,"absorption_wavelength_nm") ? grid(g,"absorption_wavelength_nm") : λ
    solar = vec(T.(sample(g,"solar")))
    length(solar)==length(solar_wl) && all(isfinite,solar) || throw(ArgumentError("solar table does not match its grid"))
    pressure = vec(Float64.(optional(g,"pressure_hpa",Float64[])))
    all(x -> isfinite(x) && x > 0, pressure) || throw(ArgumentError("pressure_hpa must contain positive finite layer pressures"))
    # Store only optical depths actually used by this window.
    gas_states = filter(s->s.kind isa Union{GasScale,GasLogScale},states)
    gases = unique(vcat(w.fixed_gases,[s.species for s in gas_states]))
    τ = Dict{String,Matrix{T}}()
    for gas in gases
        τ[gas] = Matrix{T}(depth_from(get(providers,gas,PreparedDepth()),g,gas,abs_wl,pressure))
        size(τ[gas])==(length(abs_wl),length(pressure)) && all(isfinite,τ[gas]) ||
            throw(ArgumentError("invalid optical_depth/$gas in $(w.id)"))
    end
    fixed = zeros(T,length(abs_wl))
    coefficients = zeros(T,length(abs_wl),length(states))
    pressure_depth = zeros(T,length(abs_wl),0)
    curvature = similar(pressure_depth)
    edges = T[]
    pstate = findfirst(s->s.kind isa ReflectorPressure,states)
    for gas in gases
        assigned = falses(length(pressure))
        for (j,s) in pairs(states)
            s.species == gas || continue
            chosen = (s.pressure_hpa[1] .< pressure) .& (pressure .<= s.pressure_hpa[2])
            any(chosen) || throw(ArgumentError("state $(s.id) contains no pressure layers"))
            coefficients[:,j] = vec(sum(τ[gas][:,chosen];dims=2))
            assigned .|= chosen
        end
        if !isnothing(pstate) && gas in w.fixed_gases
            raw_edges = T.(sample(g,"pressure_edges_hpa"))
            length(raw_edges)==length(pressure)+1 && all(diff(raw_edges).>0) ||
                throw(ArgumentError("pressure_edges_hpa must bracket each layer in increasing order"))
            if isempty(edges)
                edges = raw_edges
                pressure_depth = zeros(T,size(τ[gas]))
                curvature = zeros(T,size(τ[gas]))
            end
            pressure_depth .+= τ[gas]
            if haskey(g,"optical_depth_quadratic/$gas")
                curvature .+= sample(g,"optical_depth_quadratic/$gas")
            end
        else
            fixed .+= vec(sum(τ[gas][:,.!assigned];dims=2))
        end
    end
    !isnothing(pstate) && isempty(edges) && throw(ArgumentError("reflector_pressure needs fixed gas layer optics"))
    ref = sum(w.range_nm)/2
    centered(x) = T.(x .- ref)
    emission = T.(optional(g,"sif_shape",ones(T,length(λ))))
    length(emission)==length(λ) || throw(DimensionMismatch("sif_shape must use wavelength_nm"))
    # A tabulated shape must be supplied normalized at the recipe reporting wavelength.
    if haskey(g,"sif_shape") && !(w.emission isa NoEmission)
        r = quantity(g,"sif_reference_nm",NaN)
        r ≈ w.reference_nm || throw(ArgumentError("sif_reference_nm must equal windows.$(w.id).reference_nm"))
    end
    geom(k,dflt) = per_sounding(quantity(g,k,dflt),b,T)
    sun = geom("incident_airmass",1)
    view = geom("viewing_airmass",1)
    all(>=(0),sun) && all(>=(0),view) || throw(ArgumentError("negative optical path air mass"))
    all(>(0),sun .+ view) || throw(ArgumentError("total optical air mass must be positive"))
    # Compute the translation in double precision before converting centered wavelengths.
    tel = per_sounding(quantity(g,"telluric_doppler_factor",1),b,Float64)
    sol = tel .* per_sounding(quantity(g,"solar_doppler_factor",1),b,Float64)
    all(>(0),tel) && all(>(0),sol) || throw(ArgumentError("nonpositive Doppler factor"))
    priors = Dict(s.id=>(mean=Float64(optional(g,"prior_mean/$(s.id)",s.mean)),
                         sigma=Float64(optional(g,"prior_sigma/$(s.id)",s.sigma)),
                         upper=Float64(optional(g,"prior_upper/$(s.id)",s.upper))) for s in states)
    dry = Float64.(optional(g,"dry_air_column",Float64[]))
    vmr = Dict(gas=>Float64.(sample(g,"prior_vmr/$gas")) for gas in gases if haskey(g,"prior_vmr/$gas"))
    if !isempty(vmr)
        length(dry) == length(pressure) && all(x -> isfinite(x) && x >= 0, dry) && sum(dry)>0 ||
            throw(ArgumentError("dry_air_column must give finite layer columns with positive total"))
        all(v -> length(v)==length(dry) && all(x -> isfinite(x) && x >= 0, v),values(vmr)) ||
            throw(ArgumentError("prior_vmr must contain finite mole fractions by layer"))
    end
    (;w,states,ref,λ=centered(λ),d=centered(d[sel]),solar_wl=centered(solar_wl),abs_wl=centered(abs_wl),
      solar,emission,R,y,noise,pressure,dry,vmr,priors,water_anchor=Float64(quantity(g,"h2o_anchor_kg_m2",1)),
      fixed,coefficients,pressure_depth,curvature,edges,sun,view,tel=T.(tel),sol=T.(sol),
      tel_offset=T.(ref .* (1 .- tel)),sol_offset=T.(ref .* (1 .- sol)))
end

function connected_windows(windows)
    groups = Vector{Vector{Int}}()
    for (i,w) in pairs(windows)
        linked = findall(group->any(k->!isdisjoint(w.states,windows[k].states),group),groups)
        merged = reduce(vcat,groups[linked];init=Int[])
        deleteat!(groups,linked)
        push!(groups,sort!(push!(merged,i)))
    end
    sort!(groups;by=first)
end
function read_sounding(node,r,T,frame,footprint,providers)
    data = map(r.windows) do w
        haskey(node,"windows/$(w.id)") || throw(ArgumentError("scene lacks windows/$(w.id)"))
        states = window_states(r, w)
        read_window(subgroup(node,"windows/$(w.id)"),w,states,T,providers)
    end
    groups = map(connected_windows(r.windows)) do ix
        Tuple(data[i] for i in ix)
    end
    SpectralScene(groups,frame,footprint)
end
"""Read prepared spectra, validate dimensions, and build the independent or joint window groups."""
function prepare(recipe::Recipe,path::AbstractString; precision=Float64, backend=CPU(), spectroscopy=recipe.spectroscopy)
    providers = prepare_spectroscopy(spectroscopy, backend)
    h5open(path,"r") do f
        if haskey(f,"soundings")
            return map(sort(collect(keys(subgroup(f,"soundings"))))) do key
                node = subgroup(f,"soundings/$key")
                read_sounding(node,recipe,precision,Int(quantity(node,"frame",0)),Int(quantity(node,"footprint",0)),providers)
            end
        end
        [read_sounding(f,recipe,precision,0,0,providers)]
    end
end
prepare(r::Run) = prepare(r.recipe,r.scene;precision=r.precision,backend=r.backend)



"""Prepare in-memory instrument data. Keys are window IDs, values map scene dataset paths to arrays."""
function prepare(r::Recipe, windows::AbstractDict; precision=Float64, frame=0, footprint=0,
                 backend=CPU(), spectroscopy=r.spectroscopy)
    node = Dict("windows/$id"=>data for (id,data) in pairs(windows))
    read_sounding(node,r,precision,frame,footprint,prepare_spectroscopy(spectroscopy,backend))
end
