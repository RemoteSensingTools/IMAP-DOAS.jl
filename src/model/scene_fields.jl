# Field access to prepared scenes, in-memory dictionaries and native windows (`sample`,
# `quantity`, `optional`), so preparation reads every input the same way.

function sample(g::Union{Group,File},key)
    haskey(g,key) || throw(ArgumentError("$(HDF5.name(g)) has no dataset $key"))
    node = g[key]
    try
        node isa Dataset || throw(ArgumentError("$key must be a dataset"))
        read(node)
    finally
        close(node)
    end
end
sample(g::AbstractDict,key) = get(() -> throw(ArgumentError("the scene window has no dataset $key")),g,key)
sample(g,key::Symbol) = sample(g,String(key))
sample(g::AbstractDict,key::Symbol) = sample(g,String(key))
sample(g::Union{Group,File},key::Symbol) = sample(g,String(key))
has_sample(g,key::Symbol) = haskey(g,String(key))
has_prepared_vmr(g,gas) = haskey(g,"prior_vmr/$gas")
optional(g,key::Symbol,default) = optional(g,String(key),default)
quantity(g,key::Symbol,default) = quantity(g,String(key),default)

function subgroup(g,key)
    node = g[key]
    if !(node isa Union{AbstractDict,Group})
        g isa Union{Group,File} && close(node)
        throw(ArgumentError("$key must be a group"))
    end
    return node
end

function with_subgroup(f,g::Union{Group,File},key)
    group = subgroup(g,key)
    try
        return f(group)
    finally
        close(group)
    end
end
optional(g,k,default) = haskey(g,k) ? sample(g,k) : default
function quantity(g,k,default)
    haskey(g,k) && return sample(g,k)
    g isa AbstractDict && return default
    attrs = attributes(g)
    haskey(attrs,k) ? read(attrs,k) : default
end
response_input(g) = g["response"]

# Prepared files store an ILS as a dense dataset or a group of CSC arrays.
function response(g::Union{Group,File},n,m,::Type{T}) where T
    node = g["response"]
    try
        node isa Group && return sparse_response(node,n,m,T)
        node isa Dataset || throw(ArgumentError("response must be a dataset or CSC group"))
        size(node)==(n,m) || throw(DimensionMismatch("response must be detector × wavelength"))
        return check_response_normalization(scene_matrix(T,read(node)))
    finally
        close(node)
    end
end

function sparse_response(r,n,m,::Type{T}) where T
    colptr = scene_vector(Int,sample(r,"colptr"))
    rows = scene_vector(Int,sample(r,"rowval"))
    vals = scene_vector(T,sample(r,"nzval"))
    length(colptr)==m+1 && first(colptr)==1 && last(colptr)==length(rows)+1 &&
        issorted(colptr) && length(rows)==length(vals) && all(i->1<=i<=n,rows) ||
        throw(ArgumentError("invalid CSC instrument response"))
    return check_response_normalization(SparseMatrixCSC(n,m,colptr,rows,vals))
end

function response(g,n,m,::Type{T}) where T
    r = response_input(g)
    if r isa Union{NormalizedILS,CachedNativeResponse}
        size(r.matrix)==(n,m) || throw(DimensionMismatch("response must be detector × wavelength"))
        return eltype(r.matrix) === T ? copy(r.matrix) : T.(r.matrix)
    elseif r isa Union{Group,AbstractDict}
        return sparse_response(r,n,m,T)
    end
    a = T.(sample(g,:response))
    size(a)==(n,m) || throw(DimensionMismatch("response must be detector × wavelength"))
    return check_response_normalization(a)
end
function fire_marker(node)
    value = quantity(node,"is_fire",false)
    value isa Integer && value in (0,1) || throw(ArgumentError("sounding is_fire must be 0 or 1"))
    return !iszero(value)
end

function read_sounding(node,r,T,frame,footprint,sources; sounding_id=0, is_fire=false,
                       quality_flag=quantity(node,"quality_flag",quantity(node,"l1b_sounding_quality_flag",0)))
    opened = node isa Union{Group,File} ? Group[] : nothing
    try
        windows = map(r.windows) do w
            path = "windows/$(w.id)"
            haskey(node,path) || throw(ArgumentError("scene lacks $path"))
            input = subgroup(node,path)
            isnothing(opened) || push!(opened,input)
            check_scene_datasets(input,w,sources.scene_names)
            return input
        end
        return read_sounding_windows(windows,r,T,frame,footprint,sources;sounding_id,is_fire,quality_flag)
    finally
        isnothing(opened) || foreach(close,opened)
    end
end
