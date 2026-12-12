# Source hashes of IMAPDOAS and its sibling packages, written to every product.

const SOFTWARE_SOURCE_HASH_SCHEME = "sha256-tree-v1"

function software_source_sha256(root::AbstractString; track=false)
    files = Tuple{String,String}[]
    function add_file(path)
        relative = relpath(path,root)
        Sys.iswindows() && (relative = replace(relative,'\\'=>'/'))
        push!(files,(relative,path))
    end
    project = joinpath(root,"Project.toml")
    isfile(project) || throw(ArgumentError("software source tree lacks Project.toml: $root"))
    add_file(project)
    directories = (joinpath(root,"src"),joinpath(root,"ext"))
    # Watch root membership only when a source directory could be added.
    track && !all(isdir,directories) && include_dependency(root)
    for directory in directories
        isdir(directory) || continue
        for (base,_,names) in walkdir(directory)
            track && include_dependency(base)
            for name in names
                path = joinpath(base,name)
                isfile(path) && add_file(path)
            end
        end
    end
    manifest = IOBuffer()
    write(manifest,SOFTWARE_SOURCE_HASH_SCHEME,UInt8(0))
    for (relative,path) in sort!(files;by=first)
        track && include_dependency(path)
        write(manifest,relative,UInt8(0),open(sha256,path))
    end
    return bytes2hex(sha256(seekstart(manifest)))
end

function software_source_sha256(mod::Module)
    directory = pkgdir(mod)
    isnothing(directory) && throw(ArgumentError("cannot find source tree for $mod"))
    return software_source_sha256(directory;track=true)
end

function write_instrument_software_provenance! end

function write_software_provenance!(attributes,run)
    attributes["software_source_hash_scheme"] = SOFTWARE_SOURCE_HASH_SCHEME
    attributes["julia_version"] = string(VERSION)
    attributes["imapdoas_source_sha256"] = SOFTWARE_SOURCE_SHA256.imapdoas
    attributes["optimal_estimation_source_sha256"] = SOFTWARE_SOURCE_SHA256.optimal_estimation
    attributes["atmospheric_absorption_source_sha256"] = SOFTWARE_SOURCE_SHA256.atmospheric_absorption
    uses_instrument = run.scene isa OCOInput || any(w -> w.instrument isa MeasuredResponse,run.recipe.windows)
    if uses_instrument && applicable(write_instrument_software_provenance!,attributes)
        write_instrument_software_provenance!(attributes)
    end
    return nothing
end
