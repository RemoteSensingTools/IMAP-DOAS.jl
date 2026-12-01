abstract type SpectroscopySource end
struct PreparedDepth <: SpectroscopySource end
struct PreparedCrossSection <: SpectroscopySource end
struct AbscoTable <: SpectroscopySource
    path::String
end
struct InterpolatedTable <: SpectroscopySource
    path::String
end
struct HitranLines <: SpectroscopySource
    path::String
    edition::String
end

struct PreparedResponse end
struct MeasuredResponse end

function spectroscopy_config(tables, directory)
    providers = Dict{String,SpectroscopySource}()
    formats = Dict("absco" => AbscoTable, "interpolation_lut" => InterpolatedTable, "hitran" => HitranLines)
    for (species, table) in tables
        path = "spectroscopy.$species"
        fields(table, ("source", "file", "edition"), path)
        source = required(table, "source", path)
        if source in ("prepared", "cross_section")
            length(table) == 1 || throw(ArgumentError("$path: this source uses scene datasets"))
            providers[species] = source == "prepared" ? PreparedDepth() : PreparedCrossSection()
            continue
        end
        kind = choice(formats, source, "$path.source")
        file = normpath(joinpath(directory, required(table, "file", path)))
        if kind === HitranLines
            edition = String(required(table, "edition", path))
            providers[species] = HitranLines(file, edition)
        else
            haskey(table, "edition") && throw(ArgumentError("$path.edition requires hitran"))
            providers[species] = kind(file)
        end
    end
    return providers
end
function gas_column(g,id)
    sample(g,"dry_air_column") .* sample(g,"prior_vmr/$id")
end
depth_from(::PreparedDepth,g,id,λ,p) = sample(g,"optical_depth/$id")
depth_from(::PreparedCrossSection,g,id,λ,p) =
    sample(g,"cross_section_cm2/$id") .* reshape(gas_column(g,id),1,:)
instrument_response(::PreparedResponse,g,λ,d,T) = response(g,length(d),length(λ),T)
function instrument_response(::MeasuredResponse,g,λ,d,T)
    applicable(response_matrix,λ,d,g) || throw(ArgumentError("load InstrumentOperator to use measured ILS"))
    T.(response_matrix(λ,d,g))
end
