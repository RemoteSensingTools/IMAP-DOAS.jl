# Gases, isotopologues and spectroscopy bindings (which provider gives each gas's cross
# sections), and the instrument response source of a window (prepared or measured).

"""Whole-molecule absorber identified by its HITRAN molecule formula or ID."""
struct Gas
    molecule::Int
    function Gas(selector::Union{Symbol,AbstractString,Integer})
        selector isa Bool && throw(ArgumentError("a HITRAN molecule ID cannot be Boolean"))
        id = AA.resolve_molecule(selector)
        AA.molecule_symbol(id) # Reject the all-molecule sentinel and unknown numeric IDs.
        return new(id)
    end
end

"""One HITRAN local isotopologue. Its profile is the actual dry-air isotopologue VMR."""
struct Isotopologue
    gas::Gas
    isotope::Int
    function Isotopologue(gas::Gas, selector::Union{Symbol,AbstractString,Integer})
        selector isa Bool && throw(ArgumentError("a HITRAN isotopologue ID cannot be Boolean"))
        id = AA.resolve_isotopologue(gas.molecule, selector isa AbstractString ? Symbol(selector) : selector)
        abundance = AA.LineLists.abundance(gas.molecule,id)
        isfinite(abundance) && 0 < abundance <= 1 ||
            throw(ArgumentError("HITRAN isotope $id of $(AA.molecule_symbol(gas.molecule)) has no positive reference abundance"))
        return new(gas,id)
    end
end
Isotopologue(gas::Union{Symbol,AbstractString,Integer}, selector) = Isotopologue(Gas(gas),selector)

"""Return the scene and spectroscopy key for a gas absorber, such as `"CO2:2"`."""
gas_id(gas::Gas) = String(AA.molecule_symbol(gas.molecule))
gas_id(isotope::Isotopologue) = "$(gas_id(isotope.gas)):$(isotope.isotope)"
reference_abundance(isotope::Isotopologue) = AA.LineLists.abundance(isotope.gas.molecule,isotope.isotope)

function isotope_for_id(id::AbstractString)
    occursin(':',id) || return nothing
    parts = split(id,':';limit=2)
    isotope = tryparse(Int,last(parts))
    isnothing(isotope) && return nothing
    gas = try
        Gas(first(parts))
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
    return Isotopologue(gas,isotope)
end

function gas_id(name::Union{Symbol,AbstractString})
    id = String(name)
    (id in ("",".","..") || occursin('/',id)) && throw(ArgumentError("invalid gas profile name $id"))
    isotope = isotope_for_id(id)
    return isnothing(isotope) ? id : gas_id(isotope)
end

gas_id(selector) = throw(ArgumentError("a gas is a molecule name such as \"CO2\" or a table with its molecule, got $(repr(selector))"))
function gas_id(table::AbstractDict)
    fields(table,("molecule","isotope"),"gas selection")
    molecule = required(table,"molecule","gas selection")
    return haskey(table,"isotope") ? gas_id(Isotopologue(molecule,table["isotope"])) : gas_id(Gas(molecule))
end

abstract type SpectroscopySource end
const SpectroscopyBinding = Union{SpectroscopySource,AA.AbstractCrossSectionModel}
"""Use vertical optical depths tabulated on the scene’s wavelength and pressure grids."""
struct PreparedDepth <: SpectroscopySource end
"""Multiply scene cross sections by each layer’s reference gas column."""
struct PreparedCrossSection <: SpectroscopySource end
"""
    AbscoTable(path; wavenumber_ranges_cm1=[])

Load a local AtmosphericAbsorption ABSCO LUT. For a table assembled from
separate spectral slices, declare the continuous wavenumber ranges in cm⁻¹.
Each requested window, including its spectral buffer, must lie in one slice.
"""
struct AbscoTable <: SpectroscopySource
    path::String
    wavenumber_ranges_cm1::Vector{Tuple{Float64,Float64}}
    function AbscoTable(path::AbstractString;wavenumber_ranges_cm1=())
        ranges = Tuple{Float64,Float64}[]
        for interval in wavenumber_ranges_cm1
            length(interval)==2 || throw(ArgumentError("an ABSCO range requires two wavenumbers"))
            lo,hi = interval
            0 < lo < hi < Inf || throw(ArgumentError("ABSCO wavenumber bounds must be positive and increasing"))
            push!(ranges,(lo,hi))
        end
        sort!(ranges)
        all(i -> ranges[i-1][2] < ranges[i][1],2:length(ranges)) ||
            throw(ArgumentError("ABSCO wavenumber ranges must be disjoint"))
        return new(abspath(path),ranges)
    end
end
"""Load a saved AtmosphericAbsorption interpolation model during preparation."""
struct InterpolatedTable <: SpectroscopySource
    path::String
    InterpolatedTable(path::AbstractString) = new(abspath(path))
end
"""Build line-by-line spectroscopy from a HITRAN file and its edition label."""
struct HitranLines <: SpectroscopySource
    path::String
    edition::String
    HitranLines(path::AbstractString, edition::AbstractString) = new(abspath(path), edition)
end
HitranLines(path; edition) = HitranLines(path,edition)

function check_spectroscopy_provider(id,provider)
    if !isnothing(isotope_for_id(id)) && !(provider isa Union{PreparedDepth,PreparedCrossSection,HitranLines})
        throw(ArgumentError("$id requires isotopologue-specific prepared data or HITRAN lines"))
    end
    return nothing
end

"""Use the detector response matrix supplied by the scene."""
struct PreparedResponse end
"""Integrate a measured instrumental line shape with InstrumentOperator.jl."""
struct MeasuredResponse end

function spectroscopy_config(tables, directory)
    providers = Dict{String,SpectroscopyBinding}()
    formats = Dict("absco" => AbscoTable, "interpolation_lut" => InterpolatedTable, "hitran" => HitranLines)
    for (name, table) in tables
        species = gas_id(name)
        haskey(providers,species) && throw(ArgumentError("duplicate spectroscopy binding for $species"))
        path = "spectroscopy.$species"
        fields(table, ("source", "file", "edition","wavenumber_ranges_cm1"), path)
        source = required(table, "source", path)
        haskey(table,"wavenumber_ranges_cm1") && source != "absco" &&
            throw(ArgumentError("$path.wavenumber_ranges_cm1 requires absco"))
        if source in ("prepared", "cross_section")
            length(table) == 1 || throw(ArgumentError("$path: this source uses scene datasets"))
            providers[species] = source == "prepared" ? PreparedDepth() : PreparedCrossSection()
            continue
        end
        kind = choice(formats, source, "$path.source")
        file = normpath(joinpath(directory, required_text(table, "file", path)))
        if kind === HitranLines
            providers[species] = HitranLines(file, required_text(table, "edition", path))
        else
            haskey(table, "edition") && throw(ArgumentError("$path.edition requires hitran"))
            ranges = collect(get(table,"wavenumber_ranges_cm1",()))
            providers[species] = kind === AbscoTable ?
                AbscoTable(file;wavenumber_ranges_cm1=[interval(range,"$path.wavenumber_ranges_cm1") for range in ranges]) : kind(file)
        end
    end
    return providers
end
function gas_column(g,id)
    sample(g,:dry_air_column) .* prepared_vmr(g,id)
end
# Prepared depths and cross-sections are already sampled on the absorption
# grid; no table is interpolated, so `absco_interpolation` and `nodes` do not apply.
depth_from(::PreparedDepth,g,id,λ,p; absco_interpolation=nothing,nodes=nothing) = sample(g,"optical_depth/$id")
depth_from(::PreparedCrossSection,g,id,λ,p; absco_interpolation=nothing,nodes=nothing) =
    sample(g,"cross_section_cm2/$id") .* reshape(gas_column(g,id),1,:)
instrument_response(source,g,λ,d,T) = throw(ArgumentError("no instrument_response for $(typeof(source)) and scene $(typeof(g))"))
instrument_response(::PreparedResponse,g,λ,d,T) = response(g,length(d),length(λ),T)
function instrument_response(::MeasuredResponse,g,λ,d,T)
    # Native observation adapters can reuse an ILS already integrated for this footprint.
    if g isa AbstractDict && has_sample(g,:detector_pixel) && has_sample(g,:response)
        return response(g,length(d),length(λ),T)
    end
    applicable(response_matrix,λ,d,g) || throw(ArgumentError("load InstrumentOperator to use measured ILS"))
    T.(response_matrix(λ,d,g))
end
