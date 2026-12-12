# File-backed spectroscopy (HITRAN line lists, ABSCO tables) loaded into
# AtmosphericAbsorption models on the chosen architecture.

absorption_architecture(::CPU) = AA.CPU()
absorption_architecture(::NVIDIA) = AA.GPU()

# Data-backed sources are shared across all soundings in one prepare call.
# A user-supplied AA model already carries its grid, line profile and architecture.
load_spectroscopy(s::Union{PreparedDepth,PreparedCrossSection,AA.AbstractCrossSectionModel}, species, arch) = s

function concrete_values(values_by_name::Dict{String})
    value_type = Union{typeof.(collect(values(values_by_name)))...}
    return Dict{String,value_type}(values_by_name)
end

function prepare_spectroscopy(sources, backend; native=false)
    arch = absorption_architecture(backend)
    providers = Dict{String,Any}()
    for (name,source) in pairs(sources)
        id = gas_id(name)
        haskey(providers,id) && throw(ArgumentError("duplicate spectroscopy binding for $id"))
        check_spectroscopy_provider(id,source)
        providers[id] = load_spectroscopy(source,id,arch)
    end
    # Discovery is complete. Preserve the loaded model types through every sounding.
    return concrete_values(providers)
end
function load_spectroscopy(s::AbscoTable, species, arch)
    lut = AA.load_absco_lut(s.path; architecture=arch)
    lut.mol == AA.resolve_molecule(species) ||
        throw(ArgumentError("ABSCO molecule $(lut.mol) does not match $species"))
    isempty(s.wavenumber_ranges_cm1) && return lut
    nodes = AA.absco_node_wavenumbers(lut)
    slices = map(s.wavenumber_ranges_cm1) do (lo,hi)
        left,right = searchsortedfirst(nodes,lo),searchsortedlast(nodes,hi)
        left < right || throw(ArgumentError("ABSCO slice $(lo)–$(hi) cm⁻¹ must contain at least two stored nodes"))
        left:right
    end
    return BandedAbsco(lut,nodes,slices)
end

function load_spectroscopy(s::InterpolatedTable, species, arch)
    table = AA.load_interpolation_model(s.path)
    table isa AA.InterpolationModel || throw(ArgumentError("expected an AtmosphericAbsorption interpolation table"))
    typeof(table.architecture) === typeof(arch) && return table
    storage = AA.array_type(arch)
    AA.InterpolationModel(storage(table.ν),table.p,table.T,storage(table.σ),table.vmr,arch)
end

function load_spectroscopy(s::HitranLines, species, arch)
    port = AA.HitranPort(s.path; edition=s.edition)
    isotope = isotope_for_id(species)
    lines = if isnothing(isotope)
        AA.load_lines(port; mol=species)
    else
        selected = AA.load_lines(port; mol=isotope.gas.molecule, iso=isotope.isotope)
        # The loaded line list is private. Remove HITRAN's reference abundance
        # before multiplying by the scene's actual isotopologue column.
        selected.S ./= reference_abundance(isotope)
        selected
    end
    isempty(lines.ν0) && throw(ArgumentError("no HITRAN lines for $species in $(s.path)"))
    AA.LineByLineModel(lines; architecture=arch)
end
