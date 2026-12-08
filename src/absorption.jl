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

scene_broadener(g,id) = optional(g,"broadener_vmr/$id",nothing)
window_spectroscopy(g,sources,id) = get(sources.spectroscopy,id,PreparedDepth())

layer_profile(model,values) = values
layer_profile(::Union{AA.AbscoLUT,AA.InterpolationModel,AA.LineByLineModel},values) =
    scene_vector(Float64,values)

depth_from(model::AA.AbstractCrossSectionModel,g,id,λ,p; broadener=scene_broadener(g,id)) =
    depth_from(layer_depth,model,g,id,λ,p;broadener)

function depth_from(evaluate,model::AA.AbstractCrossSectionModel,g,id,λ,p; broadener)
    if has_sample(g,:detector_pixel) && model isa Union{AA.InterpolationModel,AA.AbscoLUT}
        bounds = extrema(model.ν)
        bounds[1] <= 1e7/last(λ) && 1e7/first(λ) <= bounds[2] ||
            throw(ArgumentError("$id spectroscopy table does not span the native window including ILS wings and Doppler shifts"))
    end
    temperature = layer_profile(model,sample(g,:temperature_k))
    broadener_profile = isnothing(broadener) ? nothing : layer_profile(model,broadener)
    return evaluate(model,λ,p,temperature,gas_column(g,id),broadener_profile,is_archived_oco_atmosphere(g))
end

# Keep the column's native arithmetic precision when multiplying by sigma.
function layer_depth(model,λ,p,temperature,column,broadener_profile,archived)
    if archived
        # The archive's recursive pressure interfaces give signed path weights.
        depth = optical_depth(model,λ,p,temperature,abs.(column); broadener_vmr=broadener_profile)
        for k in eachindex(column)
            if column[k] < 0
                @views depth[:,k] .*= -1
            end
        end
        return depth
    end
    return optical_depth(model,λ,p,temperature,column; broadener_vmr=broadener_profile)
end

archived_water_broadener(model,p) = nothing
# Use the dry lookup for ABSCO because water self broadening is already in p.
archived_water_broadener(::AA.AbscoLUT,p) = zeros(length(p))
archived_water_broadener(model::AA.LineByLineModel,p) = iszero(model.vmr) ? nothing : zeros(length(p))
function archived_water_broadener(model::AA.InterpolationModel,p)
    iszero(model.vmr) || throw(ArgumentError("archived OCO water needs a dry interpolation table"))
    return nothing
end

function archived_depth_from(model::AA.AbstractCrossSectionModel,g,id,λ,p)
    id == "H2O" || return depth_from(model,g,id,λ,p)
    return depth_from(model,g,id,λ,p; broadener=archived_water_broadener(model,p))
end

supports_absco_subcolumns(::AbstractLayerOptics,backend,precision,transport,w,g,states) = false

function supports_absco_subcolumns(::ArchivedAbscoSubcolumnOptics,::NVIDIA,::Type{Float32},
                                   ::NonScattering,w,g,states)
    return quantity(g,:native_band,0) != 0 && is_archived_oco_atmosphere(g) && isempty(w.fixed_gases) &&
        all(s -> s.kind isa ArchivedOCOSubcolumn || (s.kind isa Shift && isempty(s.species)),states)
end

function absco_subcolumn_band(binding,lut,λ)
    binding isa BandedAbsco && lut isa AA.AbscoLUT{Float32,Vector{Float64}} &&
        lut.architecture isa AA.Architectures.GPU || return nothing
    lo,hi = 1e7/last(λ),1e7/first(λ)
    first(lut.ν) <= lo <= hi <= last(lut.ν) || return nothing
    try
        return AA.Crosssections._absco_bracketing_range(lut.ν,lo,hi)
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
end

function archived_absco_subcolumns(lut,g,gas,λ,pressure,masks,band)
    column = gas_column(g,gas)
    weights = hcat((column .* mask for mask in masks)...)
    broadener = gas == "H2O" ? archived_water_broadener(lut,pressure) : scene_broadener(g,gas)
    isnothing(broadener) && length(lut.vmr)>1 &&
        throw(ArgumentError("ABSCO with multiple broadener nodes requires a broadener_vmr profile"))
    wet = isnothing(broadener) ? zeros(length(pressure)) : layer_profile(lut,broadener)
    temperature = layer_profile(lut,sample(g,:temperature_k))
    result = Array(AA.Crosssections.compute_absco_subcolumns(lut,reverse(1e7 ./ λ),
        pressure,temperature,wet,weights;spectral_band=band))
    return reverse!(result;dims=1)
end
archived_depth_from(model,g,id,λ,p) = depth_from(model,g,id,λ,p)

use_float32_layer_depth(backend,precision,provider,g) = false

function window_layer_depth(::Type{T},backend,provider,g,gas,λ,p,archived_gas) where T
    if use_float32_layer_depth(backend,T,provider,g)
        broadener = archived_gas && gas == "H2O" ? archived_water_broadener(provider,p) : scene_broadener(g,gas)
        return depth_from(float32_layer_depth,provider,g,gas,λ,p;broadener)
    end
    depth = archived_gas ? archived_depth_from(provider,g,gas,λ,p) : depth_from(provider,g,gas,λ,p)
    return depth_matrix(T,provider,depth)
end

function float32_layer_depth(model,λ,p,t,column,broadener,archived)
    magnitude = archived ? abs.(column) : column
    σ = optical_depth_sections(model,λ,p,t,magnitude,broadener)
    depth = Matrix{Float32}(undef,size(σ))
    if archived
        # Preserve multiplication in the promoted type and apply the archived sign before casting.
        for k in eachindex(column)
            if column[k] < 0
                @views depth[:,k] .= (σ[:,k] .* magnitude[k]) .* -1
            else
                @views depth[:,k] .= σ[:,k] .* magnitude[k]
            end
        end
    else
        depth .= σ .* reshape(magnitude,1,:)
    end
    return depth
end

hydrostatic_moist_mass(width_hpa) = (100 / 9.80665) * width_hpa
dry_molecular_column(moist_mass,q) = (6.02214076e23 / (1e4 * 0.0289647)) * (1-q) * moist_mass

function effective_oxygen_slab(model::AA.AbscoLUT,λ,surface,upper,temperature,humidity,oxygen_vmr)
    length(model.vmr)==1 && iszero(only(model.vmr)) ||
        throw(ArgumentError("effective O₂ path pressure requires the zero-broadener ABSCO slice"))
    0 < surface < upper < Inf && 0 <= humidity < 1 && 100 < temperature < 400 ||
        throw(ArgumentError("effective O₂ path pressure needs finite surface pressure, temperature and humidity"))
    p = eltype(model.p)(surface)
    first(model.p) <= p <= last(model.p) ||
        throw(InvalidSounding(:effective_oxygen_spectroscopy_outside_table))
    right = searchsortedfirst(model.p,p)
    left = model.p[right] == p ? right : right-1
    t = eltype(model.T)(temperature)
    all(i -> model.T[1,i] <= t <= model.T[end,i], (left,right)) ||
        throw(InvalidSounding(:effective_oxygen_spectroscopy_outside_table))
    column = dry_molecular_column(hydrostatic_moist_mass(upper-surface),humidity) * oxygen_vmr
    return vec(optical_depth(model,λ,[surface],[temperature],[column]))
end

struct BandedAbsco{L}
    lut::L
    coverage_cm1::Vector{Tuple{Float64,Float64}}
end

spectroscopy_for_window(model,λ,gas) = model
function spectroscopy_for_window(source::BandedAbsco,λ,gas)
    lo,hi = 1e7/last(λ),1e7/first(λ)
    any(r -> r[1] <= lo && hi <= r[2],source.coverage_cm1) ||
        throw(ArgumentError("$gas window including its spectral buffer crosses or falls outside the saved ABSCO slices"))
    return source.lut
end

function load_spectroscopy(s::AbscoTable, species, arch)
    lut = AA.load_absco_lut(s.path; architecture=arch)
    lut.mol == AA.resolve_molecule(species) ||
        throw(ArgumentError("ABSCO molecule $(lut.mol) does not match $species"))
    isempty(s.wavenumber_ranges_cm1) && return lut
    nodes = Array(lut.ν)
    coverage = map(s.wavenumber_ranges_cm1) do (lo,hi)
        left,right = searchsortedfirst(nodes,lo),searchsortedlast(nodes,hi)
        left < right || throw(ArgumentError("ABSCO slice $(lo)–$(hi) cm⁻¹ must contain at least two stored nodes"))
        Float64(nodes[left]),Float64(nodes[right])
    end
    return BandedAbsco(lut,coverage)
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

function cross_section_layers(model, ν, p, t, broadener)
    isnothing(broadener) || throw(ArgumentError("this spectroscopy table has a fixed broadener"))
    AA.compute_cross_section_profile(model,ν,p,t)
end

function cross_section_layers(model::AA.AbscoLUT, ν, p, t, broadener)
    isnothing(broadener) && length(model.vmr)>1 &&
        throw(ArgumentError("ABSCO with multiple broadener nodes requires a broadener_vmr profile"))
    AA.compute_cross_section_profile(model,ν,p,t; vmr=broadener)
end

function cross_section_layers(model::AA.LineByLineModel, ν, p, t, broadener)
    AA.compute_cross_section_profile(model,ν,p,t; vmr=broadener)
end

function optical_depth(model::AA.AbstractCrossSectionModel,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2;
                         broadener_vmr=nothing)
    σ = optical_depth_sections(model,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,broadener_vmr)
    return σ .* reshape(gas_column_cm2,1,:)
end

function optical_depth_sections(model,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2,broadener_vmr)
    n = length(pressure_hpa)
    n > 0 || throw(ArgumentError("spectroscopy needs at least one atmospheric layer"))
    n == length(temperature_k) == length(gas_column_cm2) || throw(DimensionMismatch("atmospheric layers"))
    !isempty(wavelength_nm) && all(x->isfinite(x) && x>0,wavelength_nm) &&
        all(>(0),diff(wavelength_nm)) || throw(ArgumentError("wavelength_nm must be positive and increasing"))
    all(x->isfinite(x) && x>0,pressure_hpa) && all(x->isfinite(x) && x>0,temperature_k) ||
        throw(ArgumentError("pressure_hpa and temperature_k must be positive"))
    all(x->isfinite(x) && x>=0,gas_column_cm2) || throw(ArgumentError("gas columns must be finite and nonnegative"))
    if !isnothing(broadener_vmr)
        length(broadener_vmr)==n || throw(DimensionMismatch("one broadener VMR is required per layer"))
        all(x->isfinite(x) && 0<=x<=1,broadener_vmr) || throw(ArgumentError("broadener VMR must be in [0, 1]"))
    end
    ν = reverse(1e7 ./ wavelength_nm)
    σ = cross_section_layers(model,ν,pressure_hpa,temperature_k,broadener_vmr)
    # Wavelength increases in the opposite direction to the wavenumber lookup.
    host = reshape(σ isa Array ? σ : Array(σ),length(ν),n)
    return view(host,size(host,1):-1:1,:)
end
