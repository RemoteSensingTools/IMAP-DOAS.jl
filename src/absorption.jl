import AtmosphericAbsorption as AA

absorption_architecture(::CPU) = AA.CPU()
absorption_architecture(::NVIDIA) = AA.GPU()

# Data-backed sources are shared across all soundings in one prepare call.
# A user-supplied AA model already carries its grid, line profile and architecture.
load_spectroscopy(s::Union{PreparedDepth,PreparedCrossSection,AA.AbstractCrossSectionModel}, species, arch) = s

function prepare_spectroscopy(sources, backend)
    arch = absorption_architecture(backend)
    Dict(id => load_spectroscopy(source,id,arch) for (id,source) in pairs(sources))
end

function depth_from(model::AA.AbstractCrossSectionModel,g,id,λ,p)
    broadener = optional(g,"broadener_vmr/$id",nothing)
    optical_depth(model,λ,p,sample(g,"temperature_k"),gas_column(g,id); broadener_vmr=broadener)
end

function load_spectroscopy(s::AbscoTable, species, arch)
    lut = AA.load_absco_lut(s.path; architecture=arch)
    lut.mol == AA.resolve_molecule(species) ||
        throw(ArgumentError("ABSCO molecule $(lut.mol) does not match $species"))
    lut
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
    lines = AA.load_lines(port; mol=species)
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
    isnothing(broadener) && return AA.compute_cross_section_profile(model,ν,p,t)
    reduce(hcat, [AA.compute_cross_section(model,ν,p[k],t[k]; vmr=broadener[k]) for k in eachindex(p)])
end

function optical_depth(model::AA.AbstractCrossSectionModel,wavelength_nm,pressure_hpa,temperature_k,gas_column_cm2;
                         broadener_vmr=nothing)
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
    reverse(reshape(Array(σ),length(ν),n); dims=1) .* reshape(gas_column_cm2,1,:)
end
