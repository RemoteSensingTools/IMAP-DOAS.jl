# Physical prior sources: gas VMR, solar and spacecraft velocities, OCO geometry, Met
# H₂O and the default dry O₂ fraction, used as prior centers and fixed inputs.

"""Dry-air volume mixing ratio (mole fraction) by layer for one species."""
struct GasVMR
    species::String
end

"""Sun–target relative velocity in m/s, positive for recession."""
struct SolarRelativeVelocity end

"""Spacecraft line-of-sight velocity in m/s, positive toward the target."""
struct SpacecraftLOSVelocity end

"""Source for the two calibrated OCO L1B relative velocities."""
struct OCOGeometry end

"""Source for OCO Met specific humidity on the active instrument band layers."""
struct OCOMeteorology end

struct DefaultDryOxygen end
const OCO_MET_HUMIDITY_FIELD = "Meteorology/specific_humidity_profile_met"

"""Native OCO velocity context, with both velocities in m/s."""
struct OCOGeometryContext
    spacecraft_velocity_m_s::Float64
    solar_velocity_m_s::Float64
end

"""Active-layer specific humidity in kg H₂O per kg moist air and optional pressure in hPa."""
struct GasProfileContext{Q<:AbstractVector,P<:Union{Nothing,AbstractVector}}
    specific_humidity::Q
    humidity_field::String
    pressure_hpa::P
end
GasProfileContext(q::AbstractVector, humidity_field=OCO_MET_HUMIDITY_FIELD; pressure_hpa=nothing) =
    GasProfileContext(q,String(humidity_field),pressure_hpa)

# Units of the pressure and mole-fraction columns of a pressure table, by their
# labels in the prior file (`PRESSURE_TABLE_UNITS`, `VMR_TABLE_UNITS`).
struct Hectopascal end
struct Pascal end
struct MoleFraction end
struct PartsPerMillion end
table_unit_label(::Hectopascal) = "hPa"
table_unit_label(::Pascal) = "Pa"
table_unit_label(::MoleFraction) = "1"
table_unit_label(::PartsPerMillion) = "ppm"
const PRESSURE_TABLE_UNITS = label_table(table_unit_label, (Hectopascal(), Pascal()))
const VMR_TABLE_UNITS = label_table(table_unit_label, (MoleFraction(), PartsPerMillion()))
"""The divisor that converts a tabulated pressure to hPa."""
pressure_divisor(::Hectopascal) = 1.0
pressure_divisor(::Pascal) = Float64(PASCAL_PER_HECTOPASCAL)
"""The factor that converts a tabulated value to a dry mole fraction."""
mole_fraction_scale(::MoleFraction) = 1.0
mole_fraction_scale(::PartsPerMillion) = MOLE_FRACTION_PER_PPM

"""
    PressureTableVMR(file; pressure_unit, vmr_unit, pressure_column=1, vmr_column=2, expected_sha256=nothing)

Prescribed dry-air mole fractions from a whitespace-delimited pressure table.
Sample the largest pressure node at or below each layer pressure, holding the
nearest endpoint beyond the table. Input pressure units are `hPa` or `Pa` and
mole fraction units are `1` or `ppm`. Lines can contain `#` or `;` comments.
"""
struct PressureTableVMR
    path::String
    digest::String
    pressure_unit::String
    vmr_unit::String
    pressure_column::Int
    vmr_column::Int
    pressure_hpa::Vector{Float64}
    dry_vmr::Vector{Float64}

    function PressureTableVMR(file; pressure_unit, vmr_unit, pressure_column=1, vmr_column=2, expected_sha256=nothing)
        haskey(PRESSURE_TABLE_UNITS,pressure_unit) || throw(ArgumentError("pressure_unit must be hPa or Pa"))
        haskey(VMR_TABLE_UNITS,vmr_unit) || throw(ArgumentError("vmr_unit must be 1 or ppm"))
        all(i -> i isa Integer && !(i isa Bool) && i > 0, (pressure_column,vmr_column)) && pressure_column != vmr_column ||
            throw(ArgumentError("pressure_column and vmr_column must be distinct positive indices"))
        path = abspath(file)
        isfile(path) || throw(ArgumentError("missing pressure table $path"))
        bytes = read(path)
        digest = bytes2hex(sha256(bytes))
        isnothing(expected_sha256) || digest == lowercase(expected_sha256) ||
            throw(ArgumentError("pressure table SHA-256 mismatch for $path"))
        pressure, vmr = Float64[], Float64[]
        pdivisor = pressure_divisor(PRESSURE_TABLE_UNITS[pressure_unit])
        vscale = mole_fraction_scale(VMR_TABLE_UNITS[vmr_unit])
        for (line_number,line) in enumerate(eachline(IOBuffer(bytes)))
            columns = split(first(split(line,r"[#;]";limit=2)))
            isempty(columns) && continue
            length(columns) >= max(pressure_column,vmr_column) ||
                throw(ArgumentError("too few pressure table columns at $path:$line_number"))
            p = tryparse(Float64,columns[pressure_column])
            value = tryparse(Float64,columns[vmr_column])
            !isnothing(p) && isfinite(p) && p/pdivisor > 0 && !isnothing(value) && valid_dry_fraction(value*vscale) ||
                throw(ArgumentError("invalid pressure or dry mole fraction at $path:$line_number"))
            push!(pressure,p/pdivisor)
            push!(vmr,value*vscale)
        end
        isempty(pressure) && throw(ArgumentError("empty pressure table $path"))
        if last(pressure) < first(pressure)
            reverse!(pressure)
            reverse!(vmr)
        end
        all(>(0),diff(pressure)) || throw(ArgumentError("pressure table nodes must be strictly monotone in $path"))
        return new(path,digest,String(pressure_unit),String(vmr_unit),pressure_column,vmr_column,pressure,vmr)
    end
end

function parse_provider(::Val{:pressure_table_vmr}, table, directory::AbstractString)
    path = "pressure_table_vmr"
    fields(table,("source","provider","file","sha256","pressure_unit","vmr_unit","pressure_column","vmr_column"),path)
    file = optional_text(table,"file",path)
    isnothing(file) && throw(ArgumentError("pressure_table_vmr requires a file"))
    return PressureTableVMR(joinpath(directory,file); pressure_unit=required(table,"pressure_unit",path),
                            vmr_unit=required(table,"vmr_unit",path),pressure_column=get(table,"pressure_column",1),
                            vmr_column=get(table,"vmr_column",2),expected_sha256=optional_text(table,"sha256",path))
end

provider_provenance(provider::PressureTableVMR) = Dict("path"=>provider.path,"sha256"=>provider.digest,
    "pressure_unit"=>provider.pressure_unit,"vmr_unit"=>provider.vmr_unit,"pressure_column"=>provider.pressure_column,
    "vmr_column"=>provider.vmr_column,"pressure_sampling"=>"lower_node_with_endpoint_hold")

physical_origin(provider::PressureTableVMR, ::GasVMR) = "pressure_table_vmr:$(provider.path)"

function estimate(source::PhysicalEstimate{PressureTableVMR}, target::GasVMR, context::GasProfileContext)
    pressure = context.pressure_hpa
    isnothing(pressure) && throw(ArgumentError("pressure_table_vmr needs active-layer pressure coordinates"))
    length(pressure) == length(context.specific_humidity) || throw(DimensionMismatch("pressure and humidity layers"))
    all(p -> isfinite(p) && p > 0,pressure) || throw(ArgumentError("layer pressure must be finite and positive"))
    provider = source.provider
    value = [provider.dry_vmr[max(1,searchsortedlast(provider.pressure_hpa,p))] for p in pressure]
    return (; value,units="1",uncertainty=nothing,origin=physical_origin(provider,target))
end

"""Prepared window dataset or dictionary supplying physical quantities."""
struct PreparedPhysicalContext{W}
    window::W
end

value_units(::GasVMR) = "1"
value_units(::Union{SolarRelativeVelocity,SpacecraftLOSVelocity}) = "m/s"

physical_origin(::OCOGeometry, ::SolarRelativeVelocity) =
    "oco_l1b:SoundingGeometry/sounding_solar_relative_velocity"
physical_origin(::OCOGeometry, ::SpacecraftLOSVelocity) =
    "oco_l1b:SoundingGeometry/sounding_relative_velocity"
met_vmr_origin(field) = "oco_met:$field (kg/kg to dry mole fraction)"
physical_origin(::OCOMeteorology, ::GasVMR) = met_vmr_origin(OCO_MET_HUMIDITY_FIELD)
physical_origin(::DefaultDryOxygen, ::GasVMR) = "native_default:O2 dry mole fraction"

function estimate(::PhysicalEstimate{OCOGeometry}, ::SolarRelativeVelocity, ctx::OCOGeometryContext)
    return (; value=ctx.solar_velocity_m_s, units="m/s", uncertainty=nothing,
        origin=physical_origin(OCOGeometry(),SolarRelativeVelocity()))
end

function estimate(::PhysicalEstimate{OCOGeometry}, ::SpacecraftLOSVelocity, ctx::OCOGeometryContext)
    return (; value=ctx.spacecraft_velocity_m_s, units="m/s", uncertainty=nothing,
        origin=physical_origin(OCOGeometry(),SpacecraftLOSVelocity()))
end

"""
    doppler_factor(velocity_kind, velocity_m_s)

Doppler factor `D` that maps a rest-frame wavelength to the observed one,
`λ_obs = D · λ_rest` (`D > 1` is a redshift), to first order in `v/c`:
`D_s = 1 + v/c` for `SolarRelativeVelocity` (positive for Sun–target
recession) and `D_t = 1 − v/c` for `SpacecraftLOSVelocity` (positive toward
the target). Elementwise for a vector of velocities.
"""
doppler_factor(::SolarRelativeVelocity, velocity) = 1 .+ velocity ./ SPEED_OF_LIGHT_M_S
doppler_factor(::SpacecraftLOSVelocity, velocity) = 1 .- velocity ./ SPEED_OF_LIGHT_M_S

function estimate(::PhysicalEstimate{OCOMeteorology}, target::GasVMR, ctx::GasProfileContext)
    uppercase(target.species) == "H2O" ||
        throw(ArgumentError("OCO Met specific humidity supplies H2O, not $(target.species)"))
    q = ctx.specific_humidity
    all(x -> 0 <= x < 1,q) || throw(ArgumentError("specific humidity must be in [0, 1) kg/kg"))
    # Convert moist-air mass fraction to dry-air mole fraction.
    value = (DRY_AIR_MOLAR_MASS_KG_MOL / WATER_MOLAR_MASS_KG_MOL) .* q ./ (1 .- q)
    return (; value, units="1", uncertainty=nothing,
        origin=met_vmr_origin(ctx.humidity_field))
end

function estimate(::PhysicalEstimate{DefaultDryOxygen}, target::GasVMR, ctx::GasProfileContext)
    uppercase(target.species) == "O2" || throw(ArgumentError("the native OCO dry-air default is for O2"))
    return (; value=fill(NATIVE_O2_DRY_VMR,length(ctx.specific_humidity)), units="1",
        uncertainty=nothing, origin=physical_origin(DefaultDryOxygen(),target))
end

valid_dry_fraction(value) = value isa Real && !(value isa Bool) && isfinite(value) && 0 <= value <= 1

function estimate(source::Specified, target::GasVMR, ctx::GasProfileContext)
    physical_units(source,target)
    valid_dry_fraction(source.value) ||
        throw(ArgumentError("invalid dry-air mole fraction for $(target.species)"))
    return (; value=fill(Float64(source.value),length(ctx.specific_humidity)), units="1",
        uncertainty=nothing, origin="specified")
end

function physical_units(source, target)
    expected = value_units(target)
    isnothing(source.unit) || source.unit == expected ||
        throw(ArgumentError("$(typeof(target)) requires units $expected"))
    return expected
end

function estimate(source::SceneField, target::Union{GasVMR,SolarRelativeVelocity,SpacecraftLOSVelocity},
                  ctx::PreparedPhysicalContext)
    g = ctx.window
    value, field_unit = haskey(g,source.path) ? read_prior_field(g,source.path) : scalar_scene_field(target,g,source.path)
    isnothing(value) && throw(ArgumentError("missing scene field $(source.path)"))
    units = physical_units(source,target)
    isnothing(field_unit) || field_unit == units ||
        throw(ArgumentError("scene field $(source.path) has units $(repr(field_unit)), expected $(repr(units))"))
    return (; value, units, uncertainty=nothing,
        origin="scene_field:$(source.path)")
end

# Without a stored field, a velocity may be a scalar quantity of the scene; a gas profile may not.
scalar_scene_field(::GasVMR, g, path) = (nothing, nothing)
scalar_scene_field(::Union{SolarRelativeVelocity,SpacecraftLOSVelocity}, g, path) = (quantity(g,path,nothing), nothing)

function parse_provider(::Val{:oco_geometry}, table)
    fields(table,("source","provider"),"oco_geometry source")
    return OCOGeometry()
end

function parse_provider(::Val{:oco_meteorology}, table)
    fields(table,("source","provider"),"oco_meteorology source")
    return OCOMeteorology()
end

const NATIVE_GEOMETRY_INPUT = FixedInput(PhysicalEstimate(OCOGeometry()))
const NATIVE_WATER_INPUT = FixedInput(PhysicalEstimate(OCOMeteorology()))
const NATIVE_OXYGEN_INPUT = FixedInput(PhysicalEstimate(DefaultDryOxygen()))
archived_oco_water_origin(humidity_field) = "oco_atmosphere:oco_v42_4:$humidity_field"
const NativeGasInput = Union{Float64,FixedInput}
"""Gases a native run supplies without an `oco.gas_vmr` entry (`native_gas_input`)."""
const NATIVE_DEFAULT_GASES = ("O2","H2O")

native_gas_binding(value::Float64) = FixedInput(Specified(value))
native_gas_binding(value::FixedInput) = value
check_native_water_source(::PhysicalEstimate{OCOMeteorology}) = nothing
check_native_water_source(source) = throw(ArgumentError("native OCO H2O is supplied by meteorological specific humidity"))

function native_gas_input(inputs, target::GasVMR)
    species = target.species
    normalized = uppercase(species)
    item = get(inputs,species) do
        normalized == "H2O" && return NATIVE_WATER_INPUT
        normalized == "O2" && return NATIVE_OXYGEN_INPUT
        throw(ArgumentError("set the native dry-air prior in oco.gas_vmr.$species"))
    end
    source = native_gas_binding(item)
    normalized == "H2O" && check_native_water_source(source.source)
    return source
end

function native_gas_estimate(input::FixedInput, target::GasVMR, context::GasProfileContext)
    path = "native OCO gas $(target.species)"
    applicable(estimate,input.source,target,context) ||
        throw(ArgumentError("$path has no estimate from $(typeof(input.source))"))
    result = estimate(input,target,context)
    result isa NamedTuple && all(name -> hasproperty(result,name),(:value,:units,:origin)) ||
        throw(ArgumentError("$path provider must return value, units and origin"))
    units = value_units(target)
    result.units isa AbstractString && result.units == units ||
        throw(ArgumentError("$path provider must return units $units, got $(repr(result.units))"))
    profile = result.value
    profile isa AbstractVector && length(profile) == length(context.specific_humidity) ||
        throw(DimensionMismatch("$path requires one dry mole fraction per active layer"))
    # H₂O is a ratio to dry air; unlike the dry species, it can exceed one.
    upper = uppercase(target.species) == "H2O" ? Inf : 1.0
    all(x -> x isa Real && !(x isa Bool) && isfinite(Float64(x)) && 0 <= x <= upper,profile) ||
        throw(ArgumentError("$path must contain finite dry mole fractions in [0, $upper]"))
    valid_prior_origin(result.origin) ||
        throw(ArgumentError("$path provider must return a nonempty origin or an origin record with a source"))
    return result
end

# Keep the old numeric settings representation for old recipes and the O₂ fallback.
native_gas_setting(value::Float64) = value
native_gas_setting(::FixedInput{PhysicalEstimate{DefaultDryOxygen}}) = NATIVE_O2_DRY_VMR
function native_gas_setting(input::FixedInput{<:Specified})
    source = input.source
    entry = Dict{String,Any}("source"=>"specified", "value"=>source.value)
    isnothing(source.unit) || (entry["unit"] = source.unit)
    return entry
end
native_gas_setting(::FixedInput{PhysicalEstimate{OCOMeteorology}}) =
    Dict("source"=>"physical_estimate", "provider"=>"oco_meteorology")
native_gas_setting(input::FixedInput{PhysicalEstimate{PressureTableVMR}}) = Dict(
    "source"=>"physical_estimate", "provider"=>"pressure_table_vmr", "provenance"=>provider_provenance(input.source.provider))
function native_gas_setting(input::FixedInput{<:PhysicalEstimate})
    provider = input.source.provider
    setting = Dict{String,Any}("source"=>"physical_estimate", "provider"=>string(typeof(provider)))
    evidence = provider_provenance(provider)
    isempty(evidence) || (setting["provenance"] = evidence)
    return setting
end
native_gas_setting(input::FixedInput) = Dict("source"=>string(typeof(input.source)))

native_gas_origin(::Specified, ::GasVMR) = "specified"
function native_gas_origin(source::PhysicalEstimate, target::GasVMR)
    provider = source.provider
    return applicable(physical_origin,provider,target) ? physical_origin(provider,target) : string(typeof(provider))
end
native_gas_origin(source, ::GasVMR) = string(typeof(source))

function native_fixed_inputs(gas_vmr)
    gas_sources = Dict{String,Any}()
    for gas in union(keys(gas_vmr),("H2O","O2"))
        target = GasVMR(gas)
        input = native_gas_input(gas_vmr,target)
        gas_sources[gas] = Dict("units"=>value_units(target), "origin"=>native_gas_origin(input.source,target),
                                "setting"=>native_gas_setting(input))
    end
    velocities = Dict(
        "solar_relative_velocity" => Dict("units"=>"m/s", "origin"=>physical_origin(OCOGeometry(),SolarRelativeVelocity()),
                                          "doppler_factor"=>"1 + v/c"),
        "spacecraft_los_velocity" => Dict("units"=>"m/s", "origin"=>physical_origin(OCOGeometry(),SpacecraftLOSVelocity()),
                                         "doppler_factor"=>"1 - v/c"))
    return Dict{String,Any}("gas_vmr"=>gas_sources, "velocities"=>velocities)
end

function prepared_vmr(g, gas)
    input = FixedInput(SceneField("prior_vmr/$gas"))
    return estimate(input,GasVMR(gas),PreparedPhysicalContext(g)).value
end

function prepared_doppler(g, target, velocity_field, factor_field, n)
    if !isnothing(quantity(g,velocity_field,nothing))
        !isnothing(quantity(g,factor_field,nothing)) &&
            throw(ArgumentError("supply either $velocity_field or $factor_field"))
        input = FixedInput(SceneField(velocity_field))
        velocities = estimate(input,target,PreparedPhysicalContext(g)).value
        return doppler_factor(target,per_sounding(velocities,n,Float64))
    end
    return per_sounding(quantity(g,factor_field,1),n,Float64)
end

"""
    prepared_doppler_factors(g, n) -> (D_t, D_t · D_s)

The telluric factor `D_t` and the solar-to-instrument factor `D_t · D_s` of
`n` soundings of scene group `g`, each from the scene's velocity
(`spacecraft_los_velocity_m_s`, `solar_relative_velocity_m_s`) through
`doppler_factor`, or from its factor (`telluric_doppler_factor`,
`solar_doppler_factor`, default one). The second is the whole map from the
solar rest frame to the instrument, not `D_s` alone.
"""
function prepared_doppler_factors(g, n)
    earth = prepared_doppler(g,SpacecraftLOSVelocity(),"spacecraft_los_velocity_m_s",
                             "telluric_doppler_factor",n)
    solar = prepared_doppler(g,SolarRelativeVelocity(),"solar_relative_velocity_m_s",
                             "solar_doppler_factor",n)
    return earth, earth .* solar
end
