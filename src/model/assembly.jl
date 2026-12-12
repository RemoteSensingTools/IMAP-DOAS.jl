# Programmatic models: `RetrievalModel` from windows, states and spectroscopy, the
# checks every recipe passes, `Run(model; …)`, `with_fields` and content fingerprints.

"""
    RetrievalModel(components; spectroscopy=(;), solar=PreparedSolar(), algorithm, detection=(;), radiative_transfer=NonScattering(), acceptance=DecrementBounded())

Assemble a retrieval from windows, scalar states and gas profiles. Include
`ColumnRatio` and `IDPCloudScreen` components to derive cross-window products.
Windows run in declaration order. Each window lists its states in fit order.
Use the same state ID in two windows for a joint fit with one prior.

Named spectroscopy entries bind species to their providers. The default solver
is safeguarded Gauss–Newton with 20 iterations and a tolerance of 1e-4.
`nonlinear_jacobian` is [`AnalyticJacobian()`](@ref) (default) or
[`FiniteDifferenceJacobian()`](@ref); see
[`nonlinear_jacobian`](@ref IMAPDOAS.nonlinear_jacobian). `spectral_interpolant`
is [`CatmullRomInterpolant()`](@ref) (default) or [`LinearInterpolant()`](@ref).
`absco_interpolation`, the wavenumber interpolation of ABSCO tables onto the
absorption grid, is `AtmosphericAbsorption.CatmullRomSpectralInterpolation()`
(default) or `AtmosphericAbsorption.LinearSpectralInterpolation()`.
`acceptance` decides which finished fits downstream products use:
[`DecrementBounded()`](@ref) (default) or [`ConvergedOnly()`](@ref).
`read_recipe` returns the same model type.
"""
const RetrievalModel = Recipe

function Recipe(components::Union{Tuple,AbstractVector}; spectroscopy=(;), solar::SolarSource=PreparedSolar(),
                algorithm=OE.SafeguardedGaussNewton(tol=1e-4), detection=(;),
                radiative_transfer::AbstractRadiativeTransfer=NonScattering(), nonlinear_jacobian::NonlinearJacobian=AnalyticJacobian(),
                spectral_interpolant::SpectralInterpolant=DEFAULT_SPECTRAL_INTERPOLANT,
                absco_interpolation::AA.AbstractSpectralInterpolation=DEFAULT_ABSCO_INTERPOLATION,
                acceptance::FitAcceptance=DEFAULT_FIT_ACCEPTANCE)
    parts = Tuple(components)
    all(c -> c isa Union{Window,State,GasProfile,ColumnRatio,IDPCloudScreen},parts) || throw(ArgumentError("unknown retrieval model component"))
    windows = filter(c -> c isa Window,parts)
    states = Tuple(s for part in parts for s in component_states(part))
    ratios = ColumnRatio[c for c in parts if c isa ColumnRatio]
    screens = filter(c -> c isa IDPCloudScreen,parts)
    length(screens) <= 1 || throw(ArgumentError("a model accepts at most one cloud screen"))
    return assemble_model(windows,states,algorithm,model_bindings(SpectroscopyBinding,spectroscopy; identifier=gas_id),
                          solar,model_bindings(PotassiumDetection,detection),nothing,radiative_transfer,ratios,isempty(screens) ? nothing : only(screens);
                          nonlinear_jacobian, spectral_interpolant, absco_interpolation, acceptance)
end

function model_bindings(::Type{T}, entries; identifier=String) where T
    result = Dict{String,T}()
    for (name, value) in pairs(entries)
        id = identifier(name)
        haskey(result,id) && throw(ArgumentError("duplicate binding for $id"))
        value isa T || throw(ArgumentError("$id needs a $T provider or configuration"))
        result[id] = value
    end
    return result
end

# Both Julia and TOML arrive here with physical components already constructed.
function assemble_model(windows,states,algorithm,providers,solar,detection,snapshot,radiative_transfer,ratios=ColumnRatio[],cloud=nothing;
                        nonlinear_jacobian::NonlinearJacobian=AnalyticJacobian(),
                        spectral_interpolant::SpectralInterpolant=DEFAULT_SPECTRAL_INTERPOLANT,
                        absco_interpolation::AA.AbstractSpectralInterpolation=DEFAULT_ABSCO_INTERPOLATION,
                        acceptance::FitAcceptance=DEFAULT_FIT_ACCEPTANCE)
    isempty(windows) && throw(ArgumentError("a model needs at least one spectral window"))
    allunique(w -> w.id,windows) || throw(ArgumentError("duplicate window ID"))
    all(w -> !(w.id in ("",".","..")) && !occursin('/',w.id),windows) ||
        throw(ArgumentError("window IDs must be nonempty HDF5 group names without slashes"))
    groups = connected_windows(windows)
    allunique(g -> join((windows[i].id for i in g),"+"),groups) ||
        throw(ArgumentError("joint window names collide in the output"))
    allunique(s -> s.id,states) || throw(ArgumentError("duplicate state ID"))
    foreach(validate_state_options,states)
    validate_profile_groups(windows,groups,states)
    ids = unique(id for w in windows for id in w.states)
    by_id = Dict(s.id=>s for s in states)
    mismatch = symdiff(Set(ids),Set(keys(by_id)))
    isempty(mismatch) || throw(ArgumentError("windows.states and declared states differ: $mismatch"))
    check_algorithm(algorithm)
    recipe = Recipe(windows,Tuple(by_id[id] for id in ids),algorithm,providers,solar,detection,snapshot,radiative_transfer,ratios,cloud,
                    nonlinear_jacobian,spectral_interpolant,absco_interpolation,acceptance)
    validate_column_products(recipe)
    species = Set{String}(s.species for s in states if s.kind isa GasProfileState)
    issubset(keys(detection), (w.id for w in windows)) || throw(ArgumentError("unknown potassium detection window"))
    for w in windows
        active = window_states(recipe,w)
        validate_window_states(w,active)
        check_transport(radiative_transfer,w,detection)
        if any(s -> effective_oxygen_path(s.kind),active)
            radiative_transfer isa NonScattering ||
                throw(ArgumentError("$(w.id) effective O₂ path pressure requires non-scattering transport"))
            get(providers,"O2",nothing) isa Union{AbscoTable,AA.AbscoLUT} ||
                throw(ArgumentError("$(w.id) effective O₂ path pressure requires O₂ ABSCO spectroscopy with a dry node"))
        end
        union!(species,w.fixed_gases)
        if haskey(detection,w.id)
            validate_detection(detection[w.id])
            widths = filter(s -> s.kind isa PotassiumWidth,active)
            length(widths)==1 || throw(ArgumentError("potassium detection in $(w.id) requires a potassium_width state"))
            width = only(widths)
            count(other->width.id in other.states,windows)==1 ||
                throw(ArgumentError("a screened potassium_width state must belong to a single window"))
            all(x->width.lower<=x<=width.upper,detection[w.id].lorentz_hwhm_pm) ||
                throw(ArgumentError("detection template half-widths must fall within the width state bounds"))
        end
    end
    issubset(keys(providers),species) || throw(ArgumentError("spectroscopy contains an unused species"))
    for (id,provider) in providers
        check_spectroscopy_provider(id,provider)
    end
    return recipe
end

run_input(scene::AbstractString) = abspath(scene)
run_input(scene::OCOInput) = scene

# Solvers a recipe can use, with their settings checked once at assembly and
# again when a prepared retrieval overrides the algorithm.
check_algorithm(algorithm) = throw(ArgumentError("unsupported retrieval algorithm $(typeof(algorithm))"))
check_algorithm(algorithm::OE.GaussNewton) = check_solver_limits(algorithm)
function check_algorithm(algorithm::OE.SafeguardedGaussNewton)
    check_solver_limits(algorithm)
    0 < algorithm.step_reduction < 1 && algorithm.max_backtracks >= 0 &&
        isfinite(algorithm.cost_tolerance) && algorithm.cost_tolerance >= 0 ||
        throw(ArgumentError("invalid Gauss–Newton backtracking settings"))
    return algorithm
end
function check_solver_limits(algorithm)
    algorithm.max_iter > 0 && isfinite(algorithm.tol) && algorithm.tol > 0 ||
        throw(ArgumentError("solver iterations and tolerance must be positive"))
    return algorithm
end

"""
    with_fields(x; overrides...)

The copy constructor of `Window`, `State`, `Recipe` and `Run`: replace the
named fields and keep all others, so a field added to one of these types is
never dropped by a hand-written rebuild. It does not rerun recipe validation,
so a derived window (fire or screened selection) may switch its emission off
while keeping the recipe's SIF shape. A `Run` is rebuilt through its checking
constructor, for example `with_fields(run; output="other.h5")`, with the same
checks and path normalization as `Run(model; …)`: a relative `output` becomes
absolute, and a `recipe` whose windows the input does not name is an error.
Every field not named is kept, including `sounding_batch_size`: when changing
`backend`, also pass the batch size wanted there
(`default_sounding_batch_size(backend)`). Unknown field names throw.
"""
function with_fields(x::T; overrides...) where T<:Union{Window,State,Recipe,Run}
    unknown = setdiff(keys(overrides),fieldnames(T))
    isempty(unknown) || throw(ArgumentError("$(nameof(T)) has no field $(join(unknown,", "))"))
    return rebuilt(x,values(overrides))
end
# A generated function, because the rebuilt type must be inferable: windows are
# rebuilt per sounding (`with_fields(window; emission, potassium)` is checked
# with `@inferred` in test/prepared_retrieval.jl), and a loop over field names
# at run time would return an abstractly typed window. The body is one
# constructor call with each field taken from `overrides` or from `x`.
@generated function rebuilt(x::T,overrides::NamedTuple{N}) where {T,N}
    fields = [f in N ? :(getfield(overrides,$(QuoteNode(f)))) : :(getfield(x,$(QuoteNode(f)))) for f in fieldnames(T)]
    return :($(Base.typename(T).wrapper)($(fields...)))
end

# Content fingerprints compare recipe parts by value, so a recipe read twice
# from one TOML file matches scenes prepared with either copy. Containers hash
# their contents, structs their fields, and scalars and singletons themselves.
# Type hashes are valid within one Julia session only: never store a
# fingerprint. A component that holds device arrays, large tables or mutable
# caches adds its own `content_hash(x::MyComponent, h::UInt)` method that
# hashes a descriptor (path, digest, parameters) instead.
content_hash(x::Tuple{},h::UInt) = h
content_hash(x::Tuple,h::UInt) = content_hash(Base.tail(x),content_hash(first(x),h))
content_hash(x::NamedTuple,h::UInt) = content_hash(values(x),hash(keys(x),h))
function content_hash(x::AbstractArray,h::UInt)
    h = hash(size(x),h)
    for y in x
        h = content_hash(y,h)
    end
    return h
end
function content_hash(x::AbstractDict,h::UInt)
    for k in sort!(collect(keys(x)))
        h = content_hash(x[k],content_hash(k,h))
    end
    return h
end
content_hash(x::Union{Type,AbstractString,Symbol,Number,AbstractChar,Enum,Nothing},h::UInt) = hash(x,h)
# File-backed solar spectra are identified by their path and SHA-256.
content_hash(x::TabulatedSolar,h::UInt) = hash(x.sha256,hash(x.path,hash(TabulatedSolar,h)))
content_hash(x::SolarSplineBands,h::UInt) =
    foldl((h,band) -> hash(band.sha256,hash(band.path,h)),x.bands;init=hash(SolarSplineBands,h))
# Struct fields are unrolled so the hash of a concrete recipe is type-stable;
# a value without fields (a primitive or a singleton) hashes itself.
@generated function content_hash(x::T,h::UInt) where T
    fieldcount(T) == 0 && return :(hash(x,hash($T,h)))
    body = :(hash($T,h))
    for i in 1:fieldcount(T)
        body = :(content_hash(getfield(x,$i),$body))
    end
    return body
end

# Spectroscopy descriptors (paths, editions, ranges) hash by content; an
# in-memory cross-section model, which can hold device tables, by its kind
# alone, so the same table in another precision or on another device matches.
spectroscopy_key(binding::SpectroscopySource) = binding
spectroscopy_key(binding) = Base.typename(typeof(binding)).wrapper
# The bindings are abstractly typed; this one-off host step dispatches late.
hash_spectroscopy(bindings,h::UInt) =
    foldl((h,k) -> content_hash(spectroscopy_key(bindings[k]),content_hash(k,h)),sort!(collect(keys(bindings)));init=h)

"""
    prepared_fingerprint(recipe)

Fingerprint of the recipe layout that `prepare` records: windows, states,
potassium detection, transport, spectral and ABSCO interpolation, the solar
source (file-backed spectra by path and SHA-256) and the spectroscopy
bindings by species (file descriptors by content, in-memory models by kind,
whatever their precision or device).
Prepared windows record it, and every retrieval entry checks it, so a scene
is never fitted with the priors or layout of another model. Retrieval-time
settings (algorithm, acceptance, nonlinear Jacobian) and derived column
products are excluded. It is valid within one Julia session.
"""
function prepared_fingerprint(recipe::Recipe)
    layout = (recipe.windows,recipe.states,recipe.detection,recipe.radiative_transfer,recipe.spectral_interpolant,
              recipe.absco_interpolation,recipe.solar)
    return Base.invokelatest(hash_spectroscopy,recipe.spectroscopy,content_hash(layout,zero(UInt)))::UInt
end

"""
    Run(model; scene, output, backend=CPU(), precision=Float64, fire_sounding_ids=(),
        layer_optics=FullLayerOptics(), sounding_batch_size=default_sounding_batch_size(backend),
        float32_table_nodes=WarnTableNodes(), emission_screen=NoEmissionScreen())

Bind a model to a prepared HDF5 scene or native OCO input and an output file.
Pass the result to `run_retrieval`. For in-memory spectra, use `prepare` and
`retrieve` directly.
`ArchivedAbscoSubcolumnOptics()` selects device-side subcolumn accumulation
for compatible native OCO windows. Other windows use `FullLayerOptics()`.
`sounding_batch_size` bounds the number of independent soundings fitted by one
batched solve. Walking priors always fit one sounding at a time.
`float32_table_nodes` (`WarnTableNodes()`, `ErrorTableNodes()` or `AllowTableNodes()`) handles ABSCO tables with
Float32 node wavenumbers in Float64 runs and batched device sums.
`emission_screen=PotassiumResidualScreen()` writes a per-sounding K I screening
diagnostic when `run_retrieval` saves the product; pass
`PotassiumResidualScreen(potassium_screen_parameters(Dict("min_snr" => 6.0)))`
to change a threshold.
"""
function Run(model::Recipe; scene::Union{AbstractString,OCOInput}, output::AbstractString,
             backend::Union{CPU,NVIDIA}=CPU(), precision=Float64, fire_sounding_ids=(),
             layer_optics::AbstractLayerOptics=FullLayerOptics(),
             sounding_batch_size::Integer=default_sounding_batch_size(backend),
             float32_table_nodes::TableNodePolicy=WarnTableNodes(), product::ProductOutput=SoundingGroupsHDF5(),
             emission_screen::EmissionScreen=NoEmissionScreen())
    # Checked here too, so that a value that is not a type gets the same message.
    precision in (Float32,Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
    path = isnothing(model.snapshot) ? nothing : model.snapshot.path
    # The positional constructor checks the fields and makes the paths absolute.
    return Run(model,path,scene,output,backend,precision,collect(fire_sounding_ids),layer_optics,sounding_batch_size,
               float32_table_nodes,product,emission_screen)
end
