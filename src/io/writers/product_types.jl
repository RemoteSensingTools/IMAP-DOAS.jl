# Product output choices, parsed once from the run TOML `[product]` table.

"""How a run writes its product. Each choice is a type with `with_product`,
`product_attributes`, `write_sounding!` and `finish_product!` methods
(`writers/products.jl`); `ColumnarOutput` is the one IMAP-DOAS writes."""
abstract type ProductOutput end

"""Which per-pixel arrays (spectra, residuals, masks, detector maps) a columnar product keeps."""
abstract type SpectraPolicy end
"""Keep no per-pixel arrays: dense per-fit scalars and state columns only (columnar default)."""
struct NoSpectra <: SpectraPolicy end
"""Keep every per-pixel array in the main product (diagnostic content)."""
struct AllSpectra <: SpectraPolicy end
"""
    SampledSpectra(every_nth_frame, chi2_threshold, triggered_cap)

Keep the per-pixel arrays, in a separate spectra table indexed back to the
main rows, of every `every_nth_frame`-th frame of each footprint (footprints
staggered along track) and of at most `triggered_cap` further fits that
fail acceptance or exceed reduced χ² `chi2_threshold`: those with the
smallest `spectra_selection_hash(sounding_id)`, a deterministic subsample
independent of processing order.
"""
struct SampledSpectra <: SpectraPolicy
    every_nth_frame::Int
    chi2_threshold::Float64
    triggered_cap::Int
    function SampledSpectra(every, threshold, cap=SPECTRA_DEFAULT_TRIGGERED_CAP)
        every > 0 || throw(ArgumentError("product.spectra_every_nth_frame must be positive"))
        threshold > 0 || throw(ArgumentError("product.spectra_chi2_threshold must be positive"))
        cap >= 0 || throw(ArgumentError("product.spectra_triggered_cap must not be negative"))
        return new(every, threshold, cap)
    end
end

"""
Which content a declared column belongs to. `CoreContent` is always declared,
`OptionalContent` can be left out with `product.omit` (named there by
`content_name`), and per-pixel `SpectraContent` follows the spectra policy.
"""
abstract type Content end
"""Always declared."""
struct CoreContent <: Content end
"""Core content that also identifies a spectrum in the spectra table (sounding IDs, window channel counts)."""
struct IdentifierContent <: Content end
"""Per-pixel arrays (spectra, residuals, masks, detector maps), kept or dropped by the spectra policy."""
struct SpectraContent <: Content end
"""Content a run may leave out with `product.omit`."""
abstract type OptionalContent <: Content end
struct AveragingKernelContent <: OptionalContent end
struct ColumnAveragingKernelContent <: OptionalContent end
struct PriorTraceContent <: OptionalContent end
struct SpikeEOFContent <: OptionalContent end
struct PotassiumScreenContent <: OptionalContent end
struct ContinuumContent <: OptionalContent end
struct DetectorContent <: OptionalContent end
"""Name of optional content in the run TOML (`product.omit`)."""
content_name(::AveragingKernelContent) = "averaging_kernel"
content_name(::ColumnAveragingKernelContent) = "column_averaging_kernel"
content_name(::PriorTraceContent) = "prior_trace"
content_name(::SpikeEOFContent) = "spike_eof"
content_name(::PotassiumScreenContent) = "potassium_screen"
content_name(::ContinuumContent) = "continuum"
content_name(::DetectorContent) = "detector"
"""Every optional content."""
const OPTIONAL_CONTENT = (AveragingKernelContent(), ColumnAveragingKernelContent(), PriorTraceContent(), SpikeEOFContent(),
                          PotassiumScreenContent(), ContinuumContent(), DetectorContent())
"""The optional content a run TOML names in `product.omit`."""
function optional_content(name::AbstractString)
    i = findfirst(c -> content_name(c) == name, OPTIONAL_CONTENT)
    isnothing(i) && throw(ArgumentError("product.omit: unknown content \"$name\"; optional content is " *
                                        join(map(content_name, OPTIONAL_CONTENT), ", ")))
    return OPTIONAL_CONTENT[i]
end

"""How the posterior covariance is stored."""
abstract type CovarianceStorage end
"""Packed lower triangle (default): n(n+1)/2 values per fit."""
struct PackedCovariance <: CovarianceStorage end
"""Full n × n matrix (diagnostic products)."""
struct FullCovariance <: CovarianceStorage end

"""What happens to the soundings behind schema violations besides counting them (both fail the run's QA)."""
abstract type ViolationRecord end
"""Count violations and report them in the product (default)."""
struct CountViolations <: ViolationRecord end
"""Also record the rows and sounding IDs of the affected soundings in the product, at most
`VIOLATION_SOUNDINGS_CAP` (the smallest rows), to rerun them (debugging)."""
struct ViolationSoundings <: ViolationRecord end

"""
    ColumnarOutput(format, spectra; batch_rows, writer_tasks, omit, pixel_capacity, covariance, violations)

A columnar product declared from the run (see `describe_product`), written by
`RetrievalIO` in batches of at most `batch_rows` acquisition rows (fewer for
very wide rows, `COLUMNAR_BATCH_MAX_BYTES`) by `writer_tasks` concurrent tasks.
`omit` is the optional content to leave out (`OptionalContent` instances; default
the content named in `COLUMNAR_DEFAULT_OMIT`);
`pixel_capacity` gives the detector block of a window where the input does
not fix it.
"""
struct ColumnarOutput{F<:RetrievalIO.ProductFormat,P<:SpectraPolicy,C<:CovarianceStorage,V<:ViolationRecord,
                      O<:Tuple{Vararg{OptionalContent}}} <: ProductOutput
    format::F
    spectra::P
    batch_rows::Int
    writer_tasks::Int
    omit::O
    pixel_capacity::Dict{String,Int}
    covariance::C
    violations::V
    function ColumnarOutput(format::F, spectra::P=NoSpectra(); batch_rows::Integer=COLUMNAR_DEFAULT_BATCH_ROWS,
                            writer_tasks::Integer=COLUMNAR_DEFAULT_WRITER_TASKS,
                            omit=map(optional_content, COLUMNAR_DEFAULT_OMIT),
                            pixel_capacity=Dict{String,Int}(), covariance::C=PackedCovariance(),
                            violations::V=CountViolations()) where {F,P,C,V}
        batch_rows > 0 && writer_tasks > 0 || throw(ArgumentError("product batch_rows and writer_tasks must be positive"))
        left_out = Tuple(unique(omit))::Tuple{Vararg{OptionalContent}}
        all(>(0), values(pixel_capacity)) || throw(ArgumentError("product.pixel_capacity values must be positive"))
        RetrievalIO.check_format(format)
        return new{F,P,C,V,typeof(left_out)}(format, spectra, batch_rows, writer_tasks, left_out,
                            Dict{String,Int}(pixel_capacity), covariance, violations)
    end
end

const PRODUCT_CODECS = Dict("none" => RetrievalIO.Uncompressed(),
    "deflate1" => RetrievalIO.Deflate(1, RetrievalIO.NoShuffle()),
    "deflate1_shuffle" => RetrievalIO.Deflate(1, RetrievalIO.ByteShuffle()),
    "zstd1" => RetrievalIO.Zstd(1, RetrievalIO.ByteShuffle()),
    "zstd1_noshuffle" => RetrievalIO.Zstd(1, RetrievalIO.NoShuffle()),
    "lz4" => RetrievalIO.LZ4(1, RetrievalIO.ByteShuffle()),
    "lz4_bitshuffle" => RetrievalIO.LZ4(1, RetrievalIO.BitShuffle()))

classic_netcdf(::RetrievalIO.Uncompressed) = RetrievalIO.CDF5()
classic_netcdf(c::RetrievalIO.Codec) = throw(ArgumentError("product.format = \"netcdf\" (CDF-5) cannot be compressed; use netcdf4 or zarr"))
const COLUMNAR_FORMATS = Dict("netcdf" => classic_netcdf, "netcdf4" => RetrievalIO.NetCDF4,
                              "zarr" => codec -> RetrievalIO.ZarrStore(codec))
const PRODUCT_TABLE_KEYS = ("format", "compression", "spectra", "spectra_every_nth_frame", "spectra_chi2_threshold",
                            "spectra_triggered_cap", "batch_rows", "writer_tasks", "omit", "pixel_capacity", "covariance",
                            "violation_soundings")
"""Keys that only the sampled-spectra policy reads."""
const SAMPLED_SPECTRA_KEYS = ("spectra_every_nth_frame", "spectra_chi2_threshold", "spectra_triggered_cap")

const SPECTRA_POLICIES = Dict("none" => t -> NoSpectra(), "all" => t -> AllSpectra(),
    "sampled" => t -> SampledSpectra(product_number(whole_number, t, "spectra_every_nth_frame", SPECTRA_DEFAULT_EVERY_NTH_FRAME),
                                     product_number(real_number, t, "spectra_chi2_threshold", SPECTRA_DEFAULT_CHI2_THRESHOLD),
                                     product_number(whole_number, t, "spectra_triggered_cap", SPECTRA_DEFAULT_TRIGGERED_CAP)))
"""The number under `key` of the `[product]` table, checked by `whole_number` or `real_number`."""
product_number(check, table, key, default) = check(get(table, key, default), "product.$key")
"""Product keys a spectra policy reads besides `spectra`."""
policy_keys(::Union{NoSpectra,AllSpectra}) = ()
policy_keys(::SampledSpectra) = SAMPLED_SPECTRA_KEYS
const COVARIANCE_STORAGE = Dict("packed" => PackedCovariance(), "full" => FullCovariance())
const VIOLATION_RECORDS = Dict(false => CountViolations(), true => ViolationSoundings())

"""
Parse the run TOML `[product]` table into a `ProductOutput`; an empty table
gives the defaults (`default_product`). Keys the chosen format or policy
ignores are errors.
"""
function product_output(table)
    fields(table, PRODUCT_TABLE_KEYS, "product")
    make = choice(COLUMNAR_FORMATS, get(table, "format", COLUMNAR_DEFAULT_FORMAT), "product.format")
    codec = choice(PRODUCT_CODECS, get(table, "compression", "none"), "product.compression")
    spectra = choice(SPECTRA_POLICIES, get(table, "spectra", "none"), "product.spectra")(table)
    ignored = setdiff(intersect(keys(table), SAMPLED_SPECTRA_KEYS), policy_keys(spectra))
    isempty(ignored) || throw(ArgumentError("product.$(first(ignored)) applies to spectra = \"sampled\" only"))
    capacity = subtable(table, "pixel_capacity", "product")
    return ColumnarOutput(make(codec), spectra;
                          batch_rows=product_number(whole_number, table, "batch_rows", COLUMNAR_DEFAULT_BATCH_ROWS),
                          writer_tasks=product_number(whole_number, table, "writer_tasks", COLUMNAR_DEFAULT_WRITER_TASKS),
                          omit=map(optional_content, Tuple(distinct_names(get(table, "omit", COLUMNAR_DEFAULT_OMIT), "product.omit"))),
                          pixel_capacity=Dict{String,Int}(id => whole_number(n, "product.pixel_capacity.$id") for (id, n) in capacity),
                          covariance=choice(COVARIANCE_STORAGE, get(table, "covariance", "packed"), "product.covariance"),
                          violations=choice(VIOLATION_RECORDS, get(table, "violation_soundings", false), "product.violation_soundings"))
end

"""The product of a run that does not choose one: `product_output` of an empty `[product]` table."""
default_product() = product_output(Dict{String,Any}())

"""Whether a column of this content is declared under the run's `product.omit`."""
declared_content(o::ColumnarOutput, c::OptionalContent) = !(c in o.omit)
declared_content(o::ColumnarOutput, c::Content) = true

"""Whether a column of this content goes to the main table: per-pixel content only when all spectra are kept there."""
in_main_table(::Union{NoSpectra,SampledSpectra}, ::SpectraContent) = false
in_main_table(::SpectraPolicy, ::Content) = true
"""Whether a column of this content goes to the sampled-spectra table."""
in_spectra_table(::Union{SpectraContent,IdentifierContent}) = true
in_spectra_table(::Content) = false
