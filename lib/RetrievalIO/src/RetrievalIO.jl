"""
    RetrievalIO

Row-oriented product files for satellite retrievals: a declarative
[`ProductSchema`](@ref), batches of rows written by index from many tasks,
and interchangeable file formats ([`CDF5`](@ref), [`ZarrStore`](@ref) and,
with NCDatasets loaded, `NetCDF4`).

Only distinctive names are exported. Generic verbs and nouns (`create`,
`Variable`, `Dimension`, `finalize!`, `read_variable`, …) are public but not
exported; use them qualified (`RetrievalIO.create`) so that they cannot clash
with other packages.
"""
module RetrievalIO

using Base64: base64encode as base64
using SHA: sha256
import JSON

export ProductSchema, RowBatch, BackgroundWriter, FixedText, CDF5, ZarrStore, NetCDF4, ROW_WRITTEN_VARIABLE

public Dimension, Variable, StaticVariable, Attributes, MarkedFill, UnmarkedFill, FillMarking,
    set_row!, row_block, row_values, ProductFormat, ProductWriter, create, write_rows!, write_attributes!, finalize!, abort!, abandon,
    read_variable, read_attributes, variable_names, read_schema, reopen, rows_written, schema, writer_type, check_format, check_name,
    schema_fingerprint, RETRIEVALIO_SCHEMA_SERIALIZATION_VERSION,
    packed_length, packed_index, pack_lower!, unpack_lower,
    Contiguous, RowChunks, recompress, Codec, Uncompressed, Deflate, Zstd, LZ4,
    ShuffleFilter, NoShuffle, ByteShuffle, BitShuffle

include("constants.jl")
include("schema.jl")
include("batch.jl")
include("interface.jl")
include("json.jl")
include("matrices.jl")
include("cdf5.jl")
include("zarr.jl")
include("netcdf4.jl")

end
