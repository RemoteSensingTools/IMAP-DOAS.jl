# Every tunable number of the package lives here. Values that a caller may
# change per product are typed fields with these defaults; the rest are file
# format facts that must not change.

"""Name of the per-row flag variable every writer adds to a product."""
const ROW_WRITTEN_VARIABLE = "row_written"
"""Value of `row_written` for a row that a batch delivered."""
const ROW_WRITTEN = 0x01
"""Value of `row_written` for a row that was never delivered."""
const ROW_NOT_WRITTEN = 0x00

"""Prefix of the dimension that holds the bytes of a fixed-width text element."""
const TEXT_DIMENSION_PREFIX = "text"
"""Names of the generated text dimensions (`text16`); producers may not use them."""
const TEXT_DIMENSION_PATTERN = Regex(string("^", TEXT_DIMENSION_PREFIX, "[0-9]+\$"))
"""Attribute holding a variable's fill value (written by every backend)."""
const FILL_VALUE_ATTRIBUTE = "_FillValue"
"""Zarr attribute naming an array's dimensions (the xarray convention)."""
const ZARR_DIMENSIONS_ATTRIBUTE = "_ARRAY_DIMENSIONS"
"""Variable attributes the backends write themselves; producers may not set them."""
const RESERVED_ATTRIBUTES = (FILL_VALUE_ATTRIBUTE, ZARR_DIMENSIONS_ATTRIBUTE)
"""Characters never allowed in a name (besides control characters and DEL): netCDF and directory separators."""
const NAME_FORBIDDEN_CHARACTERS = ('/',)
"""Smallest width of a text element (a text width is a netCDF dimension, and length 0 means unlimited)."""
const MIN_TEXT_WIDTH = 1
"""Version of the canonical serialization behind `schema_fingerprint`; changes whenever the serialization does."""
const RETRIEVALIO_SCHEMA_SERIALIZATION_VERSION = 1

# Default fill values follow netCDF-C (netcdf.h, NC_FILL_*) for integers so
# that every netCDF reader masks them without an explicit attribute check.
# Floating-point quantities use NaN, which CF readers and xarray mask too.
const FILL_INT8 = Int8(-127)
const FILL_UINT8 = UInt8(255)
const FILL_INT16 = Int16(-32767)
const FILL_UINT16 = UInt16(65535)
const FILL_INT32 = Int32(-2147483647)
const FILL_UINT32 = UInt32(4294967295)
const FILL_INT64 = Int64(-9223372036854775806)
const FILL_UINT64 = UInt64(18446744073709551614)

"""Default free header bytes reserved in a classic netCDF file so that
attributes added at finalisation (counts, late provenance) fit without moving
the data; equal to netCDF-C's usual `h_minfree`. The reserve is at least the
size of the global attributes known at creation (see `header_reserve`)."""
const CDF5_HEADER_RESERVE_BYTES = 1 << 20
"""Bytes read at a time while parsing a classic header."""
const CDF5_HEADER_READ_BYTES = 64 << 10
"""Suffix (followed by the process ID) of the temporary file used when a CDF-5 header is rewritten."""
const CDF5_REWRITE_SUFFIX = ".header-rewrite-"
"""Largest buffer used to copy data when a header outgrows its reserve and the file is rewritten."""
const CDF5_REWRITE_BLOCK_BYTES = 8 << 20
"""Largest per-call scratch buffer for byte-swapping rows (rows are written in blocks of at most this size)."""
const WRITE_SCRATCH_BYTES = 8 << 20
"""netCDF classic alignment of each variable's data section (`v_align`)."""
const CDF5_VARIABLE_ALIGNMENT = 4
"""Largest single `pwrite`; longer writes are split (Linux caps one call near 2 GiB)."""
const PWRITE_MAX_BYTES = 1 << 30
"""Largest fill block written at once when rows that were never delivered are filled."""
const FILL_BLOCK_BYTES = 8 << 20

"""Default target size of one Zarr chunk before compression."""
const ZARR_CHUNK_TARGET_BYTES = 8 << 20
"""Upper bound on rows per Zarr chunk (a power of two); bounds the data an
interrupted run can lose. Rows per chunk are powers of two, so every
variable's chunks nest inside the `row_written` chunks."""
const ZARR_CHUNK_MAX_ROWS = 16384
"""Zarr array memory order and chunk-key separator written to `.zarray`."""
const ZARR_ORDER = "C"
const ZARR_DIMENSION_SEPARATOR = "."
"""Zarr v2 format version written to `.zarray`, `.zgroup` and `.zmetadata`."""
const ZARR_FORMAT_VERSION = 2
"""Part of the name of a Zarr file, or of a recompressed store, that is still being written."""
const ZARR_PARTIAL_SUFFIX = ".partial-"
"""Suffix (followed by the process ID) of an uncompressed store while its recompressed copy takes its place."""
const ZARR_REPLACED_SUFFIX = ".replaced-"
"""Version of the consolidated-metadata convention written to `.zmetadata`."""
const ZARR_CONSOLIDATED_FORMAT_VERSION = 1

"""Rows per netCDF-4 chunk when chunked storage is selected without a size."""
const NETCDF4_DEFAULT_CHUNK_ROWS = 1024

"""Batches that may wait in a background writer's queue per writing task."""
const BACKGROUND_QUEUE_BATCHES_PER_TASK = 2
