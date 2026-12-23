# RetrievalIO.jl (working name)

Row-oriented product files for satellite retrievals. A retrieval produces one
*row* per sounding; RetrievalIO preallocates a product for a known number of
rows, lets many tasks write batches of rows by index, in any order, and
leaves a product that standard tools read: netCDF (classic CDF-5 or netCDF-4)
or Zarr v2.

The package knows nothing about any retrieval. Its only dependencies are
`JSON`, `Base64` and `SHA`; NCDatasets (netCDF-4) and Blosc (Zarr codecs)
are weak dependencies loaded through package extensions (`import NCDatasets`,
`import Blosc`); `check_format` says which one a format needs.

Only distinctive names are exported (`ProductSchema`, `RowBatch`,
`BackgroundWriter`, `FixedText`, `CDF5`, `ZarrStore`, `NetCDF4`,
`ROW_WRITTEN_VARIABLE`). Generic names (`create`, `Variable`, `Dimension`,
`finalize!`, `read_variable`, …) are declared `public` but not exported: use
them qualified (`RetrievalIO.create`) or import them explicitly, so that they
cannot clash with other packages.

## Schema

```julia
using RetrievalIO
using RetrievalIO: Dimension, Variable, StaticVariable, UnmarkedFill
schema = ProductSchema("sounding",
    [Dimension("level", 20), Dimension("level_2", 20), Dimension("pixel_b", 80)],
    [Variable("sounding_id", Int64; marking=UnmarkedFill()),   # every value valid: no _FillValue
     Variable("xgas", Float64; attributes=Dict("units" => "mol mol-1")),
     Variable("averaging_kernel", Float32, ["level", "level_2"]),
     Variable("radiance_b", Float32, ["pixel_b"]),          # ragged: padded with fill
     Variable("pixel_count_b", Int32),                      # ... and a count variable
     Variable("status", FixedText{16})];
    statics=[StaticVariable("pressure", pressure_levels, ["level"])],
    attributes=Dict("title" => "my retrieval", "recipe_sha256" => digest))
```

* `ProductSchema(row_dimension, dimensions, variables; statics, attributes)`:
  the row dimension is implicit in every row variable and is the slowest
  axis (last in Julia, first in Python/C order).
* `Variable(name, T, dims; attributes, fill, marking)`: `T` is a numeric type
  (`Int8`…`UInt64`, `Float32`, `Float64`) or `FixedText{N}` (`N ≥ 1`; text
  longer than `N` bytes or containing NUL is an error, never truncated).
  `dims` are the non-row dimensions in Julia order. The default fill is `NaN`
  for floats and the netCDF default fill for integers.
* Fill marking: `marking=MarkedFill()` (default) declares the fill as missing
  data (`_FillValue` in netCDF, `fill_value` in Zarr), so CF readers mask it.
  `marking=UnmarkedFill()` is for quantities whose every value is valid
  (identifiers, flags): the fill bytes still pad and fill unwritten rows, but
  no `_FillValue` is written (Zarr `fill_value: null`; such Zarr arrays are
  written whole at creation, so no chunk is ever absent). `row_written` is
  unmarked: 0 is a value ("not written"), not missing data. An unmarked
  variable's fill bytes are not stored in the file; read back, they are the
  default fill.
* `StaticVariable(name, data, dims)`: variables without the row dimension
  (coordinates, names), written at creation.
* A per-row `row_written` flag (`UInt8`, 0/1, unmarked) is added to every schema.
* Fill values are given with `fill`, never as a `_FillValue` attribute
  (`_FillValue` and `_ARRAY_DIMENSIONS` are reserved); dimension names
  `text<N>` are reserved for text widths.
* **Names** (dimensions, variables, attributes) follow the netCDF classic
  name grammar, which also keeps them safe as Zarr directory names: not
  empty; first character a letter, digit, underscore or non-ASCII character
  (so no leading `.`, no `../x`); no control characters, DEL or `/`; no
  trailing whitespace; Unicode normal form C (other forms are rejected, not
  normalised). `RetrievalIO.check_name(name, what)` applies the rules. Dots
  and `+` are allowed (`o2+wco2.state`), but a producer that builds names
  from parts should use a separator its parts cannot contain. A variable may
  not repeat a dimension; names may not repeat across variables and statics.
* **Ragged quantities** (bands with different pixel counts, variable state
  lengths) use a padded dimension sized to the largest length, fill in the
  padding and a count variable. The package pads automatically when a value
  is shorter than the dimension; naming the count variable is the producer's
  choice.
* **Secondary tables** (for example a sampled-spectra table) are separate
  `ProductSchema`s with their own row dimension and an index variable that
  points back to the main rows. Each table is its own file (`create` needs the
  row count, which a sampled table knows only at the end).

## Array order: Julia vs C/NumPy

RetrievalIO speaks Julia's column-major order: `dims` lists the fastest axis
first and the row dimension is appended last. netCDF, Zarr, C and NumPy are
row-major and list the slowest axis first, so a variable declared with
`dims = ["a", "b"]` appears in Python as `var[row, b, a]`. The bytes are the
same; only the order in which axes are named is reversed.

**Per-row matrices.** To make NumPy's `M[row, i, j]` equal Julia's
`M[i, j]` (for example an averaging kernel `A[i, j] = ∂x̂ᵢ/∂xⱼ`), write the
transpose: declare Julia dims `(j_dim, i_dim)` and store `permutedims(M)`.
Give the two axes distinct dimension names (`state_retrieved`,
`state_true`) and say which is which in an attribute.

**Symmetric matrices** (covariances) are best stored as their packed lower
triangle, `n(n+1)/2` values per row instead of `n²`: element `(i, j)`,
`i ≥ j`, at one-based position `i(i-1)/2 + j`. This is row-major
lower-triangle order, NumPy's `np.tril_indices(n)` order:

```julia
RetrievalIO.pack_lower!(dest, A)       # length(dest) == RetrievalIO.packed_length(n)
A = RetrievalIO.unpack_lower(v)        # full symmetric matrix
RetrievalIO.packed_index(i, j)         # i ≥ j
```

```python
i, j = np.tril_indices(n)
A = np.empty((n, n)); A[i, j] = v; A[j, i] = v
```

## Schema fingerprint and versions

`RetrievalIO.schema_fingerprint(schema)` is the hex SHA-256 of a canonical
serialization of everything the layout depends on: dimensions, variables
(names, types, dimensions, attributes, fill bytes and marking) and static
variables with their data, but not the global attributes and not the row
count. Two products of one schema, for example two orbits, share it; any
change to a variable changes it. The serialization is versioned by
`RetrievalIO.RETRIEVALIO_SCHEMA_SERIALIZATION_VERSION` and documented in the
docstring. Producers should store the fingerprint as a global attribute
together with their own `schema_version` (the package cannot know when a
producer's content changes meaning). `RetrievalIO.read_schema(format, path)`
returns `(schema, nrows)` of a file; from CDF-5 the fingerprint is
reproduced exactly, from Zarr not always (JSON keeps no attribute element
types), so compare the stored attribute.

## Writing

```julia
using RetrievalIO: create, set_row!, write_attributes!, finalize!, rows_written
writer = create(CDF5(), "orbit.nc", schema, nrows)
bg = BackgroundWriter(writer; tasks=8)
for rows in batches                      # any order, contiguous or scattered rows
    b = RowBatch(schema, rows)
    for (j, r) in enumerate(rows)
        set_row!(b, schema, "xgas", j, xgas[r])
        set_row!(b, schema, "radiance_b", j, radiance[r])      # shorter → padded
    end
    put!(bg, b)
end
close(bg)                                 # waits and rethrows writer failures
write_attributes!(writer, Dict("rows_written" => rows_written(writer)))
finalize!(writer)
```

`BackgroundWriter(writer; tasks, item, assemble)` can also take raw items and
turn them into `RowBatch`es inside the writing tasks. After a failure
elsewhere, `RetrievalIO.abandon(bg)` drops the queued items, stops the tasks and
`abort!`s the writer (closes its files without completing the product). A product may have zero
rows (`nrows = 0`): every format writes a valid empty product (in netCDF the
row dimension is then the unlimited one, since a fixed dimension cannot have
length 0).

Memory: a `RowBatch` holds its rows (the producer chooses batch sizes; bound
them by bytes for very large rows). The CDF-5 writer byte-swaps through a
scratch buffer of at most `WRITE_SCRATCH_BYTES` (8 MiB) per call, or one row
if a row is larger; filling unwritten rows uses blocks of at most
`FILL_BLOCK_BYTES`. Zarr holds one buffer per partially delivered chunk
(about `chunk_target_bytes` each).

`check_format(format)` throws if a format cannot be written in this session
(a codec the format cannot store, Blosc or NCDatasets not loaded), so that a
caller can reject a configuration before any work; `create` checks again.

## Formats

| Format | Type | Parallel writes | Compression |
|---|---|---|---|
| netCDF classic CDF-5, fixed-size variables | `CDF5()` | yes: each task `pwrite`s its rows at offsets known from the header (no lock) | none (format has none) |
| Zarr v2 directory store | `ZarrStore(codec; chunk_target_bytes, chunk_max_rows)` | yes: rows are copied into per-chunk buffers; the task that completes a chunk encodes and writes it | `Uncompressed()`, Blosc `Zstd(level, shuffle)`, `LZ4(level, shuffle)`, `Deflate(level, shuffle)` |
| netCDF-4 / HDF5 | `NetCDF4(codec, storage)` (needs NCDatasets) | no: netCDF-C/HDF5 is not thread safe, writes are serialised (one slab per run of rows) | `Deflate(level, NoShuffle()/ByteShuffle())`; `Zstd` only if netCDF-C has the HDF5 zstd plugin |

Shuffle filters are types: `NoShuffle()`, `ByteShuffle()`, `BitShuffle()`.
A new format or codec is a new type with methods for `create`, `write_rows!`,
`write_attributes!`, `finalize!`, `read_variable` and `writer_type`
(format) or `encode_chunk`, `decode_chunk`, `compressor_json` (Zarr codec).

### CDF-5 layout

The package encodes the CDF-5 header itself (netCDF classic format
specification); the tests check that it is byte-identical to the header
netCDF-C writes for the same schema (`nc_set_fill(NC_NOFILL)`,
`nc__enddef(h_minfree=reserve, v_align=4)`, also for zero rows). Every variable is one contiguous
big-endian block, so row `r` of a variable starts at
`begin + (r - 1) * row_bytes`. Rows are byte-swapped in a task-local buffer
and written with `pwrite(2)`. The file is created sparse at its full size;
rows never written are filled at `finalize!`. The header keeps a reserve of
`max(header_reserve_bytes, size of the global attributes known at creation)`
(`CDF5(; header_reserve_bytes=1 MiB)`), so that `write_attributes!` before
`finalize!` adds attributes without moving data. If late attributes outgrow
the reserve, `finalize!` rewrites the file once with a larger header (a copy
into a temporary file renamed over the product) instead of failing.

Limits: CDF-5 has no compression, no groups and no string arrays
(a `Vector{String}` attribute becomes newline-separated text). Sizes are
64-bit. Readers need netCDF-C ≥ 4.4 (ncdump, NCDatasets, netCDF4-python,
xarray with the netCDF4 engine); scipy's netCDF reader does not read CDF-5.

### Zarr layout

One array per variable, C order, little-endian, chunked along the row
dimension only (other axes whole), `.` dimension separator, consolidated
metadata (`.zmetadata`) and `_ARRAY_DIMENSIONS` for xarray. Rows per chunk
are chosen per variable: the largest power of two of rows holding at most
`chunk_target_bytes` (at least one row), at most `chunk_max_rows` (a power of
two, default 16384). Every variable's chunks therefore nest inside the
chunks of `row_written`, and a `row_written` chunk is written only after all
data chunks of its rows are on disk. Static variables are one chunk each. Chunk files are written
once, complete, through a hidden temporary name and `rename`, which behaves the same
on local disks and NFS. `recompress(path, codec)` compresses an
uncompressed store in parallel (post-pass): it writes the compressed store
beside the old one, needs disk space for it, and then swaps the two.

## Guarantees

* **Thread safety**: `write_rows!` may be called concurrently with disjoint
  rows; writing a row twice is an error.
* **Determinism**: the data bytes depend only on the row contents, not on
  batch order, batch composition or the number of tasks (tested: CDF-5 files
  and Zarr chunk files are byte-identical for different orders and task
  counts).
* **Failed writes.** Every CDF-5 and Zarr write is checked to the last byte: a full
  disk or an exceeded quota throws, and no file is ever shorter than its content
  without an error (for netCDF-4 the library checks its own writes). A chunk, a rewritten CDF-5 header or a recompressed store replaces
  the old file or directory only once it is complete, so after a failure the
  old one is still there and the temporary one is removed.
* **Interrupted writes.** The package never calls `fsync`/`fdatasync`. What
  it guarantees therefore holds when the *process* dies (crash, `kill -9`,
  out of memory): the kernel keeps every completed `pwrite`/`rename`. After a
  power loss or kernel crash, data the kernel had not yet written back may
  be missing whatever `row_written` says; a caller that needs that must
  `fsync` the product itself (or keep the inputs to redo the orbit). Under
  process death (tested by killing a writer with SIGKILL):
  * CDF-5 has a complete header from the start. A row's variables are
    written in schema order and `row_written` last, so `row_written = 1`
    implies the row's data is in the file; unwritten rows hold zeros (not
    fill) and `row_written = 0`. `RetrievalIO.reopen(CDF5(), path)` continues
    writing the missing rows (static variables and attributes are kept).
    Late attributes exist only after `finalize!`.
  * Zarr metadata is complete from the start; only complete chunks exist on
    disk (written to a hidden temporary name, `.<chunk>.partial-…`, and
    renamed; a killed process can leave such a hidden file, which no reader
    looks at). `row_written` chunks are
    written after the data chunks of their rows, so `row_written = 1`
    implies the data; rows of incomplete chunks are lost and read as fill.
    There is no Zarr `reopen`.
  * `recompress` killed between its two renames leaves no store at its path.
    Both copies are complete then: rename `<path>.partial-<pid>` (compressed)
    or `<path>.replaced-<pid>` (the original) back to `<path>`.
  * netCDF-4/HDF5 makes no such promise: an HDF5 file not closed may be
    unreadable.

## Reading

Julia:

```julia
using NCDatasets
ds = NCDataset("orbit.nc")             # same for netCDF-4
xgas = ds["xgas"][:]                  # fill → missing
raw = ds["averaging_kernel"].var[:, :, :]   # (level, level_2, sounding)

using Zarr
z = zopen("orbit.zarr"; consolidated=true)
z["radiance_b"][:, 1:100]
```

Python:

```python
import xarray as xr
ds = xr.open_dataset("orbit.nc")       # dims (sounding, level_2, level)
ds = xr.open_zarr("orbit.zarr")
# Integer columns with _FillValue are decoded to float by default;
# use mask_and_scale=False to keep sounding IDs and flags as integers.
ds = xr.open_dataset("orbit.nc", mask_and_scale=False)
```

`RetrievalIO.read_variable(format, path, name)` reads a whole variable
without masking (used by tests and replays); `RetrievalIO.read_schema(format,
path)` returns the schema and row count.

## Recommended archive workflow

1. Write CDF-5 during processing: fastest, parallel, resumable, readable by
   every netCDF-C tool while it is being written.
2. Per orbit, convert to one compressed netCDF-4 file:
   `nccopy -k nc4 -d1 -s orbit.nc orbit.nc4` (deflate level 1 with byte
   shuffle; ~5× smaller for retrieval products). Verify that every variable
   reads back identical (values and attributes), record the SHA-256 of the
   archived file, then delete the CDF-5 file.
3. Record each orbit file in a catalog (orbit, time range, bounds, rows,
   schema fingerprint, software versions, SHA-256).

Use Zarr only where an object store is the target: a Zarr product is many
files (about 450 per orbit for a retrieval product with a few hundred
variables), which strains file systems and backups.

## Not included, and where it would plug in

* CF geolocation and grid-mapping conventions, time encoding: attributes on
  the producer's variables; the schema carries any attributes.
* Multi-file/granule indexing: a layer above `create` (one product per
  granule) and a separate index.
* Cloud object stores: a Zarr store type writing chunks through an object
  store API instead of files (`write_chunk`/`atomic_write`).
* MPI-parallel netCDF (PnetCDF or parallel HDF5): a new format type.
* Schema evolution and versioning: a producer `schema_version` global
  attribute next to `schema_fingerprint`, and reader-side checks.
* Multi-dimensional row index (imagers: along-track × across-track rows): a
  row dimension tuple in `ProductSchema` and a linear↔multi index map in
  `RowBatch`; formats already store any trailing axes.
* CF helpers (coordinates, bounds, `flag_values`/`flag_meanings`
  builders, standard names, time encoding): functions producing attributes;
  the schema carries any attributes.
* Scale/offset packing (`scale_factor`/`add_offset` integers): a packed
  element type converting in `set_row!`, plus the CF attributes.
* Opt-in lossy quantisation (bit rounding / `least_significant_digit`
  before compression): a Zarr filter or a value transform in `set_row!`,
  declared per variable.
* Per-variable chunk or codec overrides: a mapping from variable name to
  codec/chunk rows in `ZarrStore`/`NetCDF4`, used where today one codec and
  one rule serve all variables.
* Groups or multiple tables with a manifest: several `ProductSchema`s
  (today one file each, e.g. a sampled-spectra table) plus a manifest
  attribute or file naming them; netCDF-4 groups as a new format type.
* Masked reading (fill → missing, `row_written` filter): a reader layer;
  `read_variable` returns raw values.
* Append tables (row count unknown when writing starts): record-dimension
  CDF-5 or resizable Zarr arrays as new format types; today `create` needs
  the row count.
* Reopening Zarr stores for continuation and reading back netCDF-4 for
  continuation (CDF-5 `reopen` exists).
