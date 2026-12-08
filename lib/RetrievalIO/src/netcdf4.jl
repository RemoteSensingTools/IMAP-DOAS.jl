"""Storage layout of a netCDF-4 variable."""
abstract type NetCDF4Storage end
"""One contiguous HDF5 dataset per variable (no compression possible)."""
struct Contiguous <: NetCDF4Storage end
"""Chunks of `rows` rows (all other axes whole), required for compression."""
struct RowChunks <: NetCDF4Storage
    rows::Int
end
RowChunks() = RowChunks(NETCDF4_DEFAULT_CHUNK_ROWS)

"""
    NetCDF4(codec=Uncompressed(), storage=Contiguous())

netCDF-4 (HDF5) product written through NCDatasets. The netCDF/HDF5 library
is not thread safe, so `write_rows!` calls are serialised: concurrent
producers queue on one lock and every variable is written as one slab per run
of consecutive rows. Requires NCDatasets to be loaded.
"""
struct NetCDF4{C<:Codec,S<:NetCDF4Storage} <: ProductFormat
    codec::C
    storage::S
end
NetCDF4(codec::Codec=Uncompressed()) = NetCDF4(codec, default_storage(codec))
default_storage(::Uncompressed) = Contiguous()
default_storage(::Codec) = RowChunks()

"""Create a netCDF-4 product; provided by the NCDatasets extension."""
function create_netcdf4 end
"""Check a netCDF-4 codec choice; provided by the NCDatasets extension."""
function check_netcdf4 end
function check_format(f::NetCDF4)
    applicable(check_netcdf4, f) || throw(ArgumentError("NetCDF4 output needs NCDatasets loaded (`import NCDatasets`)"))
    return check_netcdf4(f)
end
function create(f::NetCDF4, path::AbstractString, s::ProductSchema, nrows::Integer)
    check_format(f)
    return create_netcdf4(f, path, s, row_count(nrows))
end
