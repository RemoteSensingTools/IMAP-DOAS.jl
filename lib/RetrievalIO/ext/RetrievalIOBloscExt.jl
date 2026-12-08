module RetrievalIOBloscExt

# Blosc chunk codecs for Zarr stores (numcodecs "blosc" id), using the
# context API so that tasks can compress concurrently with different settings.

import Blosc
using RetrievalIO: Codec, Zstd, LZ4, Deflate, NoShuffle, ByteShuffle, BitShuffle
import RetrievalIO: encode_chunk, decode_chunk, compressor_json, codec_from_json

const BLOSC_SHUFFLE_CODES = (NoShuffle=Blosc.NOSHUFFLE, ByteShuffle=Blosc.SHUFFLE, BitShuffle=Blosc.BITSHUFFLE)
const BLOSC_AUTOMATIC_BLOCKSIZE = 0
const BLOSC_INTERNAL_THREADS = 1
const BLOSC_MAX_TYPESIZE = Blosc.MAX_TYPESIZE

blosc_shuffle(::NoShuffle) = BLOSC_SHUFFLE_CODES.NoShuffle
blosc_shuffle(::ByteShuffle) = BLOSC_SHUFFLE_CODES.ByteShuffle
blosc_shuffle(::BitShuffle) = BLOSC_SHUFFLE_CODES.BitShuffle
blosc_name(::Zstd) = "zstd"
blosc_name(::LZ4) = "lz4"
blosc_name(::Deflate) = "zlib"
const BloscCodec = Union{Zstd,LZ4,Deflate}

compressor_json(c::BloscCodec) = Dict{String,Any}("id" => "blosc", "cname" => blosc_name(c), "clevel" => c.level,
                                                 "shuffle" => blosc_shuffle(c.shuffle), "blocksize" => BLOSC_AUTOMATIC_BLOCKSIZE)

function encode_chunk(c::BloscCodec, bytes::Vector{UInt8}, elsize)
    dest = Vector{UInt8}(undef, length(bytes) + Blosc.MAX_OVERHEAD)
    n = GC.@preserve bytes dest Blosc.blosc_compress_ctx(c.level, blosc_shuffle(c.shuffle), min(elsize, BLOSC_MAX_TYPESIZE),
        length(bytes), pointer(bytes), pointer(dest), length(dest), blosc_name(c), BLOSC_AUTOMATIC_BLOCKSIZE,
        BLOSC_INTERNAL_THREADS)
    n > 0 || error("Blosc compression failed ($n)")
    return resize!(dest, n)
end

struct BloscDecoder <: Codec end
codec_from_json(::Val{:blosc}, d) = BloscDecoder()
function decode_chunk(::Union{BloscDecoder,BloscCodec}, bytes::Vector{UInt8}, nbytes)
    dest = Vector{UInt8}(undef, nbytes)
    n = GC.@preserve bytes dest Blosc.blosc_decompress_ctx(pointer(bytes), pointer(dest), nbytes, BLOSC_INTERNAL_THREADS)
    n == nbytes || error("Blosc decompression returned $n of $nbytes bytes")
    return dest
end

end
