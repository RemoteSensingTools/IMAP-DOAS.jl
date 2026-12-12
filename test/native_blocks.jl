# Standalone: julia --project=test test/native_blocks.jl
# The native block reader (ext/oco/blocks.jl) prepares the same scenes, bit for
# bit, as the per-sounding reader, on a chunked and compressed synthetic L1B,
# also while product rows are written on other tasks. The concurrency is real
# only with more than one Julia thread (the test runner passes its own on).
module NativeBlockCheck
using HDF5: h5open, delete_object, API
import IMAPDOAS as I
import IMAPDOAS.RetrievalIO as RIO
import InstrumentOperator
using Test
import TOML
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

const Blocks = Base.get_extension(I,:IMAPDOASInstrumentOperatorExt)

"""
    same_bits(a, b)

Whether two values hold the same bits: numbers by type and `isequal` (NaN
equals NaN, -0.0 differs from 0.0), arrays and tuples element by element,
other objects field by field.
"""
same_bits(a,b) = same_bits(a,b,IdDict{Any,Any}())
same_bits(a::Number,b::Number,seen) = typeof(a) === typeof(b) && isequal(a,b)
same_bits(a::Union{Symbol,AbstractString,Nothing,Missing,Function,Type},b,seen) = typeof(a) === typeof(b) && isequal(a,b)
same_bits(a::AbstractArray,b::AbstractArray,seen) =
    typeof(a) === typeof(b) && size(a) == size(b) && all(i -> same_bits(a[i],b[i],seen),eachindex(a,b))
same_bits(a::AbstractDict,b::AbstractDict,seen) =
    typeof(a) === typeof(b) && keys(a) == keys(b) && all(k -> same_bits(a[k],b[k],seen),keys(a))
function same_bits(a,b,seen)
    typeof(a) === typeof(b) || return false
    a === b && return true
    get(seen,a,nothing) === b && return true
    seen[a] = b
    return all(n -> !isdefined(a,n) && !isdefined(b,n) ||
                    isdefined(a,n) && isdefined(b,n) && same_bits(getfield(a,n),getfield(b,n),seen),
               1:nfields(a))
end

# Rewrite the spectra of an offline L1B in chunks that span `frames` frames,
# one footprint and 64 (radiance) or 127 (spike residual) pixels, compressed.
function chunk_spectra!(path;frames)
    h5open(path,"r+") do h
        radiance = read(h["SoundingMeasurements/radiance_o2"])
        delete_object(h,"SoundingMeasurements/radiance_o2")
        h["SoundingMeasurements/radiance_o2",chunk=(64,1,frames),shuffle=true,deflate=4] = Float32.(radiance)
        spike = Int8[mod(p + 3fp + 7t, 19) - 9 for p in axes(radiance,1), fp in axes(radiance,2), t in axes(radiance,3)]
        h["SpikeEOF/spike_eof_weighted_residual_o2",chunk=(127,1,frames),deflate=4] = spike
    end
end

function prepared_scenes(run,reads)
    scenes = I.SpectralScene[]
    I.visit_native_scenes(s -> push!(scenes,s),run,run.scene;reads)
    return scenes
end

# Scenes through a chunk stream, as GPU runs prepare them, while two writer
# tasks write each delivered sounding ID to a netCDF-4 product, as the columnar
# writer does, and the block reader reads. Returns the scenes and the IDs read
# back from the product.
function streamed_scenes(run,reads,path)
    scenes = I.SpectralScene[]
    schema = RIO.ProductSchema("sounding",RIO.Dimension[],[RIO.Variable("sounding_id",Int64)])
    product = RIO.create(RIO.NetCDF4(),path,schema,length(run.scene.frames)*length(run.scene.footprints))
    writer = RIO.BackgroundWriter(product;tasks=2)
    chunk = (; size=3, fit=part -> fill(nothing,length(part)))
    I.visit_native_scenes(run,run.scene;reads,chunk) do (scene,_)
        push!(scenes,scene)
        batch = RIO.RowBatch(schema,[length(scenes)])
        RIO.set_row!(batch,schema,"sounding_id",1,scene.sounding_id)
        put!(writer,batch)
    end
    RIO.finalize!(close(writer))
    return scenes, RIO.read_variable(RIO.NetCDF4(),path,"sounding_id")
end

function native_run(dir,l1,met,frames,footprints,T)
    config = Dict("run_version"=>1,"recipe"=>"science.toml","output"=>"out.nc","precision"=>string(T),
        "oco"=>Dict("l1b"=>l1,"met"=>met,"frames"=>frames,"footprints"=>footprints,"workers"=>2,
                    "grid_step_nm"=>0.002,"pixel_ranges"=>Dict("a"=>[780,833])))
    path = joinpath(dir,"run.toml")
    open(io -> TOML.print(io,config),path,"w")
    return I.read_run(path)
end

@testset "Block reads prepare the scenes of per-sounding reads" begin
    mktempdir() do dir
        l1, met = joinpath(dir,"l1b.h5"), joinpath(dir,"met.h5")
        ids = offline_l1(l1;frames=11)
        chunk_spectra!(l1;frames=3)
        offline_met(met,ids;reduced=true)          # Met frames run backwards
        recipe_files(dir)
        # Whole chunks, a partial last chunk, a gap, frames out of order,
        # a revisited chunk and footprints that do not start at one. The values
        # read do not depend on the precision; the extended group repeats them in Float32.
        selections = ((collect(1:11),collect(1:8)), ([2,3,5,9,10,11],[2,5,7]), ([7,8,1,2,10],[8,3]), ([1,7,2],[1,4]))
        for (frames,footprints) in selections, T in comparison_precisions()
            run = native_run(dir,l1,met,frames,footprints,T)
            sounding = prepared_scenes(run,Blocks.SoundingReads())
            block = prepared_scenes(run,Blocks.BlockReads())
            @test length(sounding) == length(frames)*length(footprints)
            @test count(s -> s.status == :ready,sounding) > 0
            @test all(s -> !isnothing(only(only(s.groups)).spike),filter(s -> s.status == :ready,sounding))
            @test same_bits(sounding,block)
        end
        # A Float32 chunked stream with netCDF-4 product writes on two tasks while
        # the blocks are read. The reader holds no lock of its own: every
        # netCDF-C call, the reader's and the writers', holds NCDatasets' lock,
        # and the libhdf5 below netCDF-C, shared with HDF5.jl (whose finalizers
        # may close handles on any thread), takes its own lock on every call.
        @test API.h5_is_library_threadsafe()
        run = native_run(dir,l1,met,collect(1:11),collect(1:8),Float32)
        sounding = prepared_scenes(run,Blocks.SoundingReads())
        streamed, written = streamed_scenes(run,Blocks.BlockReads(),joinpath(dir,"written.nc"))
        @test same_bits(sounding,streamed)
        @test written == [s.sounding_id for s in sounding]
        # Radiance that is not chunked is read NATIVE_CONTIGUOUS_BLOCK_FRAMES frames
        # at a time; this L1B also has no spike EOF residual.
        plain = joinpath(dir,"plain.h5")
        offline_l1(plain;frames=11)
        run = native_run(dir,plain,met,[3,4,9],collect(1:8),Float64)
        @test same_bits(prepared_scenes(run,Blocks.SoundingReads()),prepared_scenes(run,Blocks.BlockReads()))
    end
end

@testset "Chunk-aligned pixel ranges and block plans" begin
    @test Blocks.chunk_ranges([38:89;780:833;894:995],64,1016) == [1:128,769:1016]
    @test Blocks.chunk_ranges([38,89,780,995],64,1016) == [1:128,769:832,961:1016]
    @test Blocks.chunk_ranges([5],64,40) == [1:40]
    @test Blocks.chunk_ranges(Int[],64,1016) == UnitRange{Int}[]
    @test !same_bits([1.0,NaN],[1.0,0.0]) && same_bits([1.0,NaN],[1.0,NaN]) && !same_bits(0.0,-0.0)
    @test !same_bits(Float32[1],[1.0])
end

end
