# Standalone: julia --project=test test/host_pipeline.jl
# Host side of chunked fits. A chunk stream with several fitting tasks
# (src/retrieval/batched_fit.jl) delivers every scene once, in acquisition
# order, with the results of its own chunk, however the fits of different
# chunks overlap.
module HostPipelineCheck
import IMAPDOAS as I
using Test

struct FitFailure <: Exception end

# Scenes of four footprints in acquisition order (frame outer, footprint inner).
stream_scenes() = [I.SpectralScene((),frame,footprint,Int64(10frame+footprint),UInt64(0),:ready) for frame in 1:23 for footprint in 1:4]

@testset "Several chunk fitters keep acquisition order" begin
    scenes = stream_scenes()
    # Later chunks of some footprints finish first.
    fit(part) = (sleep(0.002*mod(first(part).frame+first(part).footprint,4)); [(s.sounding_id,s.frame) for s in part])
    for fitters in (1,3)
        delivered = Any[]
        I.stream_chunks(push -> foreach(push,scenes),x -> push!(delivered,x),(; size=5,fitters,fit))
        @test [first(d).sounding_id for d in delivered] == [s.sounding_id for s in scenes]
        @test all(((scene,result),) -> result == (scene.sounding_id,scene.frame),delivered)
    end
    @test I.chunk_fitters(nothing) == I.CHUNK_FITTERS
    @test I.chunk_fitters(I.FirstGuessMemory()) == 1
end

@testset "A failing fit stops every chunk fitter" begin
    scene = first(stream_scenes())
    pushes = Ref(0)
    reader(push) = for _ in 1:1000
        pushes[] += 1
        push(scene)
    end
    @test_throws Exception I.stream_chunks(reader,identity,(; size=1,fitters=3,fit=_ -> throw(FitFailure())))
    @test pushes[] < 1000
end
end
