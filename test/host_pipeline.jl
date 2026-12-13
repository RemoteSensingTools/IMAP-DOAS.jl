# Standalone: julia --project=test test/host_pipeline.jl
# Host side of chunked fits. A chunk stream with several fitting tasks
# (src/retrieval/batched_fit.jl) delivers every scene once, in acquisition
# order, with the results of its own chunk, however the fits of different
# chunks overlap. Stacked layer matrices uploaded one sounding at a time
# (src/forward_model/window_design.jl) hold the bits of the host stack.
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
@testset "Stacked layer uploads hold the bits of the host stack" begin
    same_bits(a,b) = typeof(a) === typeof(b) && size(a) == size(b) && reinterpret(UInt32,vec(a)) == reinterpret(UInt32,vec(b))
    rows = 7
    batches = (
        # Soundings with their own row counts, a negative zero and a Float64 source.
        [Float32[1 2 3; 4 5 6], fill(-0f0,5,3), Float32.(reshape(1:21,7,3)) ./ 3],
        [reshape(collect(1.0:12.0),4,3) ./ 7, zeros(6,3)],
        # Positive zeros only stay the backend's zero fill, stored or not.
        [zeros(Float32,3,2), zeros(Float32,7,2)],
        [I.ZeroLayerCurvature{Float32}(3,2), I.ZeroLayerCurvature{Float32}(7,2)],
        [I.ZeroLayerCurvature{Float32}(3,2), Float32[1 2; 3 4]],
        # No layers.
        [zeros(Float32,4,0), zeros(Float32,6,0)])
    for matrices in batches
        @test same_bits(I.stacked_layers(Float32,matrices,rows,I.CPU()),I.stack_layers(Float32,matrices,rows))
    end
    @test_throws DimensionMismatch I.stacked_layers(Float32,[zeros(Float32,2,3),ones(Float32,2,2)],4,I.CPU())
    @test I.positive_zeros(zeros(3)) && !I.positive_zeros([0.0,-0.0]) && !I.positive_zeros([0.0,1e-300])
    # A sounding fitted alone receives the zeros stored.
    @test same_bits(I.stored_curvature(I.ZeroLayerCurvature{Float32}(3,2)),zeros(Float32,3,2))
end
end
