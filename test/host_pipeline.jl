# Standalone: julia --project=test test/host_pipeline.jl
# Host side of chunked fits. A chunk stream with several fitting tasks
# (src/retrieval/batched_fit.jl) delivers every scene once, in acquisition
# order, with the results of its own chunk, however the fits of different
# chunks overlap; each fitting task reuses host batches of its own
# (src/numerics/chunk_staging.jl), which give the batches of fresh ones
# without allocating new ones.
# Stacked layer matrices uploaded one sounding at a time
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
    # Each fitting task fits with staging of its own.
    owners = Base.Lockable(IdDict{Any,Set{Task}}())
    fit_staged(part,staging) = (lock(o -> push!(get!(Set{Task},o,staging),current_task()),owners); fit(part))
    I.stream_chunks(push -> foreach(push,scenes),identity,(; size=5,fitters=3,fit=fit_staged,staging=() -> I.ChunkStaging(I.CPU())))
    # One staging per task: no staging is shared by two tasks or created per chunk.
    @test lock(o -> all(==(1)∘length,values(o)) && length(o) == length(union(values(o)...)) <= 3,owners)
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
@testset "Reused chunk staging gives the batches of fresh ones" begin
    AA = I.AA
    staging = I.ChunkStaging(I.CPU())
    staged = I.window_staging(staging,"window",Float32)
    @test I.window_staging(staging,"window",Float32) === staged && I.window_staging(staging,"other",Float32) !== staged
    # A smaller chunk after a larger one finds zeros in its padding, not the larger chunk's values.
    padded(columns) = [i <= length(c) ? Float32(c[i]) : 0f0 for i in 1:maximum(length,columns), c in columns]
    long, short = [Float32[1,2,3,4,5],[6.0,7.0]], [Float32[-0.0],Float32[8,9]]
    for columns in (long,short,long,short)
        batch = I.stage_columns(staged.solar,I.CPU(),Float32,columns)
        @test eltype(batch) == Float32 && isequal(batch,padded(columns)) && parent(parent(batch)) === staged.solar.device
    end
    @test_throws ArgumentError I.upload!(staged.solar,I.leading_array(staged.solar_wavelength_nm.host,(2,2)))
    # A reused batch allocates only small wrappers, far less than one batch.
    wide = [fill(1f0,20_000),fill(2f0,15_000)]
    I.stage_columns(staged.solar,I.CPU(),Float32,wide)
    @test (@allocated I.stage_columns(staged.solar,I.CPU(),Float32,wide)) < sizeof(padded(wide)) ÷ 4
    # Stencils keep the weight type of their tables (here Float64) in a Float32 staging, and
    # each array is uploaded whole into its own backend vector.
    nodes = collect(1.0:0.5:20.0)
    rows = 9
    padding(w,n,j) = ndims(w) == 2 ? w[n+1:end,j] : w[:,n+1:end,j]
    for scheme in (AA.LinearSpectralInterpolation(),AA.CatmullRomSpectralInterpolation())
        stencil(q) = AA.absco_spectral_stencil(scheme,nodes,q,Float64)
        large, small = [stencil(collect(3.1:0.7:8.7)),stencil([5.2,6.3])], [stencil([4.05])]
        for stencils in (large,small,large)
            batch = I.staged_stencils(staged.stencils,nothing,stencils,rows)
            lower, weights = getfield(batch,1), getfield(batch,2)
            upload = staged.stencils.uploads[Float64]
            @test parent(parent(lower)) === upload.lower.device && parent(parent(weights)) === upload.weights.device
            @test eltype(weights) === Float64 && size(lower) == (rows,length(stencils))
            @test all(f -> isequal(getfield(batch,f),getfield(AA.batch_stencils(stencils,rows),f)),fieldnames(typeof(batch)))
            @test all(j -> all(iszero,lower[length(stencils[j].lower)+1:end,j]) &&
                           all(x -> x === 0.0,padding(weights,length(stencils[j].lower),j)),eachindex(stencils))
        end
        wide = [stencil(collect(range(2.0,19.0;length=20_000))) for _ in 1:2]
        I.staged_stencils(staged.stencils,nothing,wide,20_000)
        @test (@allocated I.staged_stencils(staged.stencils,nothing,wide,20_000)) < sizeof(AA.batch_stencils(wide,20_000).lower) ÷ 4
    end
    # A fitting task frees the backend vectors when it ends.
    I.release!(staging)
    @test isempty(staged.solar.device) && isempty(staged.stencils.uploads[Float64].weights.device)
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
