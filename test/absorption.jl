using Test, IMAPDOAS, LinearAlgebra
import AtmosphericAbsorption as AA

@testset "Line-by-line CO₂ retrieval from the spectroscopy recipe" begin
    # Only IMAPDOAS is needed to read the HITRAN-format records, evaluate layer cross
    # sections at their p/T, and jointly fit gas and a first-order continuum.
    config = read_run(joinpath(@__DIR__, "..", "examples", "spectroscopy", "run.toml"))
    scene = only(prepare(config))
    fit = only(only(retrieve(config.recipe,scene)).fits)
    @test fit.status == :converged
    @test fit.names == ["co2.P0","co2.P1","co2_scale"]
    @test fit.state ≈ [0.35,0.03,1.04] atol=1e-6
    @test 0 < fit.columns["co2.CO2"].sigma < 1e-6
end

@testset "Float32 layer depth rounds after scaling and applying the archived sign" begin
    AA = IMAPDOAS.AA
    wavelength = [1612.,1613.]
    wavenumber = reverse(1e7 ./ wavelength)
    pressure,temperature = fill(500.,3),fill(280.,3)
    factor = 1.0 + 2.0^-25
    model = AA.AbscoLUT(2,-1,wavenumber,[500.],fill(280.,1,1),[0.],
        fill(factor,2,1,1,1);architecture=AA.CPU())
    column = [factor,-factor,-0.0]
    # Two table nodes: the lookup is explicitly linear.
    linear = AA.LinearSpectralInterpolation()

    reference = IMAPDOAS.layer_depth(model,wavelength,pressure,temperature,column,nothing,true;absco_interpolation=linear)
    depth = IMAPDOAS.float32_layer_depth(model,wavelength,pressure,temperature,column,nothing,true;absco_interpolation=linear)
    @test depth isa Matrix{Float32}
    @test reinterpret(UInt32,vec(depth)) == reinterpret(UInt32,vec(Float32.(reference)))
    @test depth[:,1] == fill(nextfloat(1f0),2)
    @test depth[:,2] == fill(-nextfloat(1f0),2)
    @test all(iszero,depth[:,3]) && !any(signbit,depth[:,3])
    @test depth !== IMAPDOAS.float32_layer_depth(model,wavelength,pressure,temperature,column,nothing,true;absco_interpolation=linear)

    # A Float32 lookup can donate its buffer, including when wavelength order
    # reverses a nonconstant spectrum and an archived path weight is negative.
    lut = AA.AbscoLUT(2,-1,wavenumber,Float32[500],fill(280f0,1,1),Float32[0],
        reshape(Float32[1,2],2,1,1,1);architecture=AA.CPU())
    for (archive, weights) in ((false,[factor,2factor,-0.0]),(true,column))
        reference = IMAPDOAS.layer_depth(lut,wavelength,pressure,temperature,weights,nothing,archive;absco_interpolation=linear)
        result = IMAPDOAS.float32_layer_depth(lut,wavelength,pressure,temperature,weights,nothing,archive;absco_interpolation=linear)
        @test reinterpret(UInt32,vec(result)) == reinterpret(UInt32,vec(Float32.(reference)))
    end
end

# A provider that hands out the same cached Float32 matrix on every lookup.
struct CachedSections <: IMAPDOAS.AA.AbstractCrossSectionModel
    sections::Matrix{Float32}
end
IMAPDOAS.cross_section_layers(model::CachedSections,ν,p,t,broadener,absco_interpolation,nodes) = model.sections

@testset "Float32 layer depth never modifies provider data" begin
    AA = IMAPDOAS.AA
    I = IMAPDOAS
    linear = AA.LinearSpectralInterpolation()
    bits(x) = reinterpret(UInt32,vec(x))
    wavelength = [1612.,1612.4,1613.]
    wavenumber = reverse(1e7 ./ wavelength)
    pressure, temperature = [400.,700.], [250.,270.]
    column = [1.5e20,-2.5e20]
    function check(model,snapshot;scheme=linear)
        before = deepcopy(snapshot(model))
        for archived in (false,true)
            weights = archived ? column : abs.(column)
            reference = I.layer_depth(model,wavelength,pressure,temperature,weights,nothing,archived;absco_interpolation=scheme)
            first_call = I.float32_layer_depth(model,wavelength,pressure,temperature,weights,nothing,archived;absco_interpolation=scheme)
            @test first_call isa Matrix{Float32}
            @test bits(first_call) == bits(Float32.(reference))
            # The provider's data are unchanged, so a second lookup agrees.
            @test isequal(snapshot(model),before)
            second_call = I.float32_layer_depth(model,wavelength,pressure,temperature,weights,nothing,archived;absco_interpolation=scheme)
            @test bits(second_call) == bits(first_call) && !Base.mightalias(first_call,second_call)
            @test !Base.mightalias(first_call,snapshot(model))
        end
    end

    # A custom provider keeps its matrix: the default ownership only reads it.
    cached = CachedSections(Float32[1 4; 2 5; 3 6] .* 1f-21)
    @test I.section_ownership(cached) isa I.ProviderOwnsSections
    check(cached,m -> m.sections)
    @test cached.sections == Float32[1 4; 2 5; 3 6] .* 1f-21

    # Built-in lookups allocate per call, in Float32 (donated buffer) and Float64 (converted).
    for T in (Float32,Float64)
        cube = T[1e-21*(1+i+10j+100k) for i in 1:3, j in 1:2, k in 1:2]
        table = AA.InterpolationModel(T.(wavenumber),T[300,800],T[240,280],cube,zero(T),AA.CPU())
        @test I.section_ownership(table) isa I.CallerOwnsSections
        check(table,m -> m.σ)
        # Seven table nodes, so the Catmull–Rom stencil has a node beyond each bracket.
        nodes = collect(range(first(wavenumber)-1,last(wavenumber)+1;length=7))
        lut = AA.AbscoLUT(2,-1,nodes,T[300,800],T[240 240; 280 280],T[0],
            T[1e-21*(1+sin(i)^2+10j+100k) for i in 1:7, _ in 1:1, j in 1:2, k in 1:2];architecture=AA.CPU())
        check(lut,m -> m.σ)
        check(lut,m -> m.σ;scheme=AA.CatmullRomSpectralInterpolation())
    end
    lines = I.load_spectroscopy(I.HitranLines(joinpath(@__DIR__,"..","examples","spectroscopy","co2_example.par"),"synthetic example"),
                                "CO2",AA.CPU())
    @test lines isa AA.LineByLineModel && I.section_ownership(lines) isa I.CallerOwnsSections
    check(lines,m -> m.lines.S;scheme=nothing)
end

@testset "ABSCO lookup stencils on the host" begin
    AA = IMAPDOAS.AA
    linear, cr = AA.LinearSpectralInterpolation(), AA.CatmullRomSpectralInterpolation()
    # A smooth line on non-uniform table nodes; the absorption grid is finer.
    ν = 12980 .+ cumsum([0.0; [0.01 * (1 + 0.2sin(1.3i)) for i in 1:199]])
    σ(x,p) = 1e-24 * (1 + p/1000) / (1 + ((x - 12980.97)/0.03)^2)
    pressure, temperature = [300.,800.], fill(250.,2)
    cube = [σ(ν[i],pressure[ip]) for i in eachindex(ν), _ in 1:1, _ in 1:2, ip in 1:2]
    lut = AA.AbscoLUT(7,-1,ν,pressure,[240. 240.; 260. 260.],[0.],cube;architecture=AA.CPU())
    wavelength = reverse(1e7 ./ collect(range(ν[3],ν[end-2];length=1601)))
    column = [1e23,2e23]
    exact = [σ(x,p) for x in 1e7 ./ wavelength, p in pressure] .* column'
    by(scheme) = IMAPDOAS.optical_depth(lut,wavelength,pressure,temperature,column;absco_interpolation=scheme)
    # Every provider-level lookup names its scheme; there is no silent default.
    @test_throws UndefKeywordError IMAPDOAS.optical_depth(lut,wavelength,pressure,temperature,column)
    # Cached validated nodes give the same lookup as nodes derived from the table.
    @test IMAPDOAS.optical_depth(lut,wavelength,pressure,temperature,column;absco_interpolation=cr,
                                 nodes=AA.SpectralNodes(lut)) == by(cr)
    error_linear, error_cr = maximum(abs,by(linear) .- exact), maximum(abs,by(cr) .- exact)
    @test error_cr < error_linear / 4
    # Catmull–Rom needs a table node beyond each bracket of the grid.
    edge = reverse(1e7 ./ [(ν[1]+ν[2])/2,ν[10]])
    @test_throws ArgumentError IMAPDOAS.optical_depth(lut,edge,pressure,temperature,column;absco_interpolation=cr)
    @test IMAPDOAS.optical_depth(lut,edge,pressure,temperature,column;absco_interpolation=linear) isa Matrix
end
