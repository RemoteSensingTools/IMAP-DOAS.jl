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
