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

    reference = IMAPDOAS.layer_depth(model,wavelength,pressure,temperature,column,nothing,true)
    depth = IMAPDOAS.float32_layer_depth(model,wavelength,pressure,temperature,column,nothing,true)
    @test depth isa Matrix{Float32}
    @test reinterpret(UInt32,vec(depth)) == reinterpret(UInt32,vec(Float32.(reference)))
    @test depth[:,1] == fill(nextfloat(1f0),2)
    @test depth[:,2] == fill(-nextfloat(1f0),2)
    @test all(iszero,depth[:,3]) && !any(signbit,depth[:,3])
    @test depth !== IMAPDOAS.float32_layer_depth(model,wavelength,pressure,temperature,column,nothing,true)
end
