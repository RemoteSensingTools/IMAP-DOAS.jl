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
