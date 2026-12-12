using Test, IMAPDOAS
using Aqua
using ExplicitImports
using JET
using Documenter: DocMeta, doctest

# Positive control for the analyzer used by the strict numerical tests.
inference_control(v::Vector{Any}) = v[1] + 1

@testset "Package hygiene and inference" begin
    @test !isempty(JET.get_reports(JET.report_opt(inference_control,Tuple{Vector{Any}})))
    DocMeta.setdocmeta!(IMAPDOAS, :DocTestSetup, :(using IMAPDOAS); recursive=true)
    doctest(IMAPDOAS;manual=false)
    Aqua.test_all(IMAPDOAS)
    @test check_no_implicit_imports(IMAPDOAS) === nothing
    JET.@test_opt IMAPDOAS.scale(IMAPDOAS.GasLogScale(), 0.1)
    JET.@test_opt IMAPDOAS.legendre(3, 0.25)
    JET.test_package(IMAPDOAS; target_modules=(IMAPDOAS,))
end
