# Check the result of running examples/spectroscopy/run.toml.
using IMAPDOAS

file = joinpath(@__DIR__, "result.nc")
fit = read_fit(IMAPDOAS.RetrievalIO.CDF5(), file, 1, "co2")
@assert fit.accepted

# The fit includes the continuum. Select the gas by its name.
i = only(findall(==("co2_scale"), fit.names))
@assert isapprox(fit.state[i], 1.04; atol=1e-6)
println("CO₂ scale = ", round(fit.state[i]; digits=5), " ± ",
        round(fit.posterior_sigma[i]; digits=5), " (injected 1.04)")
println(file)
