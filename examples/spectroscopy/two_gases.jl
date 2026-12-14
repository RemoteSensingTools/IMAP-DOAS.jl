# Jointly retrieve two gas multipliers from a synthetic, partly blended absorption band.
# Run with julia --project=. examples/spectroscopy/two_gases.jl
using IMAPDOAS
using LinearAlgebra: tr
using Printf: @printf
using TOML

# Illustrative vertical optical depths, not laboratory line positions or strengths.
wavelength_nm = collect(1599.0:0.005:1601.0)
line(center, width) = exp.(-0.5 .* ((wavelength_nm .- center) ./ width).^2)
co2 = 0.095 .* line(1600.00, 0.065) .+ 0.025 .* line(1599.55, 0.045)
ch4 = 0.085 .* line(1600.03, 0.060) .+ 0.022 .* line(1600.48, 0.050)
detector_nm = wavelength_nm[11:4:end-10]
response = [exp(-0.5 * ((d - w) / 0.015)^2) for d in detector_nm, w in wavelength_nm]
response ./= sum(response; dims=2)

# Simulate an independent observation. Use a fixed perturbation so every run agrees.
truth = [1.08, 0.93]
airmass = 1.2
slant_depth = (2 * airmass) .* (truth[1] .* co2 .+ truth[2] .* ch4)
clean = response * (0.4 .* exp.(-slant_depth))
noise = fill(0.003, length(clean))
radiance = clean .+ noise .* sqrt(2) .* sin.(1.7 .* eachindex(clean))
data = Dict("wavelength_nm"=>wavelength_nm, "detector_nm"=>detector_nm,
            "response"=>response, "solar"=>ones(length(wavelength_nm)),
            "incident_airmass"=>airmass, "viewing_airmass"=>airmass,
            "pressure_hpa"=>[800.0], "optical_depth/CO2"=>reshape(co2,:,1),
            "optical_depth/CH4"=>reshape(ch4,:,1), "radiance"=>radiance, "noise_sigma"=>noise)

# The two gases compete for the same absorption. Fit a constant continuum as well.
prior = GaussianPrior(1.0, 0.20)
carbon = State(:carbon, GasScale(); species="CO2", prior)
methane = State(:methane, GasScale(); species="CH4", prior)
band = Window(:blend; range_nm=(1599.0,1601.0), continuum_degree=0, states=(:carbon,:methane))
model = RetrievalModel((band, carbon, methane))
scene = prepare(model, Dict("blend"=>data))
fit = only(only(retrieve(model,scene)).fits)
@assert fit.accepted && fit.status == :converged

# Select by name so the continuum coefficient cannot enter the gas submatrices.
indices = [only(findall(==(name),fit.names)) for name in ("carbon","methane")]
gas = fit.state[indices]
sigma = fit.posterior_sigma[indices]
S = fit.covariance[indices,indices]
A = fit.averaging_kernel[indices,indices]
correlation = S[1,2] / (sigma[1] * sigma[2])
for (i,name) in enumerate(("CO2","CH4"))
    @printf("%s   truth %.3f    fit %.5f ± %.5f\n",name,truth[i],gas[i],sigma[i])
end
@printf("Reduced chi-squared %.4f    gas DOFS %.4f    correlation %.4f\n",fit.chi2,tr(A),correlation)
println("Gas posterior covariance (CO2, CH4)\n",S)
println("Gas averaging kernel (CO2, CH4)\n",A)

# Optional machine-readable output for the tutorial figure.
if !isempty(ARGS)
    open(only(ARGS),"w") do io
        TOML.print(io,Dict("truth"=>truth, "fit"=>gas, "sigma"=>sigma, "chi2"=>fit.chi2,
                           "wavelength"=>detector_nm, "radiance"=>radiance, "modeled"=>fit.modeled,
                           "covariance"=>collect(eachrow(S)), "kernel"=>collect(eachrow(A))))
    end
end
