#!/usr/bin/env julia
module OCO2GoldenCheck

using HDF5
using LinearAlgebra: diag, dot
using Printf: @printf
using Statistics: mean
using TOML: parsefile

function check_match(condition, name, failures)
    condition || push!(failures, name)
end

function relative_sif(state, window)
    lower, upper = window["range_nm"]
    x = 2 * (window["reference_nm"] - (lower + upper) / 2) / (upper - lower)
    basis = [one(x), x]
    for k in 2:window["continuum_degree"]
        push!(basis, ((2k - 1) * x * basis[end] - (k - 1) * basis[end-1]) / k)
    end
    return state[end-2] / dot(basis, state[1:end-3])
end

"""Verify the CPU or CUDA output from the golden OCO-2 scene and recipe."""
function compare_golden(fixture_path, result_path)
    failures = String[]
    windows = parsefile(joinpath(@__DIR__, "recipe.toml"))["windows"]
    h5open(fixture_path, "r") do fixture
        h5open(result_path, "r") do result
            scenes = fixture["soundings"]
            results = result["soundings"]
            length(scenes) == length(results) || error("Result has the wrong number of soundings")
            for (index, key) in enumerate(sort(collect(keys(scenes))))
                scene = scenes[key]
                for window in ("w758", "w770")
                    ref = scene["reference/$window"]
                    legacy = scene["historical/$window"]
                    data = scene["windows/$window"]
                    fit = results["$index/$window/1"]
                    name = "frame $(parse(Int, key)), $window"
                    get_attr(g, k) = read(attributes(g)[k])
                    check_match(get_attr(fit, "frame") == get_attr(scene, "frame"), "$name frame", failures)
                    check_match(get_attr(fit, "footprint") == get_attr(scene, "footprint"), "$name footprint", failures)
                    check_match((get_attr(fit, "status") == "converged") == Bool(read(ref["converged"])),
                                "$name convergence status", failures)
                    used_previous = isfinite(read(ref["shift_sigma_nm"]))
                    check_match(Bool(get_attr(fit, "previous_frame_prior")) == used_previous,
                                "$name propagation flag", failures)

                    expected = read(ref["state"])
                    actual = read(fit["state"])
                    length(actual) == length(expected) || error("$name has the wrong number of states")
                    gas = window == "w758" ? "h2o758" : "pressure770"
                    shift = window == "w758" ? "shift758" : "shift770"
                    names = read(fit["names"])
                    check_match(names[end-1:end] == [shift, gas], "$name state layout", failures)
                    # Convert the reference's nm and slant H₂O to the recipe's
                    # pm and log scale, including the covariance Jacobian.
                    transform = ones(length(expected))
                    expected[end-1] *= 1000
                    transform[end-1] = 1000
                    if window == "w758"
                        anchor = read(data["h2o_anchor_kg_m2"])
                        transform[end] = inv(expected[end])
                        expected[end] = log(expected[end] / anchor)
                    end
                    expected_cov = read(ref["posterior_covariance"]) .* (transform * transform')
                    sigma = sqrt.(diag(expected_cov))
                    prior_mean = read(fit["nonlinear_prior_mean"])
                    prior_sigma = read(fit["nonlinear_prior_sigma"])
                    initial = read(fit["nonlinear_initial"])
                    ref_shift_sigma = 1000 * read(ref["shift_sigma_nm"])
                    check_match(isapprox(prior_mean[1], 1000 * read(ref["shift_prior_nm"]); atol=0.01 * sigma[end-1]),
                                "$name shift prior mean", failures)
                    check_match(isapprox(prior_sigma[1], ref_shift_sigma; rtol=0.01), "$name shift prior sigma", failures)
                    check_match(isapprox(initial[1], 1000 * read(ref["shift_initial_nm"]); atol=0.01 * sigma[end-1]),
                                "$name shift initialization", failures)
                    gas_initial = read(ref["gas_initial"])
                    gas_initial = window == "w758" ? log(gas_initial / read(data["h2o_anchor_kg_m2"])) : gas_initial
                    check_match(isapprox(initial[2], gas_initial; atol=0.01 * sigma[end]), "$name gas initialization", failures)
                    gas_mean = window == "w758" ? 0.0 : read(data["prior_mean/pressure770"])
                    gas_sigma = window == "w758" ? sqrt(log(2.0)) : 300.0
                    check_match(isapprox(prior_mean[2], gas_mean), "$name gas prior mean", failures)
                    check_match(isapprox(prior_sigma[2], gas_sigma), "$name gas prior sigma", failures)
                    normalized_state = maximum(abs.((actual - expected) ./ sigma))
                    scaled_cov = (read(fit["covariance"]) - expected_cov) ./ (sigma * sigma')
                    covariance_error = maximum(abs, scaled_cov)
                    averaging_kernel_error = maximum(abs, diag(read(fit["averaging_kernel"])) -
                                                              read(ref["averaging_kernel_diagonal"]))
                    modeled = read(fit["modeled"])
                    noise = read(data["noise_sigma"])
                    modeled_error = sqrt(mean(abs2, (modeled - read(ref["fitted_radiance"])) ./ noise))
                    historical_modeled_error = sqrt(mean(abs2, (modeled - read(legacy["fitted_radiance"])) ./ noise))
                    historical_rel_sif_error = abs(relative_sif(actual, windows[window]) - read(legacy["relative_sif"]))
                    chi2_error = abs(read(fit["chi2"]) - read(ref["reduced_chi2"]))
                    @printf("%-20s walk=%-5s state/σ=%.4g cov/(σᵢσⱼ)=%.4g model/noise RMS=%.4g legacy model/noise RMS=%.4g Δχ²=%.4g\n",
                            name, used_previous, normalized_state, covariance_error, modeled_error,
                            historical_modeled_error, chi2_error)
                    check_match(normalized_state <= 0.01, "$name state", failures)
                    check_match(covariance_error <= 0.01, "$name posterior covariance", failures)
                    check_match(averaging_kernel_error <= 0.01, "$name averaging kernel", failures)
                    check_match(modeled_error <= 0.002, "$name fitted radiance", failures)
                    check_match(historical_modeled_error <= 0.002, "$name historical fitted radiance", failures)
                    check_match(historical_rel_sif_error <= 2e-5, "$name historical relative SIF", failures)
                    check_match(chi2_error <= 0.002, "$name reduced chi-square", failures)
                end
            end
        end
    end
    isempty(failures) || error("Golden comparison failed for " * join(failures, ", "))
    println("OCO-2 golden comparison passed")
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (1, 2) || error("usage: compare_golden.jl RESULT [FIXTURE]")
    OCO2GoldenCheck.compare_golden(get(ARGS, 2, joinpath(@__DIR__, "golden_scene.h5")), ARGS[1])
end
