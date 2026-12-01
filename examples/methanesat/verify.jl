using IMAPDOAS
using HDF5
using LinearAlgebra
using Printf
using Test

# Exercise the production writer as well as the in-memory forward model.
function read_product(run)
    mktempdir() do tmp
        job = Run(run.recipe, run.recipe_path, run.scene, joinpath(tmp, "result.h5"),
                  run.backend, run.precision)
        h5open(run_retrieval(job), "r") do file
            group = file["soundings/1/band1/1"]
            products = Dict{String,NamedTuple}()
            for id in keys(group["columns"])
                column = group["columns/$id"]
                products[id] = (; dry_mole_fraction=read(column["dry_mole_fraction"]),
                    vertical_column=read(column["vertical_column"]), sigma=read(column["sigma"]),
                    averaging_kernel=read(column["averaging_kernel"]))
            end
            (; state=read(group["state"]), covariance=read(group["covariance"]),
               averaging_kernel=read(group["averaging_kernel"]), dof=read(group["dof"]),
               chi2=read(group["chi2"]), names=read(group["names"]), columns=products,
               status=Symbol(read(attributes(group)["status"])))
        end
    end
end

function verify(run)
    scene = only(prepare(run))
    fit = read_product(run)
    @test fit.status == :converged
    h5open(run.scene, "r") do f
        r = f["reference"]
        w = f["windows/band1"]
        # Reference state order is [gas scales; continuum], IMAPDOAS reports [continuum; gas scales].
        reference_names = replace.(read(r["state_names"]), r"^poly(\d+)$" => s"band1.P\1")
        order = [only(findall(==(name), reference_names)) for name in fit.names]
        state = read(r["state"])[order]
        cov = read(r["posterior_covariance"])[order, order]
        ak = read(r["averaging_kernel"])[order, order]
        fit_sigma = sqrt.(diag(cov))
        sigma = vec(read(w["noise_sigma"]))
        model = simulate(scene, state[1:4], state[5:end])
        relative_model = maximum(abs.((model .- read(r["model_radiance"])) ./ sigma))
        state_error = maximum(abs.((fit.state .- state) ./ fit_sigma))
        @printf("Maximum forward difference = %.5g noise σ; state difference = %.5g posterior σ\n",
                relative_model, state_error)
        @test relative_model < 0.01
        @test state_error < 0.05
        @test maximum(abs.((fit.covariance .- cov) ./ (fit_sigma * fit_sigma'))) < 0.01
        @test abs(fit.dof - tr(ak)) < 0.01
        # The source stores N−state_count, whereas IMAPDOAS uses N−tr(A).
        @test fit.chi2 * (length(sigma) - fit.dof) ≈ read(r["measurement_chi2"]) rtol=1e-4
        @test maximum(abs.((fit.averaging_kernel .- ak) .* (fit_sigma' ./ fit_sigma))) < 0.01
        # Check the full Jacobian before any continuum projection, including the three H₂O groups.
        K = read(r["jacobian"])[:,order]
        for i in eachindex(state)
            dx = 1e-5
            hi, lo = copy(state), copy(state)
            hi[i] += dx
            lo[i] -= dx
            slope = (simulate(scene, hi[1:4], hi[5:end]) - simulate(scene, lo[1:4], lo[5:end])) / (2dx)
            @test maximum(abs, slope .- K[:,i]) < 1e-4 * maximum(abs, K[:,i])
        end
        for gas in ("CO2", "CH4", "H2O")
            expected = r["columns/$gas"]
            product = fit.columns["band1." * gas]
            @test abs(product.dry_mole_fraction - read(expected["dry_mole_fraction"])) <
                0.05 * read(expected["dry_mole_fraction_sigma"])
            @test product.sigma ≈ read(expected["dry_mole_fraction_sigma"]) rtol=0.01
            @test product.vertical_column ≈ read(expected["vcd_molec_cm2"]) rtol=1e-3
            # Project all nine true gas perturbations, retaining cross-gas sensitivities.
            prior_column = dot(read(w["dry_air_column"]), read(w["prior_vmr/$gas"])) / sum(read(w["dry_air_column"]))
            truth = read(r["true_gas_scales"]) .- 1
            smoothed = prior_column + dot(product.averaging_kernel[5:end], truth)
            @test abs(smoothed - read(expected["smoothed_truth"])) < 0.05 * product.sigma
            @printf("%s dry mole fraction %.8g ± %.3g; smoothed truth %.8g\n",
                    gas, product.dry_mole_fraction, product.sigma, smoothed)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    @testset "Independent MethaneSAT gas-column reference" begin
        paths = isempty(ARGS) ? joinpath.(Ref(@__DIR__), ["run.toml", "run_aod025.toml"]) : ARGS
        for path in paths
            run = read_run(path)
            if run.backend isa NVIDIA
                @eval import CUDA
                CUDA.allowscalar(false)
            end
            @testset "$(basename(run.scene))" begin
                verify(run)
            end
        end
    end
end
