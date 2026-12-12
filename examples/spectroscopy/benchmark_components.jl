# Run with one Julia thread from the repository root:
# julia -t1 --project=. examples/spectroscopy/benchmark_components.jl
import IMAPDOAS as I
using LinearAlgebra, Statistics

function measure(f, io, precision, stage; calls=1, repeats=11)
    function sample()
        for _ in 1:calls
            f()
        end
    end
    sample()  # compile the operation and warm its data
    samples = [@timed sample() for _ in 1:repeats]
    println(io, join((precision, stage, calls, repeats,
                       median(s.time for s in samples) * 1e6 / calls,
                       median(s.bytes for s in samples) / calls), ','))
end

function benchmark(io, precision)
    job = I.read_run(joinpath(@__DIR__, "run.toml"))
    prepare_scene() = only(I.prepare(job.recipe, job.scene; precision))
    scene = prepare_scene()
    group = only(scene.groups)
    window = only(group)
    solver_inputs() = I.group_inputs(group, scene, I.walk_history(precision);acceptance=I.DEFAULT_FIT_ACCEPTANCE)
    inputs = solver_inputs()
    design = I.window_design(window, [s.id for s in inputs.states], I.CPU(), 1:1)
    forward() = design(inputs.initial)
    forward()
    project!() = I.convolve_response!(design.work.convolved_matrix, design.arrays.response, design.work.fine_matrix)
    project!()

    # Each synthetic pixel integrates three fine samples with weights 1:2:1.
    fine = design.work.fine_matrix
    centers = 5:3:(size(fine, 1)-4)
    expected = (fine[centers .- 1, :] + 2 * fine[centers, :] + fine[centers .+ 1, :]) / 4
    @assert design.work.convolved_matrix ≈ expected
    fit() = only(only(I.retrieve(job.recipe, scene)).fits)
    result = fit()
    gas = only(findall(==("co2_scale"), result.names))
    @assert result.status == :converged && abs(result.state[gas] - 1.04) < 1e-3

    measure(prepare_scene, io, precision, "prepare_file_and_layer_optics")
    measure(solver_inputs, io, precision, "assemble_prior_and_measurement"; calls=10)
    measure(project!, io, precision, "apply_detector_response"; calls=100)
    measure(forward, io, precision, "evaluate_prepared_forward"; calls=50)
    measure(fit, io, precision, "retrieve_prepared_scene")
end

BLAS.set_num_threads(1)
println("working_precision,component,calls_per_sample,samples,median_microseconds_per_call,host_bytes_per_call")
for precision in (Float64, Float32)
    benchmark(stdout, precision)
end
