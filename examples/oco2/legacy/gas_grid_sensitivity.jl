# Run a gas-only fine-wavelength grid sweep on native OCO soundings.
include(joinpath(@__DIR__, "..", "native", "grid_benchmark.jl"))

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) >= 4 || error("usage: gas_grid_sensitivity.jl RUN.toml OUTPUT_DIR STEP_PM STEP_PM ...")
    source, directory = ARGS[1:2]
    read_run(source).backend isa CPU || error("use a CPU run")
    steps = get(TOML.parsefile(source)["oco"], "window_grid_step_nm", Dict())
    all(band -> haskey(steps, band), ("fluorescence_757nm", "fluorescence_771nm")) ||
        error("fix both oxygen spacings in oco.window_grid_step_nm")
    benchmark_grids(source, directory, parse.(Float64, ARGS[3:end]);
                    windows=("weak_co2_band", "strong_co2_band"), repeats=1, warm_frames=4)
end
