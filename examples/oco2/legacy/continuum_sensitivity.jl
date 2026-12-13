# Compare gas-window continua on the same OCO soundings and detector channels.
using IMAPDOAS, InstrumentOperator, LinearAlgebra, TOML

# compare_sensitivity.py scores the stored spectra.
const SPECTRA_PRODUCT = ColumnarOutput(IMAPDOAS.RetrievalIO.CDF5(), AllSpectra())

function continuum_sensitivity(run_path, output_dir)
    job = read_run(run_path)
    template = TOML.parsefile(job.recipe_path)
    mkpath(output_dir)
    for degree in 2:4
        settings = deepcopy(template)
        for id in ("weak_co2_band", "strong_co2_band")
            settings["windows"][id]["polynomial"] = Dict("basis"=>"legendre", "degree"=>degree)
        end
        model = Recipe(settings; directory=dirname(job.recipe_path))
        output = joinpath(output_dir,"legendre_$degree.nc")
        trial = Run(model; scene=job.scene, output, backend=job.backend,
                    precision=job.precision, fire_sounding_ids=job.fire_sounding_ids, product=SPECTRA_PRODUCT)
        println(run_retrieval(trial))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: continuum_sensitivity.jl RUN.toml OUTPUT_DIR")
    BLAS.set_num_threads(1)
    continuum_sensitivity(ARGS...)
end
