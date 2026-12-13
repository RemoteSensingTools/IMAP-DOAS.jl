# Hold the atmosphere, fit algorithm and detector pixels fixed while comparing solar references and their sampling.
using IMAPDOAS, InstrumentOperator, LinearAlgebra
include("four_window_stage.jl")

# compare_sensitivity.py scores the stored spectra.
const SPECTRA_PRODUCT = ColumnarOutput(IMAPDOAS.RetrievalIO.CDF5(), AllSpectra())

function compare_four_solar(run_path, archive_root, jpl_dir, destination)
    job = read_run(run_path)
    job.recipe.solar isa ToonSolar || error("baseline recipe must synthesize the Toon solar spectrum")
    digest(job.recipe.solar.path) == LINE_SHA && job.recipe.solar.disk_fraction == 1 ||
        error("comparison requires the 2024 Toon line list and disk_fraction = 1")
    isinf(job.recipe.solar.line_margin_cm1) || error("use the full line list for the direct comparison")
    out = abspath(destination)
    mkdir(out)
    archive = TOML.parsefile(joinpath(@__DIR__,"oco_v42_4.toml"))
    legacy_files = archived_solar(archive_root,archive)
    posted = verified(jpl_dir, JPL_DISK_FILE, JPL_DISK_SHA)
    grid, trans, step, _ = jpl_slice(posted,(4800,13265))
    step == 0.01 || error("expected posted JPL grid at 0.01 cm⁻¹")
    lines = AA.ToonLineList(job.recipe.solar.path)
    sources = Dict(name=>String[] for name in ("jpl_posted","julia_posted_grid","julia_fine_grid"))
    for (lo,hi) in FOUR_WINDOW_SOLAR_BANDS
        nodes = searchsortedfirst(grid,lo):searchsortedlast(grid,hi)
        coarse = view(grid,nodes)
        fine = range(lo,hi;step=step/4)
        coarse == fine[1:4:end] || error("solar refinement must share every coarse-grid node")
        for (label,axis,spectrum) in (("jpl_posted",coarse,view(trans,nodes)),
                                      ("julia_posted_grid",coarse,AA.solar_transmittance(lines,coarse;disk_fraction=1)),
                                      ("julia_fine_grid",fine,AA.solar_transmittance(lines,fine;disk_fraction=1)))
            name = "$(label)_$(lo)_$(hi).tsv"
            provenance = label == "jpl_posted" ? "jpl_disk_sha256=$JPL_DISK_SHA disk_fraction=1 step_cm1=$step" :
                toon_table_provenance(LINE_SHA, label == "julia_fine_grid" ? step/4 : step)
            stage_table(out,name,axis,spectrum;provenance)
            push!(sources[label],joinpath(out,name))
        end
    end
    sources["v42_4_solar"] = legacy_files
    settings = TOML.parsefile(job.recipe_path)
    for label in ("toon_lines","jpl_posted","julia_posted_grid","julia_fine_grid","v42_4_solar")
        source = label == "toon_lines" ? settings["solar"] : Dict("source"=>"tabulated","files"=>sources[label])
        trial = Recipe(merge(settings, Dict("solar"=>source)); directory=dirname(job.recipe_path))
        output = joinpath(out,label*".nc")
        println(run_retrieval(Run(trial; scene=job.scene, output, backend=job.backend,
                                  precision=job.precision, fire_sounding_ids=job.fire_sounding_ids,
                                  product=SPECTRA_PRODUCT)))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 4 || error("usage: compare_four_solar.jl RUN.toml IMAP_DOAS_TRUNK JPL_DIR NEW_DIRECTORY")
    BLAS.set_num_threads(1)
    compare_four_solar(ARGS...)
end
