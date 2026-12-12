# Compare Legendre continua on one sounding and one window using the same native optics.
using IMAPDOAS, InstrumentOperator
using TOML

"""Fit a prepared spectrum with the specified continuum and measurement uncertainties."""
function fit_window(recipe, scene, window, noise, backend)
    data = merge(window, (; window=only(recipe.windows), noise))
    observation = SpectralScene([(data,)], scene.frame, scene.footprint, scene.sounding_id,
                               scene.quality_flag, scene.status)
    only(only(retrieve(recipe, observation; backend)).fits)
end

"""Five-fold prediction error. Each valid channel is held out once in an eight-pixel block."""
function predict_blocks(recipe, scene, window, fit, folds, backend)
    y, sigma = vec(window.y), vec(window.noise)
    prediction = fill(NaN, length(y))
    successes = 0
    for k in 1:5
        held = fit.mask .& (folds .== k)
        any(held) || error("empty validation fold $k")
        noise = copy(window.noise)
        noise[held, 1] .= Inf
        trial = fit_window(recipe, scene, window, noise, backend)
        trial.mask == (fit.mask .& .!held) || error("inconsistent training mask")
        trial.status == :converged || continue
        prediction[held] .= trial.modeled[held]
        successes += 1
    end
    err = (y[fit.mask] .- prediction[fit.mask]) ./ sigma[fit.mask]
    return (; prediction, successes, rms=sqrt(sum(abs2, err) / length(err)))
end

function scan_sounding(run, scene, directory)
    window = only(only(scene.groups))
    size(window.y, 2) == 1 || error("select one sounding")
    id = window.window.id
    spec = TOML.parsefile(run.recipe_path)
    pixel = window.pixel
    isempty(pixel) && error("this study requires native detector pixel numbers")
    folds = mod.(div.(pixel .- first(pixel), 8), 5) .+ 1

    mkdir(directory)
    open(joinpath(directory, "observation.toml"), "w") do io
        TOML.print(io, Dict("sounding_id"=>scene.sounding_id, "frame"=>scene.frame,
                            "footprint"=>scene.footprint, "window"=>id))
    end
    open(joinpath(directory, "degrees.tsv"), "w") do summary
        println(summary, "degree\tstatus\tchannels\tdof\treduced_chi2\tcv_folds_converged\tcv_rms_sigma\txco2_ppm\txco2_sigma_ppm\txh2o_ppm")
        for degree in 0:6
            spec["windows"][id]["continuum_degree"] = degree
            recipe = Recipe(spec; directory=dirname(run.recipe_path))
            fit = fit_window(recipe, scene, window, window.noise, run.backend)
            cv = predict_blocks(recipe, scene, window, fit, folds, run.backend)
            co2, water = (fit.columns["$id.$gas"] for gas in ("CO2", "H2O"))
            row = (degree, fit.status, count(fit.mask), fit.dof, fit.chi2, cv.successes, cv.rms,
                   1e6 * co2.dry_mole_fraction, 1e6 * co2.sigma, 1e6 * water.dry_mole_fraction)
            println(summary, join(row, '\t'))
            open(joinpath(directory, "degree_$degree.tsv"), "w") do spectra
                println(spectra, "pixel\twavelength_nm\tvalid\tfold\tradiance\tsigma\tmodel\tresidual\theld_out_model")
                for i in eachindex(pixel)
                    row = (pixel[i], fit.detector_nm[i], fit.mask[i], folds[i], window.y[i,1],
                           window.noise[i,1], fit.modeled[i], fit.residual[i], cv.prediction[i])
                    println(spectra, join(row, '\t'))
                end
            end
        end
    end
end

"""Compare continua on every selected sounding and write one directory per frame and footprint."""
function check_degree(runfile, directory)
    ispath(directory) && error("choose a new output directory")
    mkpath(dirname(abspath(directory)))
    run = read_run(runfile)
    mktempdir(dirname(abspath(directory))) do tmp
        for scene in prepare(run)
            scene.status == :ready || error("frame $(scene.frame) footprint $(scene.footprint): $(scene.status)")
            scan_sounding(run, scene, joinpath(tmp, "frame_$(scene.frame)_fp$(scene.footprint)"))
        end
        mv(tmp, directory)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: check_degree.jl SINGLE_BAND_RUN.toml NEW_DIRECTORY")
    check_degree(ARGS...)
end
