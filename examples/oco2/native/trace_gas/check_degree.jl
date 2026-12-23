# Compare Legendre continua of degree 0 to 6 in the one window of a native run, sounding by sounding.
using IMAPDOAS, InstrumentOperator
using TOML

const DEGREES = 0:6

"""
Prepare the soundings of `run` with a continuum of the given degree. Each degree is its own recipe,
and a scene can be fitted only with the recipe that prepared it.
"""
function prepare_degree(run, degree)
    spec = TOML.parsefile(run.recipe_path)
    only(values(spec["windows"]))["continuum_degree"] = degree
    recipe = Recipe(spec; directory=dirname(run.recipe_path))
    return (; degree, recipe, scenes=prepare(IMAPDOAS.with_fields(run; recipe)))
end

"""Fit a prepared spectrum with the specified measurement uncertainties."""
function fit_window(recipe, scene, window, noise, backend)
    data = merge(window, (; noise))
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

"""Fit sounding `i` of every trial (one per degree) and write its table and spectra."""
function scan_sounding(run, trials, i, directory)
    scene = first(trials).scenes[i]
    scene.status == :ready || error("frame $(scene.frame) footprint $(scene.footprint): $(scene.status)")
    window = only(only(scene.groups))
    id, pixel = window.window.id, window.pixel
    isempty(pixel) && error("this study requires native detector pixel numbers")
    folds = mod.(div.(pixel .- first(pixel), 8), 5) .+ 1

    mkdir(directory)
    open(joinpath(directory, "observation.toml"), "w") do io
        TOML.print(io, Dict("sounding_id"=>scene.sounding_id, "frame"=>scene.frame,
                            "footprint"=>scene.footprint, "window"=>id))
    end
    open(joinpath(directory, "degrees.tsv"), "w") do summary
        println(summary, "degree\tstatus\tchannels\tdof\treduced_chi2\tcv_folds_converged\tcv_rms_sigma\txco2_ppm\txco2_sigma_ppm\txh2o_ppm")
        for (; degree, recipe, scenes) in trials
            scene = scenes[i]
            window = only(only(scene.groups))
            fit = fit_window(recipe, scene, window, window.noise, run.backend)
            cv = predict_blocks(recipe, scene, window, fit, folds, run.backend)
            co2, water = (fit.columns["$id.$gas"] for gas in ("CO2", "H2O"))
            row = (degree, fit.status, count(fit.mask), fit.dof, fit.chi2, cv.successes, cv.rms,
                   1e6 * co2.dry_mole_fraction, 1e6 * co2.sigma, 1e6 * water.dry_mole_fraction)
            println(summary, join(row, '\t'))
            open(joinpath(directory, "degree_$degree.tsv"), "w") do spectra
                println(spectra, "pixel\twavelength_nm\tvalid\tfold\tradiance\tsigma\tmodel\tresidual\theld_out_model")
                for k in eachindex(pixel)
                    row = (pixel[k], fit.detector_nm[k], fit.mask[k], folds[k], window.y[k,1],
                           window.noise[k,1], fit.modeled[k], fit.residual[k], cv.prediction[k])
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
    trials = [prepare_degree(run, degree) for degree in DEGREES]
    mktempdir(dirname(abspath(directory))) do tmp
        for (i, scene) in pairs(first(trials).scenes)
            scan_sounding(run, trials, i, joinpath(tmp, "frame_$(scene.frame)_fp$(scene.footprint)"))
        end
        mv(tmp, directory)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: check_degree.jl SINGLE_BAND_RUN.toml NEW_DIRECTORY")
    check_degree(ARGS...)
end
