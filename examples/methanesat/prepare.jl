# Run in the reference checkout's Julia environment with HDF5 available on LOAD_PATH.
# Arguments are the msat-xgas-retrieval checkout, source scene, and destination HDF5.
using SHA
import HDF5

length(ARGS) == 3 || error("usage: prepare.jl REFERENCE_CHECKOUT SCENE_NETCDF OUTPUT_HDF5")
const REFERENCE = abspath(ARGS[1])
const EXPECTED_COMMIT = "9cff1241ef35e2d39e39595ab9b372e5f27d1aa4"
readchomp(`git -C $REFERENCE rev-parse HEAD`) == EXPECTED_COMMIT ||
    error("the validation fixture requires msat-xgas-retrieval at $EXPECTED_COMMIT")
include(joinpath(REFERENCE, "src", "xgas.jl"))

file_digest(path) = open(io -> bytes2hex(sha256(io)), path)

function extract_fixture(scene_path, destination)
    sc = read_scene(scene_path)
    @info "Computing reference spectroscopy" scene=basename(scene_path)
    opt = band_optics(sc)
    r = Retriever(sc, opt)
    # One central, valid pixel. The source uses one-based (across, along) order.
    ia, ja = cld.(size(sc.albedo), 2)
    isfinite(sc.albedo[ia, ja]) || error("source scene lacks center pixel")
    yfull = NCDataset(ds -> read_pixel(ds, ia, ja), scene_path, "r")
    y = yfull[r.chan]
    all(isfinite, y) || error("invalid source spectrum")
    ws = Workspace(r)
    fit = fit_pixel(r, ws, yfull, ia)
    W = r.Wmats[r.row_bin[ia]]
    incidence = inv(cosd(sc.sza))
    viewing = inv(cosd(sc.vza))
    factor = cosd(sc.sza) / π * 1e-7
    norm = median(opt.F0) * factor
    truth_vmr = Dict("CO2" => sc.co2, "CH4" => sc.ch4, "H2O" => opt.vmr_h2o)
    truth = true_state(r, truth_vmr)
    sigma = noise_sigma(r, y)
    model, K = forward!(ws, r, fit.x, r.row_bin[ia], incidence + viewing, factor)
    # Grouped optical depths preserve every original layer's p/T contribution.
    dry = [sum(opt.vcd_dry[layers]) for layers in r.groups]
    pressure = [dot(opt.p_full[layers], opt.vcd_dry[layers]) / dry[j]
                for (j, layers) in enumerate(r.groups)]

    HDF5.h5open(destination, "w") do file
        at = HDF5.attributes(file)
        at["reference_commit"] = EXPECTED_COMMIT
        at["scene"] = basename(scene_path)
        at["source_scene_sha256"] = file_digest(scene_path)
        at["source_isrf"] = basename(ISRF_PATH)
        at["source_isrf_sha256"] = file_digest(ISRF_PATH)
        at["source_solar_model_sha256"] = file_digest(SOLAR_MODEL_PATH)
        at["source_solar_transmission_sha256"] = file_digest(vSmartMOM.SolarModel.default_solar_transmission_path())
        at["simulation_config_sha256"] = file_digest(SIM_YAML)
        for name in ["msat_solar.jl", "msat_isrf.jl", "msat_noise.jl"]
            at[name * "_sha256"] = file_digest(joinpath(MSAT_AUX, name))
        end
        at["source_across_along_indices"] = [ia, ja]
        at["isrf_ground_pixel"] = sc.gp[ia]
        at["native_radiance_unit"] = "photons s^-1 cm^-2 nm^-1 sr^-1"
        at["radiance_normalizer"] = norm
        at["sza_deg"] = sc.sza
        at["vza_deg"] = sc.vza
        at["aod_1606nm"] = sc.attrib["aod_1606nm"]
        w = HDF5.create_group(HDF5.create_group(file, "windows"), "band1")
        w["wavelength_nm"] = Float64.(opt.λ_hr)
        w["detector_nm"] = r.wl
        w["solar"] = Float64.(opt.F0) .* (factor / norm)
        w["radiance"] = reshape(y ./ norm, :, 1)
        w["noise_sigma"] = reshape(sigma ./ norm, :, 1)
        HDF5.attributes(w)["incident_airmass"] = incidence
        HDF5.attributes(w)["viewing_airmass"] = viewing
        w["pressure_hpa"] = pressure
        w["dry_air_column"] = dry
        Wg = HDF5.create_group(w, "response")
        Wg["colptr"] = W.colptr
        Wg["rowval"] = rowvals(W)
        Wg["nzval"] = nonzeros(W)
        tau = HDF5.create_group(w, "optical_depth")
        prior = HDF5.create_group(w, "prior_vmr")
        reference = HDF5.create_group(file, "reference")
        reference["state_names"] = ["co2_strat","co2_ft","co2_bl","ch4_strat","ch4_ft","ch4_bl",
                                    "h2o_strat","h2o_ft","h2o_bl","poly0","poly1","poly2","poly3"]
        reference["state"] = fit.x
        reference["posterior_covariance"] = fit.S
        reference["averaging_kernel"] = fit.A
        reference["model_radiance"] = model ./ norm
        reference["jacobian"] = K ./ norm
        reference["true_gas_scales"] = truth
        reference["measurement_chi2"] = sum(abs2, (y .- model) ./ sigma)
        reference["dofs"] = tr(fit.A)
        reference["pixel_albedo_1606nm"] = sc.albedo[ia, ja]
        cols = HDF5.create_group(reference, "columns")
        for (ig, gas) in enumerate(GASES)
            ngroup = length(r.groups)
            tau[gas] = r.τgrp[:, ((ig - 1) * ngroup + 1):(ig * ngroup)]
            prior[gas] = [dot(r.vmr_prior[gas][ls], opt.vcd_dry[ls]) / dry[j]
                          for (j, ls) in enumerate(r.groups)]
            cg = HDF5.create_group(cols, gas)
            x, dx, v, dv = column(r, fit, ig)
            xsmooth, ak = smoothed_column(r, fit, truth, ig)
            cg["dry_mole_fraction"] = x
            cg["dry_mole_fraction_sigma"] = dx
            cg["vcd_molec_cm2"] = v
            cg["vcd_sigma_molec_cm2"] = dv
            cg["smoothed_truth"] = xsmooth
            cg["true_dry_mole_fraction"] = first(true_column(r, truth_vmr[gas]))
            cg["column_averaging_kernel"] = ak
        end
    end
    @info "Wrote reference fixture" destination ia ja channels=length(r.wl) reduced_chi2=fit.χ2r
end

let destination = abspath(ARGS[3])
    mktempdir(dirname(destination)) do dir
        staged = joinpath(dir, "fixture.h5")
        extract_fixture(ARGS[2], staged)
        mv(staged, destination; force=true)
    end
end
