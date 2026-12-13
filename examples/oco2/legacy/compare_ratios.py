"""Compare native OCO-2 ratio products with the full orbit 58704a B11.2 L2IDP."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # examples/imapdoas_product.py
from imapdoas_product import Product  # noqa: E402


@dataclass(frozen=True)
class Band:
    name: str
    channel: int
    first: int
    last: int
    inflated_sigma: float

    @property
    def window(self):
        return f"{self.name}_co2_band"

    @property
    def pixels(self):
        return np.arange(self.first, self.last + 1)

    def field(self, name):
        return f"{name}_co2_{self.name}_band"


BANDS = Band("weak", 1, 210, 454, 2.45e21), Band("strong", 2, 100, 382, 1.25e21)
GASES = "co2", "h2o"
RATIOS = {"co2": "co2_weak_strong", "h2o": "h2o_weak_strong", "o2": "oxygen_771"}
SOUNDING = "SoundingGeometry/"
IDP_FILL = -999999.0
COLUMN_UNIT = "Molecules Meter^{-2}"
CM2_TO_M2 = 1e4


def string(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def positive(values):
    return np.isfinite(values) & (values > 0)


def screened(values):
    return np.where(positive(values), values, np.nan)


def idp(group, field):
    return group[f"{field}_idp"][:]


def cloud_class(weak, strong, f771, co2, h2o, o2):
    """Apply the archived rules to raw IDP fields, including numeric fills."""
    dc, dh = np.abs(co2 - 1), np.abs(h2o - 1)
    return np.select(
        [(f771 == 1) | (weak == 1) | (strong == 1), f771 == 2, o2 < .9,
         (dc > .02) | (dh > .5), (dc > .01) | (dh > .2), (dc < .01) & (dh < .2)],
        [-1, -2, 0, 1, 2, 3], default=-2,
    )


def native_cloud_class(co2, h2o, o2):
    if o2 < .9:
        return 0
    if not (.98 <= co2 <= 1.02 and .5 <= h2o <= 1.5):
        return 1
    if not (.99 <= co2 <= 1.01 and .8 <= h2o <= 1.2):
        return 2
    return 3 if .99 < co2 < 1.01 and .8 < h2o < 1.2 else -2


def verify_quotient(value, uncertainty, numerator, denominator, sigma_num, sigma_den, label):
    check(np.isfinite(numerator) and numerator >= 0 and np.isfinite(denominator) and denominator > 0,
          f"Invalid ratio operand for {label}")
    quotient = numerator / denominator
    sigma = np.hypot(sigma_num, quotient * sigma_den) / denominator
    check(np.isclose(value, quotient, rtol=2e-6, atol=0), f"Invalid physical ratio for {label}")
    check(np.isclose(uncertainty, sigma, rtol=2e-6, atol=0), f"Invalid ratio uncertainty for {label}")


def archive_reference(l1b, reference):
    check(int(reference["Metadata/StartOrbitNumber"][0]) == 58704 and
          string(reference["Metadata/CollectionLabel"][0]) == "Ops_B11213_r02" and
          string(reference["Metadata/BuildId"][0]) == "B11.2.05", "Expected the orbit 58704a B11.2.05 IDP granule")
    official = reference["DOASCO2"]
    cloud = reference["DOASCloudScreen"]
    sif = reference["DOASFluorescence"]
    ids = reference[SOUNDING + "sounding_id"][:]
    check(ids.shape == (6702, 8) and ids.size == np.unique(ids).size and
          np.array_equal(ids, l1b[SOUNDING + "sounding_id"][:]),
          "Full L1B and L2IDP must have the same unique sounding IDs in frame/footprint order")
    flags = reference[SOUNDING + "sounding_qual_flag"][:]
    check(np.array_equal(flags, l1b[SOUNDING + "sounding_qual_flag"][:]), "L1B/IDP sounding quality differs")
    data = {"instrument_sounding_flag": flags, "idp_cloud_flag": idp(cloud, "cloud_flag")}
    for band in BANDS:
        data[f"idp_{band.name}_flag"] = idp(official, f"co2_{band.name}_band_processing_flag")
        for key, name in (("column", ""), ("reference_column", "_apriori"), ("column_sigma", "_uncert")):
            field = official[f"co2_column_{band.name}_band{name}_idp"]
            check(string(field.attrs["Units"][0]) == COLUMN_UNIT, f"Unexpected units for {field.name}")
            data[f"idp_{band.name}_co2_{key}_m2"] = screened(field[:])
    dry = official["dry_air_column_apriori_idp"]
    check(string(dry.attrs["Units"][0]) == COLUMN_UNIT, "Unexpected dry air units")
    data["idp_dry_air_column_m2"] = screened(dry[:])
    data["instrument_all_footprints_clean"] = np.logical_and.reduce([
        l1b[f"FootprintGeometry/footprint_{band}_qual_flag"][:] == 0 for band in ("o2", "weak_co2", "strong_co2")
    ])
    for key in ("land_fraction", "latitude", "longitude"):
        data[key] = reference[SOUNDING + f"sounding_{key}"][:]
    for key in ("land_water_indicator", "solar_zenith", "zenith"):
        data[key] = reference[SOUNDING + f"sounding_{key}"][:]
    f771 = idp(sif, "fluorescence_771nm_processing_flag")
    data["idp_771_flag"] = f771
    data["idp_757_flag"] = idp(sif, "fluorescence_757nm_processing_flag")
    data["idp_fluorescence_quality_flag"] = idp(sif, "fluorescence_qual_flag")
    co2, h2o, o2 = (idp(cloud, f"{gas}_ratio") for gas in (*GASES, "o2"))
    for gas, values in zip((*GASES, "o2"), (co2, h2o, o2)):
        data[f"idp_{gas}_ratio"] = screened(values)
    data["idp_h2o_ratio_sigma"] = screened(idp(cloud, "h2o_ratio_uncert"))
    weak_flag, strong_flag = (data[f"idp_{band.name}_flag"] for band in BANDS)
    data["historical_cloud_flag_on_idp"] = cloud_class(weak_flag, strong_flag, f771, co2, h2o, o2)
    data["idp_co2_ratio_from_columns"] = data["idp_weak_co2_column_m2"].astype(float) / data["idp_strong_co2_column_m2"]
    delta = np.abs(data["idp_co2_ratio_from_columns"] - data["idp_co2_ratio"])
    both = (weak_flag == 0) & (strong_flag == 0)
    print(f"Official sounding IDs {ids.size:,}; both band flags 0 {np.count_nonzero(both):,}")
    print(f"Official quality clean {np.count_nonzero(flags == 0):,}; all footprint flags zero "
          f"{np.count_nonzero(data['instrument_all_footprints_clean']):,}")
    print(f"Historical rules reproduce {(data['historical_cloud_flag_on_idp'] == data['idp_cloud_flag']).sum():,} cloud flags")
    print(f"Official stored vs recomputed CO2 ratio: {np.isfinite(delta).sum():,} pairs, "
          f"median/max absolute difference {np.nanmedian(delta):.6g}/{np.nanmax(delta):.6g}")
    for gas in GASES:
        present = np.isfinite(data[f"idp_{gas}_ratio"])
        print(f"Official positive {gas.upper()} ratios {present.sum():,}, outside joint success {(present & ~both).sum():,}")
    h2o_sigma = np.isfinite(data["idp_h2o_ratio_sigma"])
    print(f"Positive H2O sigmas {h2o_sigma.sum():,}; positive H2O ratio without sigma "
          f"{(np.isfinite(data['idp_h2o_ratio']) & ~h2o_sigma).sum():,}")
    return ids, data


def archive_band(l1b, reference, band, flags):
    """Verify the archive's detector order against the retained measurements."""
    sl = slice(band.first - 1, band.last)
    l1b_obs = l1b[f"SoundingMeasurements/radiance_{band.name}_co2"][:, :, sl]
    flags_per_detector = l1b["InstrumentHeader/bad_sample_list"][band.channel, :, sl]
    bad = flags_per_detector != 0
    coeff = l1b["InstrumentHeader/dispersion_coef_samp"][band.channel, :, :]
    nominal_wavelength = np.array([1e3 * np.polynomial.polynomial.polyval(band.pixels, c) for c in coeff])
    group = reference["DOASCO2"]
    measured, modeled, noise, wave = (idp(group, band.field(key)) for key in (
        "measured_radiance", "modeled_radiance", "measured_radiance_uncert", "wavenumber"
    ))
    check(measured.shape == l1b_obs.shape, f"Unexpected official {band.name} band spectrum shape")
    has_measurement = np.isfinite(measured) & (measured != IDP_FILL)
    check(np.array_equal(measured[has_measurement], l1b_obs[has_measurement]),
          f"Archived {band.name} band detector order differs from L1B")
    present = has_measurement & np.isfinite(modeled) & (modeled != IDP_FILL) & positive(noise) & positive(wave)
    downweighted = noise == np.float32(band.inflated_sigma)
    check(not np.any(present & (downweighted != bad)), f"Archived {band.name} sample flags disagree with L1B")
    nominal = present & ~downweighted
    count = np.count_nonzero(present, axis=-1)
    chi2 = screened(idp(group, band.field("residual_reduced_chi2")))
    print(f"{band.name.capitalize()} detectors {band.first}–{band.last}: {has_measurement.sum():,} exact L1B samples "
          f"({(has_measurement & (measured < 0)).sum():,} signed negatives), "
          f"{(present & downweighted).sum():,} archived downweights, "
          f"spectral rows by processing flag {dict(Counter(flags[count > 0]).most_common())}")
    return {"l1b": l1b_obs, "detector_flag": flags_per_detector, "wave": nominal_wavelength, "wavenumber": wave,
            "measured": measured, "modeled": modeled, "noise": noise, "present": present, "nominal": nominal, "chi2": chi2}


def native_scalar(fit, field):
    return float(fit[field]) if field in fit else np.nan


COLUMN_FIELDS = ("vertical_column", "reference_vertical_column", "vertical_column_sigma", "dry_air_column",
                 "dry_mole_fraction")


def column_product(fit, name):
    """The fit's column product `name` (`<group>__column_<field>` along `<group>__column_products`), or None."""
    names = list(fit.static("column_products")) if "column_products" in fit else []
    if name not in names:
        return None
    k = names.index(name)
    return {field: float(fit[f"column_{field}"][k]) for field in COLUMN_FIELDS}


def detector_mask_hash(fit):
    if fit is None:
        return ""
    pixels = fit.pixels("detector_pixel").astype("<i4")
    mask = fit.pixels("mask").astype(np.uint8)
    return sha256(pixels.tobytes() + mask.tobytes()).hexdigest()


def rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if values.size else np.nan


def score_band(fit, band, archive, frame, fp, row):
    key = band.name
    idx = (frame, fp)
    official_used = archive["present"][idx]
    nominal = archive["nominal"][idx]
    row.update({f"idp_{key}_samples": int(official_used.sum()),
                f"idp_{key}_nominal_samples": int(nominal.sum()),
                f"idp_{key}_reported_chi2": archive["chi2"][idx]})
    if fit is None:
        row.update({f"native_{key}_status": "no_fit", f"native_{key}_samples": 0,
                    f"{key}_common_samples": 0, f"{key}_native_only_samples": 0,
                    f"{key}_idp_only_samples": int(nominal.sum()), f"{key}_common_fit_samples": 0,
                    f"{key}_native_only_fit_samples": 0, f"{key}_idp_only_fit_samples": int(official_used.sum())})
        return None
    pixels = fit.pixels("detector_pixel").astype(int)
    wave = fit.pixels("detector_nm")
    scale = fit.window("radiance_scale_photons", band.window)
    measured, modeled, noise = (scale * fit.pixels(field).astype(float) for field in ("radiance", "modeled", "noise_sigma"))
    used = fit.pixels("mask").astype(bool)
    offset = pixels - band.first
    in_idp = (offset >= 0) & (offset < len(nominal))
    i = np.flatnonzero(in_idp)
    j = offset[i]
    check(np.all(np.diff(pixels) > 0), f"Unsorted native {key} detector map")
    wave_tolerance = max(1e-5, np.finfo(wave.dtype).eps * np.max(wave))
    check(np.allclose(wave[i], archive["wave"][fp, j], atol=wave_tolerance, rtol=0),
          f"Native {key} wavelength map differs from L1B")
    check(np.allclose(measured[i], archive["l1b"][idx][j], atol=0, rtol=2e-6, equal_nan=True),
          f"Native {key} measured radiance differs from L1B")
    if "detector_flag" in fit:
        check(np.array_equal(fit.pixels("detector_flag")[i], archive["detector_flag"][fp, j]),
              f"Native {key} detector quality mask differs from L1B")
    fit_valid = used & positive(noise) & np.isfinite(measured) & np.isfinite(modeled)
    common = fit_valid[i] & nominal[j]
    common_fit = fit_valid[i] & official_used[j]
    status = fit.status
    row.update({f"native_{key}_status": status, f"native_{key}_samples": int(fit_valid.sum()),
                f"{key}_common_samples": int(common.sum()),
                f"{key}_native_only_samples": int(fit_valid.sum() - common.sum()),
                f"{key}_idp_only_samples": int(nominal.sum() - common.sum()),
                f"{key}_common_fit_samples": int(common_fit.sum()),
                f"{key}_native_only_fit_samples": int(fit_valid.sum() - common_fit.sum()),
                f"{key}_idp_only_fit_samples": int(official_used.sum() - common_fit.sum()),
                f"native_{key}_reported_chi2": native_scalar(fit, "chi2"),
                f"native_{key}_reported_chi2_nminus1": native_scalar(fit, "chi2_nminus1")})
    i, j = i[common], j[common]
    measurement, idp_model, idp_noise = (archive[item][idx][j].astype(float) for item in ("measured", "modeled", "noise"))
    our_residual, idp_residual = measurement - modeled[i], measurement - idp_model
    idp_wavelength = 1e7 / archive["wavenumber"][idx][j].astype(float)
    for source, residual in (("native", our_residual), ("idp", idp_residual)):
        row[f"{source}_{key}_common_rms_photons"] = rms(residual)
        row[f"{source}_{key}_common_rms_sigma"] = rms(residual / idp_noise)
        row[f"{source}_{key}_common_chi2_per_sample"] = row[f"{source}_{key}_common_rms_sigma"] ** 2
        row[f"{source}_{key}_common_mean_residual_sigma"] = (residual / idp_noise).mean() if residual.size else np.nan
    row[f"{key}_noise_rel_delta_rms"] = rms(noise[i] / idp_noise - 1)
    row[f"{key}_idp_wavelength_delta_rms_pm"] = rms(1e3 * (idp_wavelength - wave[i]))
    for gas in GASES:
        column = column_product(fit, f"{band.window}.{gas.upper()}")
        if column is not None:
            for field in ("vertical_column", "reference_vertical_column", "vertical_column_sigma", "dry_air_column"):
                row[f"native_{key}_{gas}_{field}_m2"] = CM2_TO_M2 * column[field]
            row[f"native_{key}_{gas}_ppm"] = 1e6 * column["dry_mole_fraction"]
    return {"pixel": pixels[i], "wave": wave[i], "idp_wavelength_nm": idp_wavelength,
            "measured": measurement, "native": modeled[i],
            "idp": idp_model, "noise": idp_noise, "native_noise": noise[i]}


def cloud_category(result, index):
    """The IDP cloud category of a stored cloud class (`idp_category_values`)."""
    return int(result.dataset["cloud_screen__category"].idp_category_values[result["cloud_screen__category"][index]])


def score_native(result, ids, data, archive, sounding_id=None):
    """Score the rows of a columnar product (`Product`), or the row of `sounding_id`."""
    seen = set()
    all_ids = result["sounding_id"]
    indices = range(len(result)) if sounding_id is None else np.flatnonzero(all_ids == sounding_id)
    for index in indices:
        frame, fp = (int(result[name][index]) - 1 for name in ("frame", "footprint"))
        sid = int(all_ids[index])
        check(0 <= frame < ids.shape[0] and 0 <= fp < ids.shape[1] and ids[frame, fp] == sid and sid not in seen,
              f"Unknown or repeated native sounding ID {sid}")
        seen.add(sid)
        row = {"sounding_id": sid, "frame": frame + 1, "footprint": fp + 1,
               "native_sounding_status": result.label("status", index),
               "native_sounding_quality_flag": int(result["quality_flag"][index])}
        row.update({k: a[frame, fp].item() for k, a in data.items()})
        check(row["native_sounding_quality_flag"] == row["instrument_sounding_flag"],
              f"Native sounding quality differs from the archived L1B for {sid}")
        spectra = {}
        for band in BANDS:
            fit = result.fit(index, band.window)
            row[f"{band.name}_detector_mask_sha256"] = detector_mask_hash(fit)
            spectra[band.name] = score_band(fit, band, archive[band.name], frame, fp, row)
        for gas, ratio in RATIOS.items():
            prefix = f"column_ratios__{ratio}__"
            if prefix + "status" in result and result.label(prefix + "status", index) is not None:
                for field in ("value", "sigma", "status", "numerator_status", "denominator_status",
                              "numerator_column", "denominator_column"):
                    name = f"native_{gas}_ratio_{field}"
                    if field.endswith("_column"):
                        row[f"{name}_m2"] = CM2_TO_M2 * float(result[prefix + field][index])
                    elif "status" in field:
                        row[name] = result.label(prefix + field, index)
                    else:
                        row[name] = float(result[prefix + field][index])
                value = row[f"native_{gas}_ratio_value"]
                check(np.isfinite(value) == (row[f"native_{gas}_ratio_status"] == "ok"),
                      f"Inconsistent ratio value and status for {sid} and {gas}")
                if np.isfinite(value) and gas in GASES:
                    weak, strong = (row[f"native_{band.name}_{gas}_vertical_column_m2"] for band in BANDS)
                    sig_w, sig_s = (row[f"native_{band.name}_{gas}_vertical_column_sigma_m2"] for band in BANDS)
                    check(all(
                        row[f"native_{band.name}_status"] == "converged" for band in BANDS
                    ), f"Ratio {gas} with unavailable band result for {sid}")
                    check(row[f"native_{gas}_ratio_numerator_column_m2"] == weak and
                          row[f"native_{gas}_ratio_denominator_column_m2"] == strong,
                          f"Ratio {gas} operands differ from stored fit columns for {sid}")
                    verify_quotient(value, row[f"native_{gas}_ratio_sigma"], weak, strong, sig_w, sig_s, f"{sid} {gas}")
            else:
                row[f"native_{gas}_ratio_status"] = "no_product"
        o2_fit = result.fit(index, "fluorescence_771nm")
        row["native_771_status"] = o2_fit.status if o2_fit is not None else "no_fit"
        sif_fit = result.fit(index, "fluorescence_757nm")
        row["native_757_status"] = sif_fit.status if sif_fit is not None else "no_fit"
        row["771_detector_mask_sha256"] = detector_mask_hash(o2_fit)
        row["757_detector_mask_sha256"] = detector_mask_hash(sif_fit)
        if np.isfinite(row.get("native_o2_ratio_value", np.nan)):
            col = column_product(o2_fit, "fluorescence_771nm.O2")
            reference = col["reference_vertical_column"]
            retrieved = col["vertical_column"]
            check(row["native_771_status"] == "converged", f"O₂ ratio with unavailable 771 fit for {sid}")
            check(row["native_o2_ratio_numerator_column_m2"] == CM2_TO_M2 * retrieved and
                  row["native_o2_ratio_denominator_column_m2"] == CM2_TO_M2 * reference,
                  f"O₂ ratio operands differ from stored fit columns for {sid}")
            verify_quotient(row["native_o2_ratio_value"], row["native_o2_ratio_sigma"],
                            retrieved, reference, col["vertical_column_sigma"], 0, f"{sid} O₂")
        screen = result.label("cloud_screen__status", index) if "cloud_screen__status" in result else None
        row["native_cloud_status"] = screen if screen is not None else "no_product"
        row["native_cloud_flag"] = cloud_category(result, index) if screen is not None else -127
        if screen is not None and row["native_sounding_status"] != "ready":
            expected = (-2,) if row["native_sounding_status"] == "solar_zenith_limit" else (-2, -127)
            check(row["native_cloud_flag"] in expected, f"Scene exclusion lost its cloud status for {sid}")
        if screen is not None and all(row[f"native_{gas}_ratio_status"] == "ok" for gas in RATIOS):
            co2, h2o, o2 = (row[f"native_{gas}_ratio_value"] for gas in RATIOS)
            check(row["native_cloud_flag"] == native_cloud_class(co2, h2o, o2),
                  f"Native cloud category disagrees with historical thresholds for {sid}")
        yield row, spectra


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def file_digest(path):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def science_settings(result):
    attrs = result.attrs
    keys = ("l1b_sha256", "met_sha256", "recipe_sha256", "solar_file_sha256", "solar_source",
            "radiative_transfer", "native_fixed_inputs_toml", "precision", "backend")
    keys = (*keys, *(k for k in attrs if k.startswith("spectroscopy_") and k.endswith("_sha256")))
    info = {key: string(attrs[key]) for key in keys}
    text = string(attrs["oco_settings_toml"])
    info["oco_settings_without_selection"] = "\n".join(
        line for line in text.splitlines() if not line.startswith(("frames =", "footprints ="))
    )
    return info


def read_cached_rows(directory, identities, native):
    manifest = json.loads((directory / "comparison_manifest.json").read_text())
    check(manifest["inputs"] == identities and not manifest["reruns"], "Cached score is from a different baseline")
    check(manifest["baseline_science"] == science_settings(native), "Cached baseline science inputs differ")
    path = directory / "soundings.csv"
    check(file_digest(path) == manifest["soundings_sha256"], "Cached per-sounding data changed since validation")

    def parse_value(key, value):
        if key.endswith(("_status", "_sha256")):
            return value
        if value in ("True", "False"):
            return value == "True"
        try:
            return int(value)
        except ValueError:
            return float(value)

    with path.open() as handle:
        rows = [{k: parse_value(k, v) for k, v in row.items() if v} for row in csv.DictReader(handle)]
    check(np.array_equal(native["sounding_id"], [row["sounding_id"] for row in rows]),
          "Cached scoring data and native product rows differ")
    return rows


def overlay_rows(rows, native, reruns, ids, data, archive):
    positions = {row["sounding_id"]: i for i, row in enumerate(rows)}
    replacements, provenance = {}, []
    settings = science_settings(native)
    bands = "757", "771", "weak", "strong"
    stalled = {row["sounding_id"] for row in rows if any(row[f"native_{b}_status"] == "no_descent" for b in bands)}
    for result in reruns:
        check(science_settings(result) == settings, f"Rerun uses different measurement, recipe or settings: {result.path}")
        counts = Counter()
        for row, _ in score_native(result, ids, data, archive):
            sid = row["sounding_id"]
            check(sid in positions and sid not in replacements, f"Unknown or repeated rerun sounding {sid}")
            old = rows[positions[sid]]
            check(old["native_sounding_status"] == row["native_sounding_status"] == "ready" and
                  sid in stalled and
                  all(row[f"native_{b}_status"] != "no_fit" and
                      row[f"{b}_detector_mask_sha256"] == old[f"{b}_detector_mask_sha256"] and
                      (old[f"native_{b}_status"] != "converged" or row[f"native_{b}_status"] == "converged") for b in bands) and
                  all(row[f"native_{gas}_ratio_status"] != "no_product" for gas in RATIOS) and
                  row["native_cloud_status"] != "no_product", f"Incomplete, ineligible or changed-mask rerun for {sid}")
            row["rerun_source"] = str(result.path.resolve())
            rows[positions[sid]] = row
            replacements[sid] = result
            counts[row["footprint"]] += 1
        source = file_identity(result.path)
        source["soundings_by_footprint"] = dict(counts)
        selector = result.path.with_suffix(".toml")
        if selector.is_file():
            source["selector"] = {**file_identity(selector), "sha256": file_digest(selector)}
        provenance.append(source)
    check(not reruns or set(replacements) == stalled,
          f"Reruns cover {len(replacements)} of {len(stalled)} baseline soundings with a stalled fit")
    return replacements, provenance


def summarize(rows):
    def array(key):
        return np.array([row.get(key, np.nan) for row in rows])

    flags = array("idp_cloud_flag")
    yield {"group": "all", "metric": "attempted_soundings", "n": len(rows)}
    count = sum("rerun_source" in row for row in rows)
    if count:
        yield {"group": "all", "metric": "reprocessed_soundings", "n": count}
        yield {"group": "all", "metric": "original_soundings", "n": len(rows) - count}
    native_scene = array("native_sounding_status")
    for status, count in sorted(Counter(native_scene).items()):
        yield {"group": "preparation", "metric": f"native_scene_{status}", "n": count}
    for band in BANDS:
        names = array(f"native_{band.name}_status")
        for name, count in sorted(Counter(names).items()):
            yield {"group": band.name, "metric": f"native_fit_{name}", "n": count}
        archive_flags = array(f"idp_{band.name}_flag")
        for flag, count in sorted(Counter(archive_flags).items()):
            yield {"group": band.name, "metric": f"idp_processing_flag_{flag}", "n": count}
        for (flag, status), count in sorted(Counter(zip(archive_flags, names)).items()):
            yield {"group": band.name, "metric": f"idp_{flag}_native_{status}", "n": count}
    for flag, count in sorted(Counter(flags).items()):
        yield {"group": "all", "metric": f"idp_cloud_flag_{flag}", "n": count}
    for gas in RATIOS:
        for status, count in sorted(Counter(array(f"native_{gas}_ratio_status")).items()):
            yield {"group": gas, "metric": f"native_ratio_status_{status}", "n": count}
    native_cloud = array("native_cloud_flag")
    for status, count in sorted(Counter(array("native_cloud_status")).items()):
        yield {"group": "all", "metric": f"native_cloud_status_{status}", "n": count}
    for (official, native), count in sorted(Counter(zip(flags, native_cloud)).items()):
        yield {"group": "cloud_confusion", "metric": f"idp_{official}_native_{native}", "n": count}
    for (status, category), count in sorted(Counter(zip(native_scene, native_cloud)).items()):
        yield {"group": "scene_cloud", "metric": f"native_{status}_category_{category}", "n": count}

    def statistics(group, metric, values, eligible):
        sample = values[eligible & np.isfinite(values)]
        if sample.size:
            return {"group": group, "metric": metric, "n": sample.size, "mean": sample.mean(),
                    "median": np.median(sample), "p95": np.quantile(sample, .95),
                    "absolute_p95": np.quantile(np.abs(sample), .95)}
        return {"group": group, "metric": metric, "n": 0}

    native_o2, idp_o2 = array("native_o2_ratio_value"), array("idp_o2_ratio")
    o2_paired = (array("idp_771_flag") == 0) & (array("native_771_status") == "converged")
    footprints = array("footprint")
    for footprint in sorted(set(footprints)):
        paired = o2_paired & (footprints == footprint)
        for group, cohort in ((f"footprint_{footprint}", paired),
                              (f"idp_clear_footprint_{footprint}", paired & (flags >= 2))):
            yield statistics(group, "o2_ratio_bias", native_o2 - idp_o2, cohort)

    surfaces = array("land_water_indicator")
    for group, subset in (("land", surfaces == 0), ("water", surfaces == 1), ("mixed", surfaces == 3),
                          ("other_surface", ~np.isin(surfaces, (0, 1, 3)))):
        if not np.any(subset):
            continue
        yield {"group": group, "metric": "attempted_soundings", "n": int(subset.sum())}
        for source, categories in (("native", native_cloud), ("idp", flags)):
            for category, count in sorted(Counter(categories[subset]).items()):
                yield {"group": group, "metric": f"{source}_cloud_flag_{category}", "n": count}
        cloud_pair = subset & (flags >= 0) & (native_cloud >= 0)
        yield statistics(group, "exact_cloud_agreement_valid_categories", (flags == native_cloud).astype(float), cloud_pair)
        yield statistics(group, "clear_or_cloudy_agreement_valid_categories",
                         ((flags >= 2) == (native_cloud >= 2)).astype(float), cloud_pair)

    clean = (array("instrument_sounding_flag") == 0) & array("instrument_all_footprints_clean").astype(bool)
    for group, subset in (("all", np.ones(len(rows), bool)), ("instrument_clean", clean),
                          ("idp_probably_or_very_clear", flags >= 2), ("idp_very_clear", flags == 3)):
        both_bands = subset.copy()
        for band in BANDS:
            key = band.name
            paired = subset & (array(f"idp_{key}_flag") == 0) & (array(f"native_{key}_status") == "converged")
            both_bands &= paired
            spectral = paired & (array(f"{key}_common_samples") > 0)
            for source in ("native", "idp"):
                for metric in ("common_rms_photons", "common_rms_sigma", "common_chi2_per_sample", "reported_chi2",
                               "common_mean_residual_sigma"):
                    name = f"{source}_{key}_{metric}"
                    yield statistics(group, name, array(name), spectral)
            for coverage in ("common_samples", "native_only_samples", "idp_only_samples", "noise_rel_delta_rms",
                             "idp_wavelength_delta_rms_pm", "common_fit_samples", "native_only_fit_samples",
                             "idp_only_fit_samples"):
                name = f"{key}_{coverage}"
                yield statistics(group, name, array(name), spectral)
            idp_dry = array("idp_dry_air_column_m2")
            native_dry = array(f"native_{key}_co2_dry_air_column_m2")
            native_co2, idp_co2 = array(f"native_{key}_co2_vertical_column_m2"), array(f"idp_{key}_co2_column_m2")
            native_prior_ppm = 1e6 * array(f"native_{key}_co2_reference_vertical_column_m2") / native_dry
            idp_prior_ppm = 1e6 * array(f"idp_{key}_co2_reference_column_m2") / idp_dry
            delta = native_co2 - idp_co2
            physical_pair = paired & np.isfinite(native_co2) & np.isfinite(idp_co2)
            yield statistics(group, f"{key}_co2_bias_molecules_m2", delta, physical_pair)
            yield statistics(group, f"{key}_co2_bias_ppm_using_idp_dry", 1e6 * delta / idp_dry, physical_pair)
            yield statistics(group, f"{key}_co2_bias_ppm_using_each_dry", 1e6 * (native_co2 / native_dry - idp_co2 / idp_dry), physical_pair)
            yield statistics(group, f"{key}_co2_native_dry_normalization_effect_ppm", 1e6 * native_co2 * (1 / idp_dry - 1 / native_dry), physical_pair)
            yield statistics(group, f"{key}_co2_reference_ppm_bias", native_prior_ppm - idp_prior_ppm, physical_pair)
            dry_delta = native_dry / idp_dry - 1
            yield statistics(group, f"{key}_dry_air_relative_bias", dry_delta, paired)
        for gas in GASES:
            native, official = array(f"native_{gas}_ratio_value"), array(f"idp_{gas}_ratio")
            paired = both_bands & np.isfinite(native) & np.isfinite(official)
            yield statistics(group, f"native_{gas}_ratio", native, paired)
            yield statistics(group, f"idp_{gas}_ratio", official, paired)
            yield statistics(group, f"{gas}_ratio_bias", native - official, paired)
            yield statistics(group, f"native_{gas}_ratio_sigma", array(f"native_{gas}_ratio_sigma"), paired)
            if gas == "h2o":
                yield statistics(group, "idp_h2o_ratio_sigma", array("idp_h2o_ratio_sigma"), paired)
        paired = subset & o2_paired
        yield statistics(group, "native_o2_ratio", native_o2, paired & np.isfinite(idp_o2))
        yield statistics(group, "idp_o2_ratio", idp_o2, paired & np.isfinite(native_o2))
        yield statistics(group, "o2_ratio_bias", native_o2 - idp_o2, paired)
        cloud_pair = subset & (flags >= 0) & (native_cloud >= 0)
        yield statistics(group, "exact_cloud_agreement_valid_categories", (flags == native_cloud).astype(float), cloud_pair)
        yield statistics(group, "clear_or_cloudy_agreement_valid_categories",
                         ((flags >= 2) == (native_cloud >= 2)).astype(float), cloud_pair)


def plot_example(sounding, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row, spectra = sounding
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex="col", gridspec_kw={"height_ratios": [1.5, 1]})
    for col, band in enumerate(BANDS):
        series = spectra[band.name]
        top, bottom = axes[:, col]
        # Reinsert masked detectors so gaps are visible instead of joined by a line.
        all_pixels = np.arange(series["pixel"][0], series["pixel"][-1] + 1)
        wave = np.interp(all_pixels, series["pixel"], series["wave"])
        mask = np.isin(all_pixels, series["pixel"])

        def padded(values):
            out = np.full(len(wave), np.nan)
            out[mask] = values
            return out

        top.plot(wave, padded(series["measured"] / 1e18), color="0.22", label="Measured", lw=1.5)
        for source, label, color, line in (("native", "Julia", "#0072b2", "-"), ("idp", "B11.2 IDP", "#d55e00", "--")):
            top.plot(wave, padded(series[source] / 1e18), color=color, lw=.95, ls=line, label=label)
            bottom.plot(wave, padded((series["measured"] - series[source]) / series["noise"]), color=color, lw=.95, ls=line)
        bottom.axhspan(-1, 1, color="0.9", zorder=0, label="±1 IDP σ")
        bottom.axhline(0, color="0.3", lw=.6, zorder=1)
        top.set_title(f"{band.name.capitalize()} CO₂ band · {mask.sum()} common detectors", loc="left")
        bottom.set_xlabel("L1B detector wavelength (nm)")
        for axis in (top, bottom):
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel(r"Radiance ($10^{18}$ photons s$^{-1}$ m$^{-2}$ sr$^{-1}$ µm$^{-1}$)")
    axes[1, 0].set_ylabel("Residual / IDP noise σ")
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=9)
    axes[1, 0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(f"OCO-2 orbit 58704a · sounding {row['sounding_id']} · footprint {row['footprint']}", x=.08, ha="left")
    fig.tight_layout()
    fig.savefig(output / "representative_fits.png", dpi=190, bbox_inches="tight")
    fig.savefig(output / "representative_fits.pdf", bbox_inches="tight")
    plt.close(fig)
    sample_rows = []
    for band in BANDS:
        series = spectra[band.name]
        for values in zip(*series.values()):
            sample_rows.append({"sounding_id": row["sounding_id"], "band": band.name, **dict(zip(series, values))})
    write_csv(output / "representative_spectra.csv", sample_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("l1b", type=Path)
    parser.add_argument("idp", type=Path)
    parser.add_argument("output", type=Path, help="new directory for comparison tables and the representative fit")
    parser.add_argument("--result", type=Path, help="optional native four-window columnar product (CDF-5)")
    parser.add_argument("--overlay", action="append", default=[], type=Path, help="rerun product with complete records for stalled soundings")
    parser.add_argument("--baseline-comparison", type=Path, help="reuse a validated baseline comparison directory with --overlay")
    parser.add_argument("--sounding", type=int, help="select a specific both-band success for plotting")
    args = parser.parse_args()
    if args.result is None and (args.sounding is not None or args.overlay or args.baseline_comparison):
        parser.error("--sounding, --overlay and --baseline-comparison require --result")
    if args.baseline_comparison and not args.overlay:
        parser.error("--baseline-comparison requires --overlay")
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")
    with h5py.File(args.l1b) as l1b, h5py.File(args.idp) as reference:
        ids, data = archive_reference(l1b, reference)
        archive = {band.name: archive_band(l1b, reference, band, data[f"idp_{band.name}_flag"]) for band in BANDS}
        if args.result is None:
            rows = [{"sounding_id": int(ids[i, j]), "frame": i + 1, "footprint": j + 1,
                     **{k: a[i, j].item() for k, a in data.items()}} for i, j in np.ndindex(ids.shape)]
            args.output.mkdir(parents=True, exist_ok=False)
            write_csv(args.output / "idp_soundings.csv", rows)
            return
        paths = {"l1b": args.l1b, "idp": args.idp, "baseline": args.result}
        identities = {label: file_identity(path) for label, path in paths.items()}
        with ExitStack() as open_files:
            native = open_files.enter_context(Product(args.result))
            if args.baseline_comparison is None:
                rows = []
                for row, _ in score_native(native, ids, data, archive):
                    rows.append(row)
                    if len(rows) % 10_000 == 0:
                        print(f"Scored {len(rows):,} baseline soundings", flush=True)
            else:
                rows = read_cached_rows(args.baseline_comparison, identities, native)
            check(bool(rows), "No soundings in the native result")
            check(np.array_equal(native["sounding_id"], [row["sounding_id"] for row in rows]),
                  "Native product rows and per-sounding records differ")
            reruns = [open_files.enter_context(Product(path)) for path in args.overlay]
            replacements, provenance = overlay_rows(rows, native, reruns, ids, data, archive)
            manifest = {"inputs": identities, "baseline_science": science_settings(native), "reruns": provenance,
                        "attempted_soundings": len(rows), "replaced_soundings": len(replacements)}

            eligible = []
            chosen_id = None
            for row in rows:
                both = all(row[f"native_{band.name}_status"] == "converged" and row[f"idp_{band.name}_flag"] == 0
                           and row[f"{band.name}_common_samples"] > 0 for band in BANDS)
                if not both:
                    continue
                if row["sounding_id"] == args.sounding:
                    chosen_id = args.sounding
                if args.sounding is None:
                    eligible.append(row)
            check(args.sounding is None or chosen_id is not None, "Selected sounding has no paired two-band fit")
            if eligible:
                clear = [row for row in eligible if row["instrument_sounding_flag"] == 0
                         and row["instrument_all_footprints_clean"] and row["idp_cloud_flag"] >= 2]
                eligible = clear or eligible
                metrics = [f"native_{band.name}_common_rms_sigma" for band in BANDS]
                center = np.median([[r[field] for field in metrics] for r in eligible], axis=0)
                chosen = min(eligible, key=lambda row: np.linalg.norm([row[field] for field in metrics] - center))
                chosen_id = chosen["sounding_id"]
            example = None
            if chosen_id is not None:
                source = replacements.get(chosen_id, native)
                example = next(score_native(source, ids, data, archive, chosen_id))
    args.output.mkdir(parents=True, exist_ok=False)
    csv_path = args.output / "soundings.csv"
    write_csv(csv_path, rows)
    write_csv(args.output / "summary.csv", list(summarize(rows)))
    if example is not None:
        plot_example(example, args.output)
        print(f"Representative fit {example[0]['sounding_id']}")
    manifest["soundings_sha256"] = file_digest(csv_path)
    (args.output / "comparison_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
