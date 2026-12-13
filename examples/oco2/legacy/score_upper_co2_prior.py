"""Score the uppermost CO2 subcolumn prior replay for OCO-2 orbit 58704a."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from compare_ratios import (
    BANDS, Product, archive_band, archive_reference, check, file_digest, score_native, string, write_csv,
)
from fine_absco_replay import METRICS, OXYGEN_WINDOWS, sounding_pairs
from gas_grid_sensitivity import clean_and_clear, successful, tomllib


WIDTHS = {"archive": None, "2pct": .02, "3pct": .03}
PRODUCTS = {
    f"{lut}_{width}": (baseline if width == "archive" else f"{lut}_{width}.nc")
    for lut, baseline in (("public", "standard_f64.nc"), ("fine", "fine_both.nc"))
    for width in WIDTHS
}
CONTRASTS = [
    (f"{lut}_archive", f"{lut}_{width}")
    for lut in ("public", "fine") for width in ("2pct", "3pct")
] + [(f"public_{width}", f"fine_{width}") for width in WIDTHS]
FIXED_ATTRS = {
    "backend", "precision", "oco_requested_workers", "native_fixed_inputs_toml", "julia_version",
    "solar_source", "radiative_transfer", "solar_disk_fraction", "solar_line_margin_cm1",
}
FIT_INPUTS = (
    "detector_nm", "detector_pixel", "mask", "detector_flag", "detector_usable", "radiance",
    "noise_sigma", "noise_sigma_nominal", "radiance_scale_photons", "surface_pressure_hpa",
    "h2o_anchor_kg_m2", "state_fitted", "nonlinear_prior_mean", "nonlinear_initial",
)
COLUMNS = ("column_dry_air_column", "column_reference_vertical_column")
# The per-row prior trace (`<group>__prior_<field>`, kept with `product.omit = []`).
TRACE_FIELDS = (
    "base_mean", "base_sigma", "lower", "upper", "previous_frame", "previous_sounding_id", "mean_source",
    "sigma_source", "sequence_status", "initial_source", "warm_started",
)
PROFILE_METRICS = (
    "upper_multiplier", "middle_multiplier", "lower_multiplier", "upper_posterior_sigma", "upper_self_kernel",
    "upper_prior_pull_sigma",
)


def same(left, right, field):
    """`field` of two fits of the same row and fit group, fill included."""
    a, b = left[field], right[field]
    check(a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"),
          f"{left.product.path}, {right.product.path}, {left.group}/{left.row}: differing {field}")


def recipe_settings(product, width):
    attrs = product.attrs
    recipe_text = string(attrs["recipe_toml"])
    check(sha256(recipe_text.encode()).hexdigest() == string(attrs["recipe_sha256"]), "recipe digest differs")
    recipe = tomllib.loads(recipe_text)
    sigmas = {}
    for band in BANDS:
        profile = recipe["profiles"][f"carbon_{band.name}"]
        check(profile["oco_pressure_fractions"] == [[0, .35], [.35, .7], [.7, 1]],
              f"unexpected pressure intervals for {band.name}")
        prior = profile["prior"]
        covariance = np.array(prior["covariance"])
        expected = WIDTHS[width] if width != "archive" else (1e-5 if band.name == "weak" else .01)
        check(np.isclose(covariance[0, 0], expected**2, rtol=1e-14, atol=0),
              f"wrong upper prior variance for {band.name} in {product.path}")
        sigmas[band.name] = np.sqrt(covariance[0, 0])
        prior["covariance"][0][0] = None
        del prior["reason"]  # Text updated to document the new prior width.
    fixed = {key: string(attrs[key]) for key in attrs
             if ((key.endswith("_sha256") and key not in ("recipe_sha256", "run_sha256")) or key in FIXED_ATTRS)}
    settings = tomllib.loads(string(attrs["oco_settings_toml"]))
    check(attrs["precision"] == "Float64" and attrs["backend"] == "CPU" and
          all(settings["window_grid_step_nm"][band.window] == .000125 for band in BANDS),
          f"unexpected backend, precision, or gas grid in {product.path}")
    return recipe, settings, fixed, sigmas


def audit_fits(reference, trial, reference_sigmas, trial_sigmas):
    """Check populations, raw detector inputs, and effective priors on co-present fits."""
    check(np.array_equal(reference["sounding_id"], trial["sounding_id"]),
          f"{reference.path}, {trial.path}: differing sounding IDs")
    check(reference.attrs["prior_audit_sources"] == trial.attrs["prior_audit_sources"],
          f"{reference.path}, {trial.path}: differing prior audit sources")
    for slot in range(len(reference)):
        for band, window in [(band.name, band.window) for band in BANDS] + list(OXYGEN_WINDOWS.items()):
            left, right = (f.fit(slot, window) for f in (reference, trial))
            if left is None or right is None:
                continue
            check(np.array_equal(left.static("states"), right.static("states")), f"declared states differ for {window}")
            check("prior_base_sigma" in left and "prior_base_sigma" in right,
                  f"{window}: the products leave out the prior trace (product.omit = [] keeps it)")
            for field in (*FIT_INPUTS, *COLUMNS):
                same(left, right, field)

            # Copies: the products keep the variables they read.
            prior_sigmas = [f["nonlinear_prior_sigma"].copy() for f in (left, right)]
            traces = [{field: f[f"prior_{field}"].copy() for field in TRACE_FIELDS} for f in (left, right)]
            if band in reference_sigmas:
                index = list(left.static("nonlinear_states")).index(f"carbon_{band}_layer1")
                for values, trace, expected in zip(prior_sigmas, traces, (reference_sigmas, trial_sigmas)):
                    observed = [values[index], trace["base_sigma"][index]]
                    check(np.allclose(observed, expected[band], rtol=1e-14, atol=0),
                          f"effective upper prior differs from recipe for {window}/{slot}")
                    values[index] = trace["base_sigma"][index] = 0
            check(np.array_equal(*prior_sigmas, equal_nan=True), f"other effective prior sigmas differ for {window}/{slot}")
            for field in TRACE_FIELDS:
                a, b = traces[0][field], traces[1][field]
                check(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"),
                      f"effective prior trace {field} differs for {window}/{slot}")


def profile_values(fit, band):
    names = list(fit.names)
    indices = [names.index(f"carbon_{band}_layer{layer}") for layer in (1, 2, 3)]
    upper = indices[0]
    states = fit.state[indices]
    prior_index = list(fit.static("nonlinear_states")).index(f"carbon_{band}_layer1")
    prior_sigma = fit["nonlinear_prior_sigma"][prior_index]
    prior_mean = fit["nonlinear_prior_mean"][prior_index]
    variance = fit.covariance[upper, upper]
    values = [
        *states, np.sqrt(variance) if variance >= 0 else np.nan, fit.averaging_kernel[upper, upper],
        (states[0] - prior_mean) / prior_sigma,
    ]
    return dict(zip(PROFILE_METRICS, values))


def read_product(product, ids, archive_data, spectra, settings):
    rows, bands = {}, {}
    for index, (row, aligned) in enumerate(score_native(product, ids, archive_data, spectra)):
        sid = row["sounding_id"]
        for band, window in OXYGEN_WINDOWS.items():
            fit = product.fit(index, window)
            row[f"native_{band}_sif_usable"] = int(fit.window("sif_usable", window)) if fit is not None else -1
        for band in BANDS:
            fit = product.fit(index, band.window)
            if fit is not None:
                check(np.array_equal(fit.pixels("detector_pixel"), band.pixels),
                      f"incorrect {band.name} detector range for {sid}")
                row.update({f"{band.name}_{key}": value for key, value in profile_values(fit, band.name).items()})
        rows[sid], bands[sid] = row, aligned
    expected = ids[np.ix_(np.asarray(settings["frames"]) - 1, np.asarray(settings["footprints"]) - 1)].ravel()
    check(np.array_equal(product["sounding_id"], expected) and list(rows) == list(expected),
          f"slot IDs differ from the configured frame and footprint list in {product.path}")
    return rows, bands


def archive_fingerprints(archive_spectra, data, frames):
    """Hash selected IDP dry denominators and each nominal-noise archive input."""
    index = np.asarray(frames) - 1
    fingerprints = {}
    for key, field in {"dry_air_column": data["idp_dry_air_column_m2"], **{
        f"{band.name}_{key}": archive_spectra[band.name][key]
        for band in BANDS for key in ("noise", "nominal", "measured", "modeled", "wavenumber")
    }}.items():
        values = field[index]
        fingerprints[key] = sha256(values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes()).hexdigest()
    return fingerprints


def select_cohorts(all_rows, baseline, selection):
    bands = {band.name: {
        sid for sid in baseline if all(successful(rows[sid], band.name) for rows, _ in all_rows.values())
    } for band in BANDS}
    both = bands["weak"] & bands["strong"]
    clear = {sid for sid in both if clean_and_clear(baseline[sid])}
    land = {sid for sid in clear if baseline[sid]["land_fraction"] == 100}
    water = {sid for sid in clear if baseline[sid]["land_fraction"] == 0}
    cohorts = {"all_slots": set(baseline), "both_bands": both, "clear_both_bands": clear, "clear_land": land}
    for band in bands:
        cohorts[f"{band}_success"] = bands[band]
    if selection is not None:
        with selection.open(newline="") as handle:
            selected = list(csv.DictReader(handle))
        check([int(row["sounding_id"]) for row in selected] == list(baseline), "water selection slots differ")
        preselected = {int(row["sounding_id"]) for row in selected if int(row["idp_water_eligible"])}
        eligible = {
            sid for sid, row in baseline.items()
            if clean_and_clear(row) and row["land_fraction"] == 0 and np.isfinite(row["idp_dry_air_column_m2"])
            and all(row[f"idp_{band.name}_flag"] == 0 and np.isfinite(row[f"idp_{band.name}_co2_column_m2"])
                    for band in BANDS)
        }
        check(len(preselected) == 37 and preselected == eligible and water <= preselected,
              "water holdout membership differs from IDP")
        cohorts.update(water_preselected=preselected, water_preselected_common=water)
    return cohorts


def compare_products(before, after, cohorts, contrast):
    pre, pre_spectra = before
    post, _ = after
    check(list(pre) == list(post), f"inconsistent sounding inventory in {contrast}")
    for row in sounding_pairs(before, after, contrast):
        band, sid = row["band"], row["sounding_id"]
        older, newer = pre[sid], post[sid]
        for prefix, values in (("reference", older), ("trial", newer)):
            row[f"{prefix}_mask_sha256"] = values[f"{band}_detector_mask_sha256"]
            row[f"{prefix}_co2_column_m2"] = values.get(f"native_{band}_co2_vertical_column_m2", np.nan)
            for key in PROFILE_METRICS:
                row[f"{prefix}_{key}"] = values.get(f"{band}_{key}", np.nan)
        if row["reference_status"] != "no_fit" and row["trial_status"] != "no_fit":
            check(row["reference_mask_sha256"] == row["trial_mask_sha256"],
                  f"detector mask differs for {sid}/{band} in {contrast}")
        row["idp_dry_air_column_m2"] = older["idp_dry_air_column_m2"]
        row["idp_co2_column_m2"] = older[f"idp_{band}_co2_column_m2"]
        for cohort, members in cohorts.items():
            row[f"in_{cohort}"] = sid in members
        if row["matched"]:
            for prefix in ("reference", "trial", "idp"):
                row[f"{prefix}_co2_idp_dry_ppm"] = row[f"{prefix}_co2_column_m2"] * 1e6 / row["idp_dry_air_column_m2"]
            for key in (*PROFILE_METRICS, "reported_chi2", "co2_column_m2"):
                row[f"trial_minus_reference_{key}"] = row[f"trial_{key}"] - row[f"reference_{key}"]
            row["trial_minus_reference_rms_pct"] = 100 * row["trial_minus_reference_rms_sigma"] / row["reference_rms_sigma"]
            row["trial_minus_reference_reported_chi2_pct"] = (
                100 * row["trial_minus_reference_reported_chi2"] / row["reference_reported_chi2"]
            )
            row["trial_minus_reference_abs_idp_ppm_error"] = (
                abs(row["trial_minus_idp_ppm"]) - abs(row["reference_minus_idp_ppm"])
            )
            # The inherited matched-pair scorer requires the same sorted nominal samples and noise.
            aligned = pre_spectra[sid][band]
            row["nominal_idp_samples_sha256"] = sha256(
                aligned["pixel"].astype("<i4").tobytes() + aligned["noise"].astype("<f8").tobytes()
            ).hexdigest()
        yield row


def summarize(pairs, cohorts):
    for band in BANDS:
        for cohort in cohorts:
            if cohort in ("all_slots", "water_preselected") or cohort in {
                f"{other.name}_success" for other in BANDS if other != band
            }:
                continue
            group = [row for row in pairs if row["band"] == band.name and row[f"in_{cohort}"]]
            check(all(row["matched"] for row in group), f"unsuccessful fit in {cohort}")
            summary = dict(variant=pairs[0]["variant"], band=band.name, cohort=cohort, matched_pairs=len(group))
            if group:
                metrics = [key for key in group[0] if (
                    key.startswith("trial_minus_") or key.endswith((
                        "rms_sigma", "reported_chi2", "_idp_ppm", "_idp_dry_ppm", "co2_column_m2", *PROFILE_METRICS,
                    )) or key == "common_detectors"
                )]
                for key in metrics:
                    values = np.asarray([row[key] for row in group])
                    values = values[np.isfinite(values)]
                    if values.size:
                        summary[f"median_{key}"] = np.median(values)
                        if (key.startswith("trial_minus_") or key.endswith("_minus_idp_ppm") or
                                key == "paired_model_rms_sigma"):
                            summary[f"p95_abs_{key}"] = np.quantile(abs(values), .95)
                            summary[f"max_abs_{key}"] = np.max(abs(values))
                        if key in (
                            "trial_minus_reference_rms_sigma", "trial_minus_reference_reported_chi2",
                            "trial_minus_reference_abs_idp_ppm_error",
                        ):
                            summary[f"decreased_{key}"] = int(np.count_nonzero(values < 0))
                            summary[f"increased_{key}"] = int(np.count_nonzero(values > 0))
                            summary[f"unchanged_{key}"] = int(np.count_nonzero(values == 0))
                        if key.endswith("_multiplier") and not key.startswith("trial_minus_"):
                            summary[f"min_{key}"] = np.min(values)
                            summary[f"max_{key}"] = np.max(values)
                            summary[f"zero_{key}"] = int(np.count_nonzero(values == 0))
                        if key in ("reference_upper_prior_pull_sigma", "trial_upper_prior_pull_sigma"):
                            summary[f"count_abs_gt_3_{key}"] = int(np.count_nonzero(abs(values) > 3))
                            summary[f"max_abs_{key}"] = np.max(abs(values))
            yield summary


def status_transitions(before, after, cohorts, contrast):
    for cohort, ids in cohorts.items():
        if cohort.endswith("_success"):
            continue
        for metric in METRICS:
            counts = Counter((before[sid][metric], after[sid][metric]) for sid in ids)
            for (reference, trial), count in sorted(counts.items()):
                yield dict(variant=contrast, cohort=cohort, metric=metric, reference=reference,
                           trial=trial, count=count)


def analyze(base, output, ids, data, spectra, l1b_digest, kind, selection):
    trials, metadata, provenance = {}, {}, {}
    paths = {name: (base if name.endswith("_archive") else output / kind) / filename
             for name, filename in PRODUCTS.items()}
    with Product(paths["public_archive"]) as public, Product(paths["fine_archive"]) as fine:
        baselines = {"public": public, "fine": fine}
        for name, path in paths.items():
            lut, width = name.split("_")
            with Product(path) as product:
                recipe, settings, fixed, sigmas = recipe_settings(product, width)
                check(fixed["l1b_sha256"] == l1b_digest, f"wrong L1B input in {path}")
                if width != "archive":
                    ref_recipe, ref_settings, ref_fixed, ref_sigmas = metadata[f"{lut}_archive"]
                    check((recipe, settings, fixed) == (ref_recipe, ref_settings, ref_fixed),
                          f"configuration outside the upper variance differs in {path} "
                          f"(differing fingerprints: {sorted(k for k in fixed.keys() | ref_fixed.keys() if fixed.get(k) != ref_fixed.get(k))})")
                    audit_fits(baselines[lut], product, ref_sigmas, sigmas)
                metadata[name] = recipe, settings, fixed, sigmas
                trials[name] = read_product(product, ids, data, spectra, settings)
                provenance[name] = dict(path=str(path), recipe_sha256=string(product.attrs["recipe_sha256"]),
                                        upper_prior_sigma=sigmas, fixed=fixed)

        for width in WIDTHS:
            a, b = (metadata[f"{lut}_{width}"] for lut in ("public", "fine"))
            for recipe in (a[0], b[0]):
                for gas in ("CO2", "H2O"):
                    recipe["spectroscopy"][gas].pop("file")
            differing_hashes = {key for key in a[2].keys() | b[2].keys() if a[2].get(key) != b[2].get(key)}
            check(a[:2] == b[:2] and differing_hashes == {"spectroscopy_CO2_sha256", "spectroscopy_H2O_sha256"},
                  f"historical public and fine inputs differ unexpectedly at {width}: {differing_hashes}")
        audit_fits(public, fine, metadata["public_archive"][3], metadata["fine_archive"][3])

    settings = metadata["public_archive"][1]
    anchors = trials["public_archive"][0]
    cohorts = select_cohorts(trials, anchors, selection)
    scores, summaries, transitions = [], [], []
    for reference, trial in CONTRASTS:
        contrast = f"{trial}_minus_{reference}"
        pair_rows = list(compare_products(trials[reference], trials[trial], cohorts, contrast))
        scores.extend(dict(inventory=kind, **row) for row in pair_rows)
        summaries.extend(dict(inventory=kind, **row) for row in summarize(pair_rows, cohorts))
        transitions.extend(dict(inventory=kind, **row) for row in status_transitions(
            trials[reference][0], trials[trial][0], cohorts, contrast
        ))
    print(kind, {name: len(sids) for name, sids in cohorts.items()}, flush=True)
    provenance.update(frames=settings["frames"], footprints=settings["footprints"],
                      idp_array_sha256=archive_fingerprints(spectra, data, settings["frames"]),
                      cohort_sizes={name: len(sids) for name, sids in cohorts.items()})
    return scores, summaries, transitions, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="oco2-v5.2-fine study directory")
    parser.add_argument("l1b", type=Path)
    parser.add_argument("idp", type=Path)
    args = parser.parse_args()
    base = args.study / "carbon-dioxide"
    output = args.study / "upper-co2-prior"
    with h5py.File(args.l1b) as l1b, h5py.File(args.idp) as idp:
        ids, data = archive_reference(l1b, idp)
        spectra = {band.name: archive_band(l1b, idp, band, data[f"idp_{band.name}_flag"]) for band in BANDS}
    l1b_digest, idp_digest = file_digest(args.l1b), file_digest(args.idp)
    water = base / "water-holdout"
    selection = json.loads((water / "selection.json").read_text())
    check(selection["l1b_sha256"] == l1b_digest and selection["idp_sha256"] == idp_digest,
          "input archive hashes differ from the preselected water holdout")
    primary_data = analyze(base, output, ids, data, spectra, l1b_digest, "primary", None)
    water_data = analyze(water, output, ids, data, spectra, l1b_digest, "water", water / "selection.csv")
    check(set(primary_data[3]["frames"]).isdisjoint(water_data[3]["frames"]) and
          water_data[3]["frames"] == selection["selected_frames_one_based"], "water frame selection differs")
    for name, primary, additional in zip(("pairs", "summary", "transitions"), primary_data, water_data):
        write_csv(output / f"prior_{name}.csv", primary + additional)
    provenance = dict(l1b_sha256=l1b_digest, idp_sha256=idp_digest, primary=primary_data[3], water=water_data[3])
    (output / "prior_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
