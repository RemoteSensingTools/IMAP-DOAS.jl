"""Score matched orbit 58704a four-window ABSCO runs against B11.2.05 IDP."""
import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np

from compare_ratios import (BANDS, archive_band, archive_reference, check, file_digest,
                            fit_series, rms, score_native, string, write_csv)
from gas_grid_sensitivity import clean_and_clear, successful, tomllib


OXYGEN_WINDOWS = {"757": "fluorescence_757nm", "771": "fluorescence_771nm"}
GAS_HASHES = {gas: f"spectroscopy_{gas}_sha256" for gas in ("CO2", "H2O")}
METRICS = [f"native_{band}_status" for band in ("weak", "strong", *OXYGEN_WINDOWS)]
METRICS += [f"native_{gas}_ratio_status" for gas in ("co2", "h2o", "o2")]
METRICS += ["native_cloud_flag", "native_cloud_status", "native_sounding_status"]
METRICS += [f"native_{band}_sif_usable" for band in OXYGEN_WINDOWS]


def read_trial(path, ids, data, archive, frames):
    with h5py.File(path) as native:
        attrs = native.attrs
        recipe = tomllib.loads(string(attrs["recipe_toml"]))
        for gas in (*GAS_HASHES, "O2"):
            del recipe["spectroscopy"][gas]["file"]
        check("spectroscopy_O2_sha256" in attrs, f"missing fixed O₂ LUT hash in {path}")
        settings = tomllib.loads(string(attrs["oco_settings_toml"]))
        check(settings["frames"] == frames and settings["footprints"] == list(range(1, 9)),
              f"unexpected frame or footprint settings in {path}")
        steps = {band.window: settings["window_grid_step_nm"].pop(band.window) for band in BANDS}
        fields = {"backend", "precision", "native_fixed_inputs_toml", "oco_requested_workers",
                  "julia_version", "solar_source", "radiative_transfer"}
        fixed = {key: string(attrs[key]) for key in attrs if
                 (key in fields or key.endswith("_sha256")) and
                 key not in (*GAS_HASHES.values(), "recipe_sha256")}
        gas_hashes = {gas: string(attrs[key]) for gas, key in GAS_HASHES.items()}
        rows, spectra = {}, {}
        for index, (row, bands) in enumerate(score_native(native, ids, data, archive), 1):
            sounding = native[f"soundings/{index}"]
            sid = row["sounding_id"]
            for band in BANDS:
                fit = sounding.get(f"{band.window}/1")
                if fit is not None:
                    check(np.array_equal(fit_series(fit, "detector_pixel"), band.pixels),
                          f"unexpected {band.name} detector interval for {sid} in {path}")
            for band, window in OXYGEN_WINDOWS.items():
                flag = sounding.get(f"{window}/1/sif_products/{window}/usable")
                row[f"native_{band}_sif_usable"] = int(flag[()]) if flag is not None else -1
            rows[sid], spectra[sid] = row, bands
        identities = [int(sid) for sid in native["prior_audit/sounding_ids"][:]]
        check(identities == list(rows) == list(ids[np.array(frames)-1].ravel()),
              f"unexpected sounding IDs or order in {path}")
    return rows, spectra, (fixed, recipe, settings), gas_hashes, steps


def aligned_spectra(left, right):
    pixels, first, second = np.intersect1d(left["pixel"], right["pixel"], assume_unique=True,
                                          return_indices=True)
    for field in ("measured", "idp", "noise", "wave", "native_noise"):
        check(np.array_equal(left[field][first], right[field][second]),
              f"common detector {field} differs")
    return pixels, first, second


def sounding_pairs(reference, trial, name):
    ref_rows, ref_spectra, *_ = reference
    rows, spectra, *_ = trial
    for sid, row in rows.items():
        baseline = ref_rows[sid]
        for band in BANDS:
            key = band.name
            record = {k: row[k] for k in ("frame", "footprint", "sounding_id", "land_fraction",
                                          "idp_cloud_flag", "instrument_sounding_flag")}
            record.update(variant=name, band=key, idp_band_flag=row[f"idp_{key}_flag"],
                          reference_status=baseline[f"native_{key}_status"],
                          trial_status=row[f"native_{key}_status"],
                          reference_cloud=baseline["native_cloud_flag"], trial_cloud=row["native_cloud_flag"],
                          common_detectors=0, matched=False)
            record["idp_reported_chi2"] = baseline[f"idp_{key}_reported_chi2"]
            record["reference_reported_chi2"] = baseline.get(f"native_{key}_reported_chi2", np.nan)
            record["trial_reported_chi2"] = row.get(f"native_{key}_reported_chi2", np.nan)
            for gas in ("co2", "h2o", "o2"):
                ratio = f"native_{gas}_ratio_value"
                record[f"reference_{gas}_ratio"] = baseline.get(ratio, np.nan)
                record[f"trial_{gas}_ratio"] = row.get(ratio, np.nan)
            left, right = ref_spectra[sid][key], spectra[sid][key]
            if left is not None and right is not None:
                pixels, first, second = aligned_spectra(left, right)
                record["common_detectors"] = len(pixels)
                if len(pixels) and successful(baseline, key) and successful(row, key):
                    check(np.array_equal(left["pixel"], right["pixel"]),
                          f"eligible {key} fits use different common detector sets for {sid}")
                    measured, official, noise = (left[field][first] for field in ("measured", "idp", "noise"))
                    ref_model, model = left["native"][first], right["native"][second]
                    ref_rms = rms((measured - ref_model) / noise)
                    fit_rms = rms((measured - model) / noise)
                    idp_rms = rms((measured - official) / noise)
                    dry = row["idp_dry_air_column_m2"]
                    idp_column = row[f"idp_{key}_co2_column_m2"]
                    column = f"native_{key}_co2_vertical_column_m2"
                    ref_delta, delta = ((variant[column] - idp_column) * (1e6 / dry)
                                        for variant in (baseline, row))
                    record.update(matched=True, reference_minus_idp_ppm=ref_delta, trial_minus_idp_ppm=delta,
                                  trial_minus_reference_ppm=(row[column] - baseline[column]) * (1e6 / dry),
                                  reference_rms_sigma=ref_rms, trial_rms_sigma=fit_rms,
                                  idp_rms_sigma=idp_rms,
                                  reference_common_chi2_per_sample=ref_rms**2,
                                  trial_common_chi2_per_sample=fit_rms**2,
                                  idp_common_chi2_per_sample=idp_rms**2,
                                  trial_minus_reference_rms_sigma=fit_rms-ref_rms,
                                  paired_model_rms_sigma=rms((model - ref_model) / noise))
            yield record


def summarize(rows, pairs, names):
    lookup = {(p["variant"], p["sounding_id"], p["band"]): p for p in pairs}
    common = {band.name: [sid for sid in rows if all(lookup[name, sid, band.name]["matched"]
                                                     for name in names)] for band in BANDS}
    both = set(common["weak"]) & set(common["strong"])
    clear = {sid for sid in both if clean_and_clear(rows[sid])}
    land = {sid for sid in clear if rows[sid]["land_fraction"] == 100}
    water = {sid for sid in clear if rows[sid]["land_fraction"] == 0}
    for name in names:
        for band, ids in common.items():
            cohorts = {"band_success": set(ids), "clear_both_bands": clear,
                       "clear_land": land, "clear_water": water}
            for category in sorted({row["idp_cloud_flag"] for row in rows.values()}):
                cohorts[f"idp_cloud_{category}"] = {sid for sid in ids if rows[sid]["idp_cloud_flag"] == category}
            for cohort, selected in cohorts.items():
                scores = [lookup[name, sid, band] for sid in ids if sid in selected]
                summary = dict(variant=name, band=band, cohort=cohort, matched_pairs=len(scores))
                if scores:
                    fields = ("reference_minus_idp_ppm", "trial_minus_idp_ppm", "trial_minus_reference_ppm",
                              "reference_rms_sigma", "trial_rms_sigma", "idp_rms_sigma",
                              "trial_minus_reference_rms_sigma", "paired_model_rms_sigma", "common_detectors",
                              "reference_common_chi2_per_sample", "trial_common_chi2_per_sample",
                              "idp_common_chi2_per_sample", "reference_reported_chi2",
                              "trial_reported_chi2", "idp_reported_chi2")
                    summary.update({f"median_{field}": np.median([r[field] for r in scores]) for field in fields})
                    for field in ("reference_minus_idp_ppm", "trial_minus_idp_ppm", "trial_minus_reference_ppm",
                                  "trial_minus_reference_rms_sigma", "paired_model_rms_sigma"):
                        absolute = np.abs([r[field] for r in scores])
                        summary[f"p95_abs_{field}"] = np.quantile(absolute, .95)
                yield summary


def transitions(before, after, name):
    scopes = {"all": list(before)}
    for category in sorted({row["idp_cloud_flag"] for row in before.values()}):
        scopes[f"idp_cloud_{category}"] = [sid for sid in before if before[sid]["idp_cloud_flag"] == category]
    for scope, ids in scopes.items():
        for metric in METRICS:
            counts = Counter((before[sid][metric], after[sid][metric]) for sid in ids)
            for (initial, final), count in sorted(counts.items()):
                yield dict(variant=name, cohort=scope, metric=metric, reference=initial, trial=final, count=count)


def grid_interaction(pairs, reference, grid_variants, provenance):
    standard_half = next((trial for trial, anchor in grid_variants.items() if anchor == reference), None)
    if standard_half is None:
        return []
    index = {(p["variant"], p["sounding_id"], p["band"]): p for p in pairs if p["matched"]}
    results = []
    for fine_half, fine in grid_variants.items():
        if fine == reference:
            continue
        steps = provenance["gas_step_nm"]
        check(steps[standard_half] == steps[fine_half], "grid interaction requires equal refined spacings")
        for (name, sid, band), refined in index.items():
            if name != fine_half or (fine, sid, band) not in index or (standard_half, sid, band) not in index:
                continue
            nominal = index[fine, sid, band]
            public = index[standard_half, sid, band]
            record = {key: refined[key] for key in ("frame", "footprint", "sounding_id", "band",
                                                   "idp_cloud_flag", "land_fraction")}
            record.update(variant=fine_half, standard_refined=standard_half, fine_nominal=fine)
            for quantity, delta in (("ppm", "trial_minus_reference_ppm"),
                                    ("rms_sigma", "trial_minus_reference_rms_sigma")):
                fine_change = refined[delta] - nominal[delta]
                standard_change = public[delta]
                record[f"fine_refined_minus_nominal_{quantity}"] = fine_change
                record[f"standard_refined_minus_nominal_{quantity}"] = standard_change
                record[f"fine_minus_standard_grid_response_{quantity}"] = fine_change - standard_change
            results.append(record)
    return results


def compare(l1b, idp, output, reference_path, variants, frames, grid_variants):
    paths = [reference_path, *variants]
    check(len({path.stem for path in paths}) == len(paths), "use distinct product names")
    for variant, anchor in grid_variants.items():
        check(variant in {path.stem for path in variants} and anchor in {path.stem for path in paths}
              and variant != anchor and anchor not in grid_variants,
              "grid-only comparisons must name a trial and a fixed-spacing anchor")
    with h5py.File(l1b) as l1, h5py.File(idp) as official:
        ids, data = archive_reference(l1, official)
        archive = {band.name: archive_band(l1, official, band, data[f"idp_{band.name}_flag"]) for band in BANDS}
        trials = {path.stem: read_trial(path, ids, data, archive, frames) for path in paths}
    ref = trials.pop(reference_path.stem)
    ref_rows, _, ref_fixed, ref_hashes, ref_steps = ref
    l1b_hash = file_digest(l1b)
    check(ref_fixed[0]["l1b_sha256"] == l1b_hash, "the scored L1B differs from the retrieval L1B")
    provenance = {"l1b_sha256": l1b_hash, "idp_sha256": file_digest(idp), "frames": frames,
                  "footprints": list(range(1, 9)), "fixed": ref_fixed[0], "reference": reference_path.stem,
                  "gas_lut_sha256": {reference_path.stem: ref_hashes},
                  "gas_step_nm": {reference_path.stem: ref_steps}}
    pairs, counts = [], []
    for name, trial in trials.items():
        rows, _, fixed, hashes, steps = trial
        check(fixed == ref_fixed, f"fixed inputs or retrieval settings differ in {name}")
        if name in grid_variants:
            anchor = grid_variants[name]
            anchor_trial = ref if anchor == reference_path.stem else trials[anchor]
            check(steps != ref_steps and hashes == anchor_trial[3], f"grid check also changes spectroscopy in {name}")
        else:
            check(steps == ref_steps, f"integration spacing differs in {name}")
        provenance["gas_lut_sha256"][name] = hashes
        provenance["gas_step_nm"][name] = steps
        for sid, row in rows.items():
            for band in ("weak", "strong", *OXYGEN_WINDOWS):
                if row[f"native_{band}_status"] != "no_fit" and ref_rows[sid][f"native_{band}_status"] != "no_fit":
                    field = f"{band}_detector_mask_sha256"
                    check(row[field] == ref_rows[sid][field], f"native {band} detector mask differs for {sid} in {name}")
        pairs.extend(sounding_pairs(ref, trial, name))
        counts.extend(transitions(ref_rows, rows, name))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "fine_absco_pairs.csv", pairs)
    write_csv(output / "fine_absco_summary.csv", list(summarize(ref_rows, pairs, trials)))
    write_csv(output / "fine_absco_transitions.csv", counts)
    interaction = grid_interaction(pairs, reference_path.stem, grid_variants, provenance)
    if interaction:
        write_csv(output / "fine_absco_grid_interaction.csv", interaction)
    (output / "fine_absco_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("l1b", type=Path)
    parser.add_argument("idp", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    parser.add_argument("--frames", type=lambda v: [int(x) for x in v.split(",")],
                        default=np.rint(np.linspace(1, 6702, 64)).astype(int).tolist())
    parser.add_argument("--grid-variant", action="append", default=[], metavar="TRIAL=ANCHOR",
                        help="trial allowed to change gas integration spacings with the same gas LUTs as its anchor")
    args = parser.parse_args()
    compare(args.l1b, args.idp, args.output, args.reference, args.variants, args.frames,
            dict(binding.split("=", 1) for binding in args.grid_variant))
