"""Compare gas-only wavelength-grid trials with a common IDP spectrum and dry-air column."""
import argparse
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from compare_ratios import BANDS, archive_band, archive_reference, check, fit_series, score_native, write_csv

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def fixed_inputs(native):
    attrs = native.attrs
    settings = tomllib.loads(attrs["oco_settings_toml"].decode())
    steps = settings["window_grid_step_nm"]
    for band in BANDS:
        del steps[band.window]
    fields = {"backend", "precision", "native_fixed_inputs_toml", "oco_requested_workers"}
    return {key: attrs[key] for key in attrs if key in fields or key.endswith("_sha256")} | {
        "oco_settings_toml": settings}


def read_trial(path, archive_ids, data, archive):
    with h5py.File(path) as native:
        rows, spectra = {}, {}
        for index, (row, bands) in enumerate(score_native(native, archive_ids, data, archive), 1):
            sid = row["sounding_id"]
            rows[sid], spectra[sid] = row, bands
            for band in BANDS:
                fit = native.get(f"soundings/{index}/{band.window}/1")
                if fit is not None:
                    check(np.array_equal(fit_series(fit, "detector_pixel"), band.pixels),
                          f"expected the fixed IDP {band.name} interval for {sid} in {path}")
        ids = [int(sid) for sid in native["prior_audit/sounding_ids"][:]]
        check(ids == list(rows) and ids, f"unexpected sounding IDs or order in {path}")
        return rows, spectra, fixed_inputs(native)


def successful(row, band):
    dry = row["idp_dry_air_column_m2"]
    return (row[f"native_{band}_status"] == "converged"
            and row[f"idp_{band}_flag"] == 0 and row[f"{band}_common_samples"] > 0
            and np.isfinite(dry) and dry > 0
            and np.isfinite(row[f"idp_{band}_co2_column_m2"])
            and np.isfinite(row[f"native_{band}_co2_vertical_column_m2"]))


def clean_and_clear(row):
    return (row["idp_cloud_flag"] >= 2 and row["instrument_sounding_flag"] == 0
            and row["instrument_all_footprints_clean"])


def common_pairs(trials, reference):
    ref_rows, _, _ = trials[reference]
    eligible = {band.name: [sid for sid in ref_rows if all(successful(rows[sid], band.name)
                         for rows, _, _ in trials.values())] for band in BANDS}
    both = set(eligible["weak"]).intersection(eligible["strong"])
    clear = [sid for sid in ref_rows if sid in both and clean_and_clear(ref_rows[sid])]
    land = [sid for sid in clear if ref_rows[sid]["land_fraction"] == 100]
    return eligible, clear, land


def summaries(trials, reference, cohorts):
    ref_rows, ref_spectra, _ = trials[reference]
    eligible, clear, land = cohorts
    for band in (band.name for band in BANDS):
        for cohort, ids in (("band_success", eligible[band]), ("clear_both_bands", clear), ("clear_land", land)):
            if not ids:
                continue
            column = f"native_{band}_co2_vertical_column_m2"
            sigma_column = f"native_{band}_co2_vertical_column_sigma_m2"
            rms = f"native_{band}_common_rms_sigma"
            ref = np.array([ref_rows[sid][column] for sid in ids])
            sigma = np.array([ref_rows[sid][sigma_column] for sid in ids])
            ppm = 1e6 / np.array([ref_rows[sid]["idp_dry_air_column_m2"] for sid in ids])
            official = np.array([ref_rows[sid][f"idp_{band}_co2_column_m2"] for sid in ids])
            ref_rms = np.array([ref_rows[sid][rms] for sid in ids])
            for variant, (rows, spectra, _) in trials.items():
                native = np.array([rows[sid][column] for sid in ids])
                delta = (native - ref) * ppm
                fit_rms = np.array([rows[sid][rms] for sid in ids])
                meaningful_sigma = np.isfinite(sigma) & (sigma > 0)
                spectrum_delta_rms = []
                for sid in ids:
                    left, right = spectra[sid][band], ref_spectra[sid][band]
                    check(np.array_equal(left["pixel"], right["pixel"]),
                          f"common nominal {band} detector masks differ for {sid} in {variant}")
                    spectrum_delta_rms.append(np.sqrt(np.mean(((left["native"] - right["native"]) / right["noise"])**2)))
                yield dict(variant=variant, reference=reference, band=band, cohort=cohort, pairs=len(ids),
                           median_native_minus_idp_ppm=np.median((native - official) * ppm),
                           median_native_rms_sigma=np.median(fit_rms),
                           median_idp_rms_sigma=np.median([rows[sid][f"idp_{band}_common_rms_sigma"] for sid in ids]),
                           median_common_detectors=np.median([rows[sid][f"{band}_common_samples"] for sid in ids]),
                           median_paired_rms_delta_sigma=np.median(fit_rms - ref_rms),
                           p95_abs_paired_rms_delta_sigma=np.quantile(abs(fit_rms - ref_rms), .95),
                           p95_paired_spectrum_rms_sigma=np.quantile(spectrum_delta_rms, .95),
                           median_paired_co2_delta_ppm=np.median(delta),
                           p95_abs_paired_co2_delta_ppm=np.quantile(abs(delta), .95),
                           p95_abs_paired_co2_delta_in_reference_sigma=(
                               np.quantile(abs(native[meaningful_sigma] - ref[meaningful_sigma]) /
                                           sigma[meaningful_sigma], .95) if meaningful_sigma.any() else np.nan))


def transitions(trials, reference):
    ref_rows, _, _ = trials[reference]
    metrics = [f"native_{band}_status" for band in ("weak", "strong", "757", "771")]
    metrics += [f"native_{gas}_ratio_status" for gas in ("co2", "h2o", "o2")]
    metrics += ["native_cloud_flag", "native_cloud_status"]
    for variant, (rows, _, _) in trials.items():
        for metric in metrics:
            counts = Counter((ref_rows[sid][metric], rows[sid][metric]) for sid in rows)
            for (before, after), count in sorted(counts.items()):
                yield dict(variant=variant, reference=reference, metric=metric,
                           reference_value=before, trial_value=after, count=count)


def compare(l1b, idp, output_dir, reference, variants):
    products = [reference, *variants]
    check(len({path.stem for path in products}) == len(products), "use distinct trial names")
    with h5py.File(l1b) as l1, h5py.File(idp) as official:
        ids, data = archive_reference(l1, official)
        archive = {band.name: archive_band(l1, official, band, data[f"idp_{band.name}_flag"]) for band in BANDS}
        trials = {path.stem: read_trial(path, ids, data, archive) for path in products}
    ref_rows, _, ref_inputs = trials[reference.stem]
    for variant, (rows, _, inputs) in trials.items():
        check(inputs == ref_inputs, f"inputs besides gas grid spacing differ in {variant}")
        check(list(rows) == list(ref_rows), f"sounding IDs or order differ in {variant}")
        for sid, row in rows.items():
            for band in ("weak", "strong", "757", "771"):
                field = f"{band}_detector_mask_sha256"
                check(row[field] == ref_rows[sid][field], f"{band} native detector mask differs for {sid} in {variant}")
    output_dir.mkdir(parents=True, exist_ok=True)
    cohorts = common_pairs(trials, reference.stem)
    write_csv(output_dir / "gas_grid_convergence.csv", list(summaries(trials, reference.stem, cohorts)))
    write_csv(output_dir / "gas_grid_transitions.csv", list(transitions(trials, reference.stem)))
    write_csv(output_dir / "gas_grid_clear_land.csv", [{k: ref_rows[sid][k] for k in
              ("frame", "footprint", "sounding_id")} for sid in cohorts[2]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("l1b", type=Path)
    parser.add_argument("idp", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    args = parser.parse_args()
    compare(args.l1b, args.idp, args.output_dir, args.reference, args.variants)
