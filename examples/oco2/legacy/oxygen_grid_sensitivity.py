"""Measure paired oxygen-window grid sensitivity on the same native soundings."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from compare_ratios import write_csv


WINDOWS = ("fluorescence_757nm", "fluorescence_771nm")
RATIOS = ("oxygen_771", "co2_weak_strong", "h2o_weak_strong")


def read_product(path):
    with h5py.File(path) as file:
        ids = file["prior_audit/sounding_ids"][:]
        if np.unique(ids).size != ids.size:
            raise ValueError(f"duplicate sounding IDs in {path}")
        values, sigmas, statuses, detectors = {}, {}, {}, {}
        footprints = []
        for index, sid in enumerate(ids, 1):
            record = file[f"soundings/{index}"]
            if record.attrs["sounding_id"] != sid:
                raise ValueError(f"unexpected sounding ID in {path} at index {index}")
            footprints.append(record.attrs["footprint"])
            values[sid] = {}
            sigmas[sid] = {}
            statuses[sid] = {}
            detectors[sid] = {}
            for name in RATIOS:
                ratio = record[f"column_ratios/{name}"]
                statuses[sid][name] = ratio["status"][0]
                if ratio["status"][0] == b"ok":
                    values[sid][name] = ratio["value"][0]
                    sigmas[sid][name] = ratio["sigma"][0]
            values[sid]["cloud_category"] = record["cloud_screen/category"][0]
            for window, band in zip(WINDOWS, (757, 771)):
                fit = record.get(f"{window}/1")
                if fit is None:
                    continue
                detectors[sid][window] = tuple(fit[key][:].tobytes()
                                               for key in ("detector_pixel", "detector_nm", "mask"))
                statuses[sid][window] = fit.attrs["status"]
                if fit.attrs["status"] != b"converged":
                    continue
                sif = fit[f"sif_products/{window}"]
                if sif["usable"][()]:
                    name = f"sif_{band}_percentage_points"
                    values[sid][name] = 100 * sif["relative_amplitude"][()]
                    sigmas[sid][name] = 100 * sif["relative_sigma"][()]
                if band == 757:
                    oxygen = fit[f"columns/{window}.O2"]
                    ref = oxygen["reference_vertical_column"][()]
                    if ref > 0:
                        values[sid]["oxygen_757"] = oxygen["vertical_column"][()] / ref
                        sigmas[sid]["oxygen_757"] = oxygen["vertical_column_sigma"][()] / ref
        return (dict(zip(ids, footprints)), values, sigmas, statuses, detectors)


def summarize(delta, sigma):
    if not delta.size:
        return {}
    valid_sigma = np.isfinite(sigma) & (sigma > 0)
    normalized = abs(delta[valid_sigma] / sigma[valid_sigma])
    return dict(median_delta=np.median(delta), p95_absolute_delta=np.quantile(abs(delta), 0.95),
                max_absolute_delta=np.max(abs(delta)), p95_reference_sigma=(
                    np.quantile(normalized, 0.95) if normalized.size else np.nan))


def finite_pairs(ids, values, ref_values, metric):
    return [sid for sid in ids if np.isfinite(values[sid].get(metric, np.nan))
            and np.isfinite(ref_values[sid].get(metric, np.nan))]


def compare(reference_path, product_paths, output_dir, idp_csv):
    variants = {path.stem: read_product(path) for path in (reference_path, *product_paths)}
    if len(variants) != len(product_paths) + 1:
        raise ValueError("use a distinct filename for each variant")
    ref_footprints, ref_values, ref_sigmas, ref_statuses, ref_detectors = variants[reference_path.stem]
    convergence, footprint_rows = [], []
    for label, (footprints, values, _, statuses, detectors) in variants.items():
        if label == reference_path.stem:
            continue
        if footprints != ref_footprints:
            raise ValueError(f"sounding IDs or footprints differ for {label}")
        if detectors != ref_detectors:
            raise ValueError(f"oxygen-window detector pixels, wavelengths or masks differ for {label}")
        for metric in (*RATIOS, "oxygen_757", "sif_757_percentage_points", "sif_771_percentage_points"):
            ids = finite_pairs(footprints, values, ref_values, metric)
            delta = np.array([values[sid][metric] - ref_values[sid][metric] for sid in ids])
            sigma = np.array([ref_sigmas[sid].get(metric, np.nan) for sid in ids])
            convergence.append(dict(reference=reference_path.stem, variant=label, metric=metric,
                                    pairs=len(ids), **summarize(delta, sigma)))
        for metric in (*RATIOS, *WINDOWS, "cloud_category"):
            original, current = (ref_values, values) if metric == "cloud_category" else (ref_statuses, statuses)
            changes = sum(original[sid].get(metric) != current[sid].get(metric) for sid in footprints)
            convergence.append(dict(reference=reference_path.stem, variant=label,
                                    metric=f"{metric}_changes", changes=changes))
        ids = finite_pairs(footprints, values, ref_values, "oxygen_771")
        changes = sum((values[sid]["oxygen_771"] < 0.9) != (ref_values[sid]["oxygen_771"] < 0.9)
                      for sid in ids)
        convergence.append(dict(reference=reference_path.stem, variant=label,
                                metric="oxygen_771_cloud_threshold_crossings", pairs=len(ids), changes=changes))

    if idp_csv:
        with idp_csv.open(newline="") as file:
            official = {int(row["sounding_id"]): row for row in csv.DictReader(file)}
        missing = ref_footprints.keys() - official.keys()
        if missing:
            raise ValueError(f"{len(missing)} native soundings missing from the IDP CSV")
        metric = "oxygen_771"
        eligible = [sid for sid in ref_footprints if int(official[sid]["idp_cloud_flag"]) >= 2
                    and int(official[sid]["idp_771_flag"]) == 0
                    and np.isfinite(float(official[sid]["idp_o2_ratio"]))]
        for _, values, _, _, _ in variants.values():
            eligible = finite_pairs(eligible, values, ref_values, metric)
        for footprint in sorted(set(ref_footprints.values())):
            ids = [sid for sid in eligible if ref_footprints[sid] == footprint]
            for label, (_, values, _, _, _) in variants.items():
                offset = np.array([values[sid][metric] - float(official[sid]["idp_o2_ratio"]) for sid in ids])
                grid_delta = np.array([values[sid][metric] - ref_values[sid][metric] for sid in ids])
                footprint_rows.append(dict(footprint=footprint, variant=label, idp_clear_pairs=len(ids),
                                           median_native_minus_idp=np.median(offset) if ids else np.nan,
                                           median_variant_minus_reference=np.median(grid_delta) if ids else np.nan))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "oxygen_grid_convergence.csv", convergence)
    if footprint_rows:
        write_csv(output_dir / "oxygen_grid_by_footprint.csv", footprint_rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output_dir", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("variants", type=Path, nargs="+")
    cli.add_argument("--idp-csv", type=Path, help="soundings.csv from compare_ratios.py")
    args = cli.parse_args()
    compare(args.reference, args.variants, args.output_dir, args.idp_csv)
