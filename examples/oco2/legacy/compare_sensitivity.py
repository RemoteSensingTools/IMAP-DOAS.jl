"""Compare four-window variants to IDP on the same successful sounding IDs."""
import argparse
from pathlib import Path

import h5py
import numpy as np

from compare_ratios import BANDS, Product, archive_band, archive_reference, score_native, write_csv


def summarize(variants):
    reference_name, reference = next(iter(variants.items()))
    for rows in variants.values():
        if set(rows) != set(reference):
            raise ValueError("variant files must cover identical sounding IDs")
    for band in ("weak", "strong"):
        def successful(row):
            return (row[f"native_{band}_status"] == "converged"
                    and row[f"idp_{band}_flag"] == 0 and row[f"{band}_common_samples"] > 0)
        paired = [sid for sid in reference if all(successful(rows[sid]) for rows in variants.values())]
        cohorts = {"all": paired, "idp_clear": [i for i in paired if reference[i]["idp_cloud_flag"] >= 2]}
        cohorts["land"] = [i for i in paired if reference[i]["land_fraction"] == 100]
        cohorts["water"] = [i for i in paired if reference[i]["land_fraction"] == 0]
        cohorts["mixed"] = [i for i in paired if 0 < reference[i]["land_fraction"] < 100]
        for cohort, ids in cohorts.items():
            if not ids:
                continue
            for label, rows in variants.items():
                def values(key):
                    return np.array([rows[i][key] for i in ids])
                rms = values(f"native_{band}_common_rms_sigma")
                dry = values("idp_dry_air_column_m2")
                bias = 1e6 * (values(f"native_{band}_co2_vertical_column_m2") -
                              values(f"idp_{band}_co2_column_m2")) / dry
                reference_co2 = np.array([reference[i][f"native_{band}_co2_vertical_column_m2"] for i in ids])
                difference = 1e6 * (values(f"native_{band}_co2_vertical_column_m2") - reference_co2) / dry
                yield dict(band=band, cohort=cohort, variant=label, common_soundings=len(ids),
                           total_native_converged=sum(r[f"native_{band}_status"] == "converged" for r in rows.values()),
                           median_native_rms_sigma=np.median(rms),
                           median_idp_rms_sigma=np.median(values(f"idp_{band}_common_rms_sigma")),
                           median_native_reduced_chi2=np.median(values(f"native_{band}_reported_chi2")),
                           median_co2_bias_ppm=np.median(bias), p95_absolute_co2_bias_ppm=np.quantile(abs(bias), .95),
                           reference_variant=reference_name, median_paired_co2_delta_ppm=np.median(difference),
                           p95_abs_paired_co2_delta_ppm=np.quantile(abs(difference), .95))


def relative_sif(product, rows):
    """Collect usable historical offsets and their fitted standard deviations."""
    for i, sid in enumerate(product["sounding_id"]):
        row = rows[int(sid)]
        for band in ("757", "771"):
            if row[f"native_{band}_status"] != "converged":
                continue
            window = f"fluorescence_{band}nm"
            fit = product.fit(i, window)
            if fit.window("sif_usable", window) and "sif_relative_amplitude" in fit:
                row[f"sif{band}"] = (fit.window("sif_relative_amplitude", window), fit.window("sif_relative_sigma", window))


def summarize_sif(variants):
    reference_name, reference = next(iter(variants.items()))
    for band in ("757","771"):
        field = f"sif{band}"
        ids = [i for i in reference if all(field in rows[i] for rows in variants.values())]
        if not ids:
            continue
        baseline, sigma = np.array([reference[i][field] for i in ids]).T
        for name, rows in variants.items():
            if any(rows[i][f"{band}_detector_mask_sha256"] != reference[i][f"{band}_detector_mask_sha256"] for i in ids):
                raise ValueError(f"paired {band} nm detector masks differ in {name}")
            delta = np.array([rows[i][field][0] for i in ids])-baseline
            valid = np.isfinite(sigma) & (sigma > 0)
            yield dict(window_nm=band, variant=name, reference=reference_name,
                       common_soundings=len(ids), usable_soundings=sum(field in row for row in rows.values()),
                       median_percentage_points=np.median(100*delta),
                       p95_abs_percentage_points=np.percentile(100*abs(delta),95),
                       finite_positive_reference_sigma=np.count_nonzero(valid),
                       p95_abs_in_reference_sigma=np.percentile(abs(delta[valid])/sigma[valid],95) if valid.any() else np.nan)


def compare(l1b, idp, products, destination, sif_summary=None):
    with h5py.File(l1b) as l1, h5py.File(idp) as official:
        ids, data = archive_reference(l1, official)
        archive = {b.name: archive_band(l1, official, b, data[f"idp_{b.name}_flag"]) for b in BANDS}
        variants = {}
        for product in products:
            if product.stem in variants:
                raise ValueError("use a distinct filename for each variant")
            with Product(product) as native:
                variants[product.stem] = {r["sounding_id"]: r for r, _ in score_native(native, ids, data, archive)}
                if sif_summary is not None:
                    relative_sif(native,variants[product.stem])
    write_csv(destination, list(summarize(variants)))
    if sif_summary is not None:
        write_csv(sif_summary,list(summarize_sif(variants)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("l1b", type=Path)
    cli.add_argument("idp", type=Path)
    cli.add_argument("output_csv", type=Path)
    cli.add_argument("products", type=Path, nargs="+")
    cli.add_argument("--sif-summary", type=Path, help="compare relative SIF against the first product on common usable detector masks")
    args = cli.parse_args()
    compare(args.l1b, args.idp, args.products, args.output_csv, args.sif_summary)
