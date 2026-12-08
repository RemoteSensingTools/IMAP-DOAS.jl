#!/usr/bin/env python3
"""Tabulate measured support and controlled SIF leakage by orbit and window."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for group, members in sorted(groups.items()):
        selected = [row for row in members if row["status"] == "converged" and np.isfinite(float(row["sif_pp"]))]
        errors = [float(row["sif_pp"]) - float(row["injected_pp"]) for row in selected]
        finite_error = [e for e in errors if np.isfinite(e)]
        output.append({**dict(zip(keys, group)), "attempted": len(members), "available": len(selected),
                       "minimum_good_pixels": min(int(r["good_pixels"]) for r in members),
                       "maximum_good_pixels": max(int(r["good_pixels"]) for r in members),
                       "median_rms_sigma": median(selected, "rms_sigma"),
                       "median_sif_pp": median(selected, "sif_pp"), "median_precision_pp": median(selected, "sigma_pp"),
                       "median_injection_error_pp": np.median(finite_error) if finite_error else np.nan,
                       "p95_abs_injection_error_pp": np.quantile(np.abs(finite_error), .95) if finite_error else np.nan})
    return output


def median(rows, field):
    finite = [float(row[field]) for row in rows if np.isfinite(float(row[field]))]
    return float(np.median(finite)) if finite else np.nan


def matched_scenes(rows):
    scenes = defaultdict(dict)
    for row in rows:
        if row["experiment"] == "measured" and row["status"] == "converged":
            scenes[row["instrument"], row["sounding_id"]][row["window"], row["mask"]] = row
    rows = []
    for (instrument, scene), variants in scenes.items():
        for reference, target in ((('heritage', 'strict'), ('red', 'strict')),
                                  (('red', 'strict'), ('extended', 'strict')),
                                  (('extended', 'strict'), ('extended', 'flag2_experiment'))):
            if reference not in variants or target not in variants:
                continue
            a, b = (variants[key] for key in (reference, target))
            p, q = float(a["sigma_pp"]), float(b["sigma_pp"])
            rows.append(dict(instrument=instrument, sounding_id=scene, surface=a["surface"], from_window="/".join(reference),
                             to_window="/".join(target), delta_sif_pp=float(b["sif_pp"]) - float(a["sif_pp"]),
                             sigma_ratio=q/p if p>0 else np.nan))
    return rows


def write(path, rows):
    if rows:
        with path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for path in args.results:
        with path.open() as data:
            rows.extend(csv.DictReader(data))
    keys = ("instrument", "window", "mask", "experiment")
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "red_window_summary.csv", summarize(rows, keys))
    write(args.out / "red_surface_summary.csv", summarize(rows, (*keys, "surface")))
    write(args.out / "red_paired_measured.csv", matched_scenes(rows))


if __name__ == "__main__":
    main()
