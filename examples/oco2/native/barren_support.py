#!/usr/bin/env python3
"""Measure radiance distance to occupied cells in the frozen OCO-2 CUDA replay."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys

import h5py
import numpy as np


BANDS = ((758, "757nm", 757.0, 1), (770, "771nm", 771.0, 2))
SCENES = (
    ("35870a", "barren-35870a-matched/native_l2h.nc", 0, 256),
    ("35966a", "holdout_l2h.nc", 1, 512),
)


def audit_band(product, table_path, orbit, band, label, reference_nm, band_flag):
    table_hash = sha256(table_path.read_bytes()).hexdigest().encode()
    if product.attrs[f"bias_table_{label}_sha256"] != table_hash:
        raise ValueError(f"{orbit}: {band} nm table hash differs from L2H provenance")
    with h5py.File(table_path) as table:
        edges = table["radiance_edges"][:].astype(float)
        count = table["sample_count"][:]
        occupied = np.isfinite(table["relative_bias"][:])
        center_nm = float(table.attrs["wavelength_nm"])

    # L2H doubles the polarization and converts photons at its reporting wavelength.
    brightness = product[f"continuum_radiance_{label}"][:].astype(float)
    brightness *= reference_nm / (2 * center_nm)
    footprint = product["footprint"][:].astype(int)
    flags = product["quality_flag"][:]
    band_good = (flags & band_flag) == 0
    raman_available = np.isfinite(product[f"raman_{label}"][:])
    corrected = np.isfinite(product[f"sif_{label}"][:])
    eligible = band_good & raman_available
    if not np.all(np.isfinite(brightness[eligible])):
        raise ValueError(f"{orbit}: eligible {band} nm sounding lacks continuum radiance")

    rows = []
    for i, sounding_id in enumerate(product["sounding_id"][:]):
        signal = brightness[i]
        trained = np.flatnonzero(occupied[:, footprint[i] - 1])
        lower, upper = edges[trained[0]], edges[trained[-1] + 1]
        if np.isfinite(signal):
            bin_index = np.searchsorted(edges, signal, side="right") - 1
            in_grid = 0 <= bin_index < len(edges) - 1
            if bin_index in trained:
                location = "supported"
            elif signal < lower:
                location = "below_support"
            elif signal >= upper:
                location = "above_support"
            else:
                location = "internal_hole"
            samples = int(count[bin_index, footprint[i] - 1]) if in_grid else None
            # The distance is to an interval edge, even when that edge is excluded.
            distance = np.maximum(edges[trained] - signal, signal - edges[trained + 1])
            nearest_bin = bin_index if location == "supported" else trained[np.argmin(distance)]
            gap = max(0.0, float(np.min(distance)))
            nearest_lower, nearest_upper = edges[nearest_bin], edges[nearest_bin + 1]
        else:
            location, in_grid, samples = "missing_radiance", False, None
            gap = nearest_lower = nearest_upper = np.nan

        if corrected[i] != (eligible[i] and location == "supported"):
            raise ValueError(f"{orbit}: {band} nm support disagrees with L2H for {sounding_id}")
        rows.append(dict(
            orbit=orbit, band=band, sounding_id=int(sounding_id), footprint=int(footprint[i]),
            band_good=bool(band_good[i]), raman_available=bool(raman_available[i]),
            eligible=bool(eligible[i]), radiance_single_pol_mw=signal, location=location,
            in_table_grid=in_grid, development_samples=samples,
            support_lower_mw=lower, support_upper_mw=upper,
            nearest_bin_lower_mw=nearest_lower, nearest_bin_upper_mw=nearest_upper,
            distance_mw=gap,
        ))
    return rows


def summarize(rows):
    eligible = [row for row in rows if row["eligible"]]
    unsupported = [row for row in eligible if row["location"] != "supported"]
    distances = [row["distance_mw"] for row in unsupported]
    gap_stats = np.quantile(distances, [0, 0.5, 0.95, 1]) if distances else [np.nan] * 4
    return dict(
        orbit=rows[0]["orbit"], band=rows[0]["band"], attempted=len(rows),
        band_good=sum(row["band_good"] for row in rows), eligible=len(eligible),
        supported=len(eligible) - len(unsupported),
        below_support=sum(row["location"] == "below_support" for row in unsupported),
        above_support=sum(row["location"] == "above_support" for row in unsupported),
        internal_hole=sum(row["location"] == "internal_hole" for row in unsupported),
        outside_table_grid=sum(not row["in_table_grid"] for row in unsupported),
        unsupported_with_development_samples=sum(
            (row["development_samples"] or 0) > 0 for row in unsupported
        ),
        unsupported_with_zero_development_samples=sum(
            row["development_samples"] == 0 for row in unsupported
        ),
        gap_min_mw=round(gap_stats[0], 4), gap_median_mw=round(gap_stats[1], 4),
        gap_p95_mw=round(gap_stats[2], 4), gap_max_mw=round(gap_stats[3], 4),
    )


def write_tsv(output, rows):
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="root of the final measured calibration replay")
    parser.add_argument("--soundings", type=Path, help="optional per-band sounding TSV output")
    args = parser.parse_args()
    cuda = args.replay / "cuda"
    summaries, soundings = [], []
    for orbit, relative_path, mode, expected_size in SCENES:
        with h5py.File(cuda / relative_path) as product:
            if product.attrs["imap_bias_application"] != b"observed_cell_constant_v1":
                raise ValueError(f"{orbit}: unexpected L2H bias application policy")
            ids = product["sounding_id"][:]
            if len(ids) != expected_size or len(np.unique(ids)) != expected_size:
                raise ValueError(f"{orbit}: unexpected sounding count or duplicate sounding IDs")
            if not np.all(product["observation_mode"][:] == mode):
                raise ValueError(f"{orbit}: unexpected observation mode")
            for band, label, reference_nm, bit in BANDS:
                table = cuda / "fitted" / f"bias_{band}_open_ocean_glint_retrieved_gt900hpa.h5"
                rows = audit_band(product, table, orbit, band, label, reference_nm, bit)
                summaries.append(summarize(rows))
                soundings.extend(rows)
    write_tsv(sys.stdout, summaries)
    if args.soundings:
        with args.soundings.open("w", newline="") as output:
            write_tsv(output, soundings)


if __name__ == "__main__":
    main()
