"""Compare four-window retrievals on the same observations, pixels and physics."""
import argparse
import csv
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np


COLUMN_FIELDS = ("dry_air_column", "dry_mole_fraction", "reference_vertical_column",
                 "sigma", "vertical_column", "vertical_column_sigma", "averaging_kernel")
SIF_FIELDS = ("amplitude", "sigma", "relative_amplitude", "relative_sigma", "sigma_legacy", "continuum")


def check_inputs(a, b, compare_revisions):
    hashes = {k for k in a.attrs if k.endswith("sha256")}
    assert hashes == {k for k in b.attrs if k.endswith("sha256")}
    if compare_revisions:
        hashes.remove("imapdoas_source_sha256")
    for key in hashes | {"precision", "native_fixed_inputs_toml", "oco_settings_toml"}:
        assert np.array_equal(a.attrs[key], b.attrs[key]), key
    ids = a["prior_audit/sounding_ids"][:]
    assert np.array_equal(ids, b["prior_audit/sounding_ids"][:])
    assert len(np.unique(ids)) == len(ids) == len(a["soundings"]) == len(b["soundings"])
    return len(ids)


def compare_window(x, y, stats):
    for field in ("detector_pixel", "mask", "names", "units", "detector_flag", "detector_usable"):
        assert np.array_equal(x[field][:], y[field][:]), (x.name, field)
    for field in ("detector_nm", "radiance", "noise_sigma", "noise_sigma_nominal"):
        assert np.array_equal(x[field][:], y[field][:], equal_nan=True), (x.name, field)
    for field in ("radiance_scale_photons", "surface_pressure_hpa", "h2o_anchor_kg_m2"):
        assert (field in x) == (field in y), (x.name, field)
        if field in x:
            assert np.array_equal(x[field][()], y[field][()], equal_nan=True), (x.name, field)
    if x.attrs["status"] != y.attrs["status"] or x.attrs["status"] != b"converged":
        return
    mask = x["mask"][:].astype(bool)
    left, right = x["modeled"][:], y["modeled"][:]
    assert left.shape == right.shape == mask.shape, (x.name, "modeled spectra shape")
    delta = (left-right)[mask] / x["noise_sigma"][:][mask]
    assert delta.size and np.isfinite(delta).all(), (x.name, "converged spectra")
    stats["spectral_rms_in_noise"].append(np.sqrt(np.mean(delta**2)))
    stats["peak_channel_in_noise"].append(np.max(np.abs(delta)))
    cov, other_cov = x["covariance"][:], y["covariance"][:]
    state, other_state = x["state"][:], y["state"][:]
    assert state.shape == other_state.shape and cov.shape == other_cov.shape == (state.size, state.size), x.name
    variance, other_variance = np.diag(cov), np.diag(other_cov)
    assert all(np.isfinite(a).all() for a in (state, other_state, cov, other_cov)), (x.name, "converged posterior")
    assert (variance >= 0).all() and (other_variance >= 0).all(), (x.name, "posterior variances")
    active = (variance > 0) & (other_variance > 0)
    stats["posterior_zero_sigma_support_changes"].append(np.count_nonzero((variance > 0) != (other_variance > 0)))
    stats["states_without_shared_positive_posterior_sigma"].append(np.count_nonzero(~active))
    stats["states_changed_without_shared_positive_posterior_sigma"].append(np.count_nonzero((state != other_state) & ~active))
    shared_covariance = active[:, None] & active[None, :]
    stats["covariance_entries_changed_without_shared_positive_sigmas"].append(
        np.count_nonzero((cov != other_cov) & ~shared_covariance))
    if np.any(active):
        sigma = np.sqrt(variance[active])
        stats["peak_state_in_posterior_sigma"].append(np.max(np.abs((state-other_state)[active])/sigma))
        stats["peak_relative_posterior_sigma_difference"].append(np.max(np.abs(np.sqrt(other_variance[active])-sigma)/sigma))
        pairs = np.ix_(active, active)
        stats["peak_covariance_in_sigma_products"].append(
            np.max(np.abs((cov-other_cov)[pairs])/np.outer(sigma,sigma)))
    stats["peak_averaging_kernel_difference"].append(absolute_difference(x, y, "averaging_kernel"))
    stats["absolute_chi2_difference"].append(absolute_difference(x, y, "chi2"))
    assert ("chi2_nminus1" in x) == ("chi2_nminus1" in y), x.name
    if "chi2_nminus1" in x:
        stats["absolute_chi2_nminus1_difference"].append(absolute_difference(x, y, "chi2_nminus1"))


def absolute_difference(x, y, field):
    left, right = np.asarray(x[field][()]), np.asarray(y[field][()])
    assert left.shape == right.shape and left.size, (x.name, field, left.shape, right.shape)
    assert np.isfinite(left).all() and np.isfinite(right).all(), (x.name, field, "nonfinite eligible quantity")
    if "sigma" in field:
        assert (left >= 0).all() and (right >= 0).all(), (x.name, field, "negative uncertainty")
    return np.max(np.abs(left-right))


def compare_fit_products(x, y, statuses, counts, stats):
    fit_state = "fit_{}_vs_{}".format(*statuses)
    for category in ("columns", "sif_products"):
        assert (category in x) == (category in y), (x.name, category)
    if "columns" in x:
        assert set(x["columns"]) == set(y["columns"]), x.name
        for name in x["columns"]:
            left, right = x[f"columns/{name}"], y[f"columns/{name}"]
            counts[name, fit_state] += 1
            assert set(left) == set(right) == set(COLUMN_FIELDS), left.name
            if statuses == ("converged", "converged"):
                for field in COLUMN_FIELDS:
                    stats[name][f"absolute_{field}_difference"].append(absolute_difference(left, right, field))
    if "sif_products" in x:
        assert set(x["sif_products"]) == set(y["sif_products"]), x.name
        for window in x["sif_products"]:
            name = f"{window}/sif"
            left, right = x[f"sif_products/{window}"], y[f"sif_products/{window}"]
            fields = set(left)
            assert fields == set(right), left.name
            requested, usable = (tuple(int(g[field][()]) for g in (left, right)) for field in ("requested", "usable"))
            reason = tuple(g["reason"].asstr()[()] for g in (left, right))
            for field, pair in (("requested", requested), ("usable", usable), ("reason", reason)):
                counts[name, f"{field}_{pair[0]}_vs_{pair[1]}"] += 1
            if "reference_pixel" in fields:
                assert left["reference_pixel"][()] == right["reference_pixel"][()], left.name
            if usable == (1, 1):
                assert statuses == ("converged", "converged"), left.name
                for field in SIF_FIELDS:
                    if field in fields:
                        stats[name][f"absolute_{field}_difference"].append(absolute_difference(left, right, field))


def compare_ratio(x, y, name, counts, stats):
    assert set(x) == set(y), x.name
    assert x["status"].shape == y["status"].shape == (1,), (x.name, "expected one ratio per sounding")
    statuses = tuple(g["status"].asstr()[0] for g in (x, y))
    counts[name, "status_{}_vs_{}".format(*statuses)] += 1
    for operand in ("numerator", "denominator"):
        pair = tuple(g[f"{operand}_status"].asstr()[0] for g in (x, y))
        counts[name, f"{operand}_status_{pair[0]}_vs_{pair[1]}"] += 1
        field = f"{operand}_column"
        left, right = (float(g[field][0]) for g in (x, y))
        finite = tuple(bool(np.isfinite(v)) for v in (left, right))
        counts[name, f"{field}_finite_{int(finite[0])}_vs_{int(finite[1])}"] += 1
        for status, operand_status, valid in zip(statuses, pair, finite):
            assert status != "ok" or (operand_status == "converged" and valid), (x.name, operand, statuses, pair, finite)
        if pair == ("converged", "converged") and all(finite):
            stats[f"absolute_{field}_difference"].append(abs(left-right))
    if statuses == ("ok", "ok"):
        stats["absolute_ratio_difference"].append(absolute_difference(x, y, "value"))
        stats["absolute_ratio_sigma_difference"].append(absolute_difference(x, y, "sigma"))


def compare_chunk(job):
    first, second, indices = job
    stats = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    with h5py.File(first) as cpu, h5py.File(second) as gpu:
        ids = cpu["prior_audit/sounding_ids"][indices.start-1:indices.stop-1]
        for index, sounding in zip(indices, ids):
            key = f"soundings/{index}"
            a, b = cpu[key], gpu[key]
            for attr in ("sounding_id", "frame", "footprint", "status", "quality_flag", "is_fire"):
                assert a.attrs[attr] == b.attrs[attr], (key, attr)
            assert a.attrs["sounding_id"] == sounding, (key, sounding, a.attrs["sounding_id"])
            counts["preparation", f"status_{a.attrs['status'].decode()}"] += 1
            assert set(a) == set(b), key
            clouds = a["cloud_screen"], b["cloud_screen"]
            x, y = (g["category"][0] for g in clouds)
            counts["cloud_screen", f"category_{x}_vs_{y}"] += 1
            x, y = (g["status"].asstr()[0] for g in clouds)
            counts["cloud_screen", f"status_{x}_vs_{y}"] += 1
            for window in set(a) - {"cloud_screen", "column_ratios"}:
                assert set(a[window]) == set(b[window]) == {"1"}, (sounding, window)
                x, y = a[window]["1"], b[window]["1"]
                s, t = x.attrs["status"].decode(), y.attrs["status"].decode()
                counts[window, f"fit_{s}_vs_{t}"] += 1
                compare_window(x, y, stats[window])
                compare_fit_products(x, y, (s, t), counts, stats)
            assert set(a["column_ratios"]) == set(b["column_ratios"])
            for ratio in a["column_ratios"]:
                x, y = a["column_ratios"][ratio], b["column_ratios"][ratio]
                compare_ratio(x, y, ratio, counts, stats[ratio])
    return counts, {(band, metric): vals for band, metrics in stats.items() for metric, vals in metrics.items()}


def compare(first, second, output, workers=1, compare_revisions=False):
    with h5py.File(first) as a, h5py.File(second) as b:
        size = check_inputs(a, b, compare_revisions)
    jobs = ((first, second, range(i,min(i+400,size+1))) for i in range(1,size+1,400))
    counts, values = Counter(), defaultdict(list)
    with Pool(workers) as pool:
        for batch_counts, batch_values in pool.imap_unordered(compare_chunk, jobs):
            counts.update(batch_counts)
            for key, batch in batch_values.items():
                values[key].extend(batch)
    with open(output, "w") as f:
        writer = csv.writer(f)
        writer.writerow(["product","metric","pairs","p50","p95","max"])
        for key, count in sorted(counts.items()):
            writer.writerow([*key, count, "", "", ""])
        for key, vals in sorted(values.items()):
            writer.writerow([*key,len(vals),*np.percentile(vals,[50,95,100])])
    print("sounding slots", size, "results", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--compare-revisions", action="store_true",
                        help="allow a different IMAPDOAS source hash while requiring identical science inputs and dependency hashes")
    args = parser.parse_args()
    compare(args.first,args.second,args.output,args.workers,args.compare_revisions)
