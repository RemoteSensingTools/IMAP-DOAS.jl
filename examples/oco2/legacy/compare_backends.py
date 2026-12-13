"""Compare four-window retrievals on the same observations, pixels and physics."""
import argparse
import csv
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # examples/imapdoas_product.py
from imapdoas_product import Product  # noqa: E402


COLUMN_FIELDS = ("dry_air_column", "dry_mole_fraction", "reference_vertical_column",
                 "sigma", "vertical_column", "vertical_column_sigma", "averaging_kernel")
SIF_FIELDS = ("amplitude", "sigma", "relative_amplitude", "relative_sigma", "sigma_legacy", "continuum")
PRODUCTS = None  # the two products, opened once per worker process (`open_products`)


def check_inputs(a, b, compare_revisions):
    hashes = {k for k in a.attrs if k.endswith("sha256")}
    assert hashes == {k for k in b.attrs if k.endswith("sha256")}
    if compare_revisions:
        hashes.remove("imapdoas_source_sha256")
    for key in hashes | {"precision", "native_fixed_inputs_toml", "oco_settings_toml"}:
        assert np.array_equal(a.attrs[key], b.attrs[key]), key
    for product in (a, b):
        assert product.attrs["spectra_policy"].startswith("all"), (str(product.path), "keeps no spectra")
    ids = a["sounding_id"]
    assert np.array_equal(ids, b["sounding_id"])
    assert len(np.unique(ids)) == len(ids)
    return len(ids)


def compare_window(x, y, stats):
    name = f"{x.group}/{x.row}"
    assert np.array_equal(x.names, y.names), (name, "names")
    for field in ("detector_pixel", "mask", "detector_flag", "detector_usable"):
        assert np.array_equal(x.pixels(field), y.pixels(field)), (name, field)
    for field in ("detector_nm", "radiance", "noise_sigma", "noise_sigma_nominal"):
        assert np.array_equal(x.pixels(field), y.pixels(field), equal_nan=True), (name, field)
    for field in ("radiance_scale_photons", "surface_pressure_hpa", "h2o_anchor_kg_m2"):
        assert np.array_equal(x[field], y[field], equal_nan=True), (name, field)
    if x.status != y.status or x.status != "converged":
        return
    mask = x.pixels("mask").astype(bool)
    left, right = x.pixels("modeled"), y.pixels("modeled")
    assert left.shape == right.shape == mask.shape, (name, "modeled spectra shape")
    delta = (left-right)[mask] / x.pixels("noise_sigma")[mask]
    assert delta.size and np.isfinite(delta).all(), (name, "converged spectra")
    stats["spectral_rms_in_noise"].append(np.sqrt(np.mean(delta**2)))
    stats["peak_channel_in_noise"].append(np.max(np.abs(delta)))
    cov, other_cov = x.covariance, y.covariance
    state, other_state = x.state, y.state
    assert state.shape == other_state.shape and cov.shape == other_cov.shape == (state.size, state.size), name
    variance, other_variance = np.diag(cov), np.diag(other_cov)
    assert all(np.isfinite(a).all() for a in (state, other_state, cov, other_cov)), (name, "converged posterior")
    assert (variance >= 0).all() and (other_variance >= 0).all(), (name, "posterior variances")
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
    stats["peak_averaging_kernel_difference"].append(
        absolute_difference(x.averaging_kernel, y.averaging_kernel, (name, "averaging_kernel")))
    stats["absolute_chi2_difference"].append(absolute_difference(x["chi2"], y["chi2"], (name, "chi2")))
    if "chi2_nminus1" in x:
        stats["absolute_chi2_nminus1_difference"].append(
            absolute_difference(x["chi2_nminus1"], y["chi2_nminus1"], (name, "chi2_nminus1")))


def absolute_difference(left, right, label):
    left, right = np.asarray(left), np.asarray(right)
    assert left.shape == right.shape and left.size, (label, left.shape, right.shape)
    assert np.isfinite(left).all() and np.isfinite(right).all(), (label, "nonfinite eligible quantity")
    if "sigma" in label[-1]:
        assert (left >= 0).all() and (right >= 0).all(), (label, "negative uncertainty")
    return np.max(np.abs(left-right))


def column_values(fit, field, k):
    """Column product `k` of a fit; its averaging kernel over the fitted states."""
    if field == "averaging_kernel":
        return fit["column_averaging_kernel"][k][fit.fitted]
    return fit[f"column_{field}"][k]


def compare_fit_products(x, y, statuses, counts, stats):
    fit_state = "fit_{}_vs_{}".format(*statuses)
    if "column_products" in x:
        for k, name in enumerate(x.static("column_products")):
            counts[name, fit_state] += 1
            if statuses == ("converged", "converged"):
                for field in COLUMN_FIELDS:
                    stats[name][f"absolute_{field}_difference"].append(absolute_difference(
                        column_values(x, field, k), column_values(y, field, k), (x.group, x.row, name, field)))
    for k, window in enumerate(x.static("windows")):
        name = f"{window}/sif"
        requested, usable = (tuple(int(g[f"sif_{field}"][k]) for g in (x, y)) for field in ("requested", "usable"))
        meanings = x.product.meanings(f"{x.group}__sif_reason")
        reason = tuple(meanings[g["sif_reason"][k]] for g in (x, y))
        for field, pair in (("requested", requested), ("usable", usable), ("reason", reason)):
            counts[name, f"{field}_{pair[0]}_vs_{pair[1]}"] += 1
        if "sif_reference_pixel" in x:
            assert x["sif_reference_pixel"][k] == y["sif_reference_pixel"][k], (x.group, x.row, window)
        if usable == (1, 1):
            assert statuses == ("converged", "converged"), (x.group, x.row, window)
            for field in SIF_FIELDS:
                if f"sif_{field}" in x:
                    stats[name][f"absolute_{field}_difference"].append(absolute_difference(
                        x[f"sif_{field}"][k], y[f"sif_{field}"][k], (x.group, x.row, window, field)))


def compare_ratio(a, b, index, name, counts, stats):
    prefix = f"column_ratios__{name}__"
    statuses = tuple(p.label(prefix + "status", index) for p in (a, b))
    counts[name, "status_{}_vs_{}".format(*statuses)] += 1
    for operand in ("numerator", "denominator"):
        pair = tuple(p.label(f"{prefix}{operand}_status", index) for p in (a, b))
        counts[name, f"{operand}_status_{pair[0]}_vs_{pair[1]}"] += 1
        field = f"{operand}_column"
        left, right = (float(p[prefix + field][index]) for p in (a, b))
        finite = tuple(bool(np.isfinite(v)) for v in (left, right))
        counts[name, f"{field}_finite_{int(finite[0])}_vs_{int(finite[1])}"] += 1
        for status, operand_status, valid in zip(statuses, pair, finite):
            assert status != "ok" or (operand_status == "converged" and valid), (name, index, operand, statuses, pair, finite)
        if pair == ("converged", "converged") and all(finite):
            stats[f"absolute_{field}_difference"].append(abs(left-right))
    if statuses == ("ok", "ok"):
        stats["absolute_ratio_difference"].append(
            absolute_difference(a[prefix + "value"][index], b[prefix + "value"][index], (name, index, "value")))
        stats["absolute_ratio_sigma_difference"].append(
            absolute_difference(a[prefix + "sigma"][index], b[prefix + "sigma"][index], (name, index, "sigma")))


def cloud_category(product, index):
    """The IDP cloud category of the stored cloud class (`idp_category_values`)."""
    return int(product.dataset["cloud_screen__category"].idp_category_values[product["cloud_screen__category"][index]])


def open_products(first, second):
    global PRODUCTS
    PRODUCTS = Product(first), Product(second)


def compare_chunk(indices):
    cpu, gpu = PRODUCTS
    stats = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    ratios = sorted(name.split("__")[1] for name in cpu.dataset.variables
                    if name.startswith("column_ratios__") and name.endswith("__status"))
    for index in indices:
        for attr in ("sounding_id", "frame", "footprint", "status", "quality_flag", "is_fire"):
            assert cpu[attr][index] == gpu[attr][index], (index, attr)
        counts["preparation", f"status_{cpu.label('status', index)}"] += 1
        x, y = (cloud_category(p, index) for p in (cpu, gpu))
        counts["cloud_screen", f"category_{x}_vs_{y}"] += 1
        x, y = (p.label("cloud_screen__status", index) for p in (cpu, gpu))
        counts["cloud_screen", f"status_{x}_vs_{y}"] += 1
        for window in cpu.fit_groups:
            x, y = cpu.fit(index, window), gpu.fit(index, window)
            assert (x is None) == (y is None), (int(cpu["sounding_id"][index]), window)
            if x is None:
                continue
            s, t = x.status, y.status
            counts[window, f"fit_{s}_vs_{t}"] += 1
            compare_window(x, y, stats[window])
            compare_fit_products(x, y, (s, t), counts, stats)
        for ratio in ratios:
            present = tuple(p.label(f"column_ratios__{ratio}__status", index) is not None for p in (cpu, gpu))
            assert present[0] == present[1], (index, ratio)
            if present[0]:
                compare_ratio(cpu, gpu, index, ratio, counts, stats[ratio])
    return counts, {(band, metric): vals for band, metrics in stats.items() for metric, vals in metrics.items()}


def compare(first, second, output, workers=1, compare_revisions=False):
    with Product(first) as a, Product(second) as b:
        size = check_inputs(a, b, compare_revisions)
    jobs = (range(i, min(i+400, size)) for i in range(0, size, 400))
    counts, values = Counter(), defaultdict(list)
    with Pool(workers, initializer=open_products, initargs=(first, second)) as pool:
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
