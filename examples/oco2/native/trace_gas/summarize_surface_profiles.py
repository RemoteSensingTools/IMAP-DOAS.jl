"""Match weak CO₂ profile fits to labelled native soundings and plot paired differences."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from plot_profiles import plot_profiles
from plot_vertical_profiles import plot_vertical_profiles


MODELS = ("column", "layers", "eof", "layers_tight", "eof_tight")
SURFACES = ("forest", "shrubland", "savanna/grassland", "cropland", "barren")
VALUES = ("common_rms_sigma", "reduced_chi2", "total_dofs", "co2_dofs", "xco2_ppm",
          "xco2_sigma_ppm")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def match_profiles(directory, sample):
    catalog = {row["sounding_id"]: row for row in read_csv(sample)}
    fits = defaultdict(dict)
    for row in read_csv(directory / "summary.csv"):
        sounding, model = row["sounding_id"], row["model"]
        if sounding not in catalog or model in fits[sounding]:
            raise ValueError(f"Unexpected or duplicate fit {sounding}/{model}")
        for field in ("frame", "footprint"):
            if row[field] != catalog[sounding][field]:
                raise ValueError(f"Misaligned {field} for sounding {sounding}")
        fits[sounding][model] = row
    if fits.keys() != catalog.keys() or any(set(rows) != set(MODELS) for rows in fits.values()):
        raise ValueError("Expected all five fits for each sounding in the surface sample")

    profiles = defaultdict(dict)
    for row in read_csv(directory / "vertical_profiles.csv"):
        key = row["sounding_id"], row["model"]
        profiles[key][float(row["pressure_hpa"])] = float(row["posterior_vmr_ppm"])

    def max_vmr_change(sounding, model, reference):
        trial, base = (profiles[(sounding, variant)] for variant in (model, reference))
        if trial and base and trial.keys() != base.keys():
            raise ValueError(f"Physical pressure-grid mismatch for {sounding}/{model}")
        return max((abs(trial[p] - base[p]) for p in trial.keys() & base.keys()),
                   default=float("nan"))

    paired = []
    for sounding, anchor in catalog.items():
        variants = fits[sounding]
        column = variants["column"]
        channels = column["common_channels"]
        row = {key: anchor[key] for key in ("orbit", "sounding_id", "frame", "footprint", "class")}
        row["common_channels"] = int(channels)
        for model in MODELS:
            fit = variants[model]
            if fit["channels"] != channels or fit["common_channels"] != channels:
                raise ValueError(f"Detector mismatch for {sounding}/{model}")
            row[f"{model}_status"] = fit["status"]
            for metric in VALUES:
                row[f"{model}_{metric}"] = float(fit[metric])
            if model == "column":
                continue
            rms, rms_ref = (float(item["common_rms_sigma"]) for item in (fit, column))
            row[f"{model}_rms_change_pct"] = 100 * (rms / rms_ref - 1)
            for metric in ("co2_dofs", "xco2_ppm", "xco2_sigma_ppm"):
                row[f"{model}_{metric}_change"] = float(fit[metric]) - float(column[metric])
            row[f"{model}_max_vmr_change_ppm"] = max_vmr_change(sounding, model, "column")
        for model in ("layers", "eof"):
            tighter = f"{model}_tight"
            for metric in VALUES:
                row[f"{tighter}_minus_baseline_{metric}"] = (
                    row[f"{tighter}_{metric}"] - row[f"{model}_{metric}"]
                )
            row[f"{tighter}_minus_baseline_max_vmr_change_ppm"] = max_vmr_change(
                sounding, tighter, model
            )
        paired.append(row)
    return paired


def summarize(paired):
    rows = []
    for surface in ("all", *SURFACES):
        selected = [row for row in paired if surface == "all" or row["class"] == surface]
        for model in MODELS:
            subset = [row for row in selected if row[f"{model}_status"] == "converged"]
            outcome = {"class": surface, "model": model, "attempted": len(selected),
                       "converged": len(subset)}
            for metric in VALUES:
                outcome[f"median_{metric}"] = median(row[f"{model}_{metric}"] for row in subset)
            for metric in ("rms_change_pct", "co2_dofs_change", "xco2_ppm_change",
                           "xco2_sigma_ppm_change", "max_vmr_change_ppm"):
                outcome[f"median_{metric}"] = median(
                    row[f"{model}_{metric}"] for row in subset
                ) if model != "column" else 0
            rows.append(outcome)
    return rows


def plot_surface_contrasts(paired, output):
    markers = (
        ("layers", "Three layers", "#a7412c", "o"),
        ("eof", "Two EOFs", "#6d509e", "s"),
        ("layers_tight", "Three layers · tighter", "#a7412c", "^"),
        ("eof_tight", "Two EOFs · tighter", "#6d509e", "D"),
    )
    metrics = (
        ("rms_change_pct", "Residual RMS change (%)"),
        ("xco2_ppm_change", "XCO₂ change (ppm)"),
        ("co2_dofs_change", "CO₂ degrees of freedom added"),
        ("xco2_sigma_ppm_change", "Formal XCO₂ 1σ change (ppm)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.3))
    for ax, (metric, label) in zip(axes.flat, metrics):
        for index, (model, name, color, marker) in enumerate(markers):
            for i, surface in enumerate(SURFACES):
                values = [row[f"{model}_{metric}"] for row in paired if row["class"] == surface]
                center = i + (index - 1.5) * 0.17
                ax.scatter(center + np.linspace(-0.045, 0.045, len(values)), values,
                           c=color, s=23, marker=marker, alpha=0.34)
                ax.scatter(center, median(values), c=color, s=56, marker=marker,
                           edgecolor="white", linewidth=0.75, label=name if i == 0 else None)
        ax.axhline(0, color="#67737d", lw=0.8)
        ax.set_xticks(range(len(SURFACES)),
                      ["Forest", "Shrubland", "Savanna/\ngrassland", "Cropland", "Barren"])
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#dbe1e6", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, frameon=False)
    fig.suptitle("OCO-2 weak CO₂ · paired changes from the uniform-column fit\n"
                 "Faint points are individual soundings. Solid points are surface medians.")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(output, dpi=195)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="comparison directory from compare_profiles.jl")
    parser.add_argument("sample", type=Path, help="surface_sample.csv")
    args = parser.parse_args()
    paired = match_profiles(args.directory, args.sample)
    write_csv(args.directory / "paired.csv", paired)
    write_csv(args.directory / "surface_summary.csv", summarize(paired))
    plot_surface_contrasts(paired, args.directory / "surface_contrasts.png")
    example = max(paired, key=lambda row: abs(row["layers_xco2_ppm_change"]))["sounding_id"]
    plot_profiles(args.directory / "spectra.csv", example, args.directory / "example_spectra.png")
    plot_vertical_profiles(args.directory / "vertical_profiles.csv", example,
                           args.directory / "example_profiles.png")
