"""Plot dry CO₂ VMR and marginal 1σ on native pressures for a matched sounding."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_vertical_profiles(profiles, sounding_id, output):
    styles = {
        "column": ("Uniform column", "#17678b", "-"),
        "layers": ("Three layers", "#bb4b34", "--"),
        "eof": ("Two EOFs", "#8261a9", ":"),
        "layers_tight": ("Three layers · tighter", "#9c201e", "-."),
        "eof_tight": ("Two EOFs · tighter", "#593282", "-."),
    }
    rows = {model: [] for model in styles}
    with Path(profiles).open() as source:
        for row in csv.DictReader(source):
            if row["sounding_id"] == sounding_id:
                rows[row["model"]].append(
                    tuple(float(row[key]) for key in (
                        "pressure_hpa", "reference_vmr_ppm", "posterior_vmr_ppm", "sigma_vmr_ppm",
                    ))
                )
    if not all(rows[model] for model in ("column", "layers", "eof")):
        raise ValueError(f"No complete vertical profile comparison for sounding {sounding_id}")

    datasets = {model: np.asarray(sorted(values)) for model, values in rows.items() if values}
    pressure, reference = datasets["column"][:, :2].T
    fig, ax = plt.subplots(figsize=(7.0, 6.5), layout="constrained")
    ax.plot(reference, pressure, color="#596575", lw=1.2, linestyle="-.", label="Reference VMR")
    for model, (label, color, linestyle) in styles.items():
        if model not in datasets:
            continue
        values = datasets[model]
        if not np.array_equal(values[:, :2], datasets["column"][:, :2]):
            raise ValueError(f"Mismatched pressures or reference VMR for {model}")
        vmr, sigma = values[:, 2:].T
        ax.fill_betweenx(pressure, vmr-sigma, vmr+sigma, color=color, alpha=0.15)
        ax.plot(vmr, pressure, color=color, linestyle=linestyle, lw=2.1, label=label)

    ax.set(title=f"OCO-2 weak CO₂ · sounding {sounding_id}\nPosterior profiles with marginal ±1σ",
           xlabel="Dry-air CO₂ mole fraction (ppm)", ylabel="Pressure (hPa)")
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(linewidth=0.6, color="#dce2e7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.savefig(output, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", help="vertical_profiles.csv from compare_profiles.jl")
    parser.add_argument("sounding_id", help="full OCO-2 sounding ID")
    parser.add_argument("output", help="new plot filename")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("choose a new plot filename")
    plot_vertical_profiles(args.profiles, args.sounding_id, args.output)
