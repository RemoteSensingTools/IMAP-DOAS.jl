"""Plot one native sounding from compare_profiles.jl's spectra.csv."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_profiles(spectra, sounding_id, output):
    styles = {
        "column": ("Column", "#17678b", "-"),
        "layers": ("Three layers", "#bb4b34", "--"),
        "eof": ("Two EOFs", "#8261a9", ":"),
        "layers_tight": ("Three layers · tighter", "#9c201e", "-."),
        "eof_tight": ("Two EOFs · tighter", "#593282", "-."),
    }
    series = {model: [] for model in styles}
    with Path(spectra).open() as source:
        for row in csv.DictReader(source):
            if row["sounding_id"] == sounding_id:
                series[row["model"]].append(row)
    if not all(series[model] for model in ("column", "layers", "eof")):
        raise ValueError(f"No complete profile comparison for sounding {sounding_id}")

    def numbers(rows, field):
        return np.array([float(row[field]) for row in rows])

    wavelength = numbers(series["column"], "wavelength_nm")
    used = np.array([row["used"] == "true" for row in series["column"]])
    measured = np.where(used, numbers(series["column"], "measured_mw"), np.nan)
    noise = np.where(used, numbers(series["column"], "noise_mw"), np.nan)
    fig, (ax, residual) = plt.subplots(
        2, 1, figsize=(11, 6.6), height_ratios=(1.6, 1), sharex=True,
        layout="constrained",
    )
    ax.fill_between(wavelength, measured - noise, measured + noise,
                    color="#d3dee7", label="L1B ±1σ")
    ax.plot(wavelength, measured, ".", color="#222222", ms=2.2, label="L1B")
    residual.fill_between(wavelength, -noise, noise, color="#d3dee7",
                          label="±1σ L1B noise")
    residual.axhline(0, color="#76828d", lw=0.8)
    for model, rows in series.items():
        if not rows:
            continue
        label, color, style = styles[model]
        if not np.array_equal(wavelength, numbers(rows, "wavelength_nm")):
            raise ValueError(f"Mismatched wavelengths for {model}")
        if not np.array_equal(used, [row["used"] == "true" for row in rows]):
            raise ValueError(f"Mismatched detector mask for {model}")
        for pane, field in ((ax, "modeled_mw"), (residual, "residual_mw")):
            pane.plot(wavelength, np.where(used, numbers(rows, field), np.nan),
                      color=color, linestyle=style, lw=1.15, label=label)
    units = "mW m⁻² sr⁻¹ nm⁻¹"
    ax.set(title=f"OCO-2 weak CO₂ · sounding {sounding_id}",
           ylabel=f"Spectral radiance\n({units})")
    residual.set(xlabel="Calibrated detector wavelength (nm)",
                 ylabel=f"L1B − modeled\n({units})")
    ax.legend(ncols=4, loc="lower left", fontsize=9, frameon=False)
    residual.legend(ncols=4, loc="upper left", fontsize=9, frameon=False)
    for pane in (ax, residual):
        pane.set_axisbelow(True)
        pane.grid(axis="y", linewidth=0.55, color="#dbe1e6")
        pane.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectra", help="spectra.csv from compare_profiles.jl")
    parser.add_argument("sounding_id", help="full OCO-2 sounding ID")
    parser.add_argument("output", help="new plot filename")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("choose a new plot filename")
    plot_profiles(args.spectra, args.sounding_id, args.output)
