"""Regenerate the three tutorial figures from the runs in docs/src/index.md."""
from pathlib import Path
import sys
try:
    import tomllib
except ImportError:
    import tomli as tomllib

import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "src/assets"
EXAMPLES = DOCS.parent / "examples"
INK, TEAL, RUST = "#193451", "#00837e", "#af471f"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#95aabc",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.formatter.useoffset": False})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def spectrum(path, group, title, subtitle, scale, units):
    with Dataset(EXAMPLES / path) as ds:
        assert ds.product_qa == "passed"
        def row(name):
            return ds[group + "__" + name][0].filled(np.nan)
        use = ds[group + "__mask"][0] == 1
        x, fit, residual = (row(key)[use] for key in ("detector_nm", "modeled", "residual"))
    fig, (ax, difference) = plt.subplots(2, 1, figsize=(9, 4.25), sharex=True,
                                       gridspec_kw={"height_ratios": [2.35, 1], "hspace": 0.14})
    ax.text(0, 1.32, title, transform=ax.transAxes, fontsize=16, weight="bold")
    ax.text(0, 1.14, subtitle, transform=ax.transAxes, color="#46617c")
    ax.plot(x, fit, color=TEAL, lw=2.5, label="Fit")
    ax.plot(x, fit + residual, "o", ms=4.6, mec=INK, mfc="white", label="Observation")
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.02, 1.06))
    ax.set_ylabel("Normalized radiance")
    difference.axhline(0, color="#8193a2", lw=1)
    difference.plot(x, residual * scale, "o-", lw=1.2, ms=3.4, color=RUST)
    limit = 1.2 * np.max(np.abs(residual)) * scale
    difference.set_ylim(-limit, limit)
    difference.set_ylabel("Residual\n" + units)
    difference.set_xlabel("Vacuum wavelength (nm)")
    for axis in (ax, difference):
        axis.margins(x=0.016, y=0.1)
        axis.grid(axis="y", color="#e0e8ed", lw=0.8)
        axis.set_axisbelow(True)
    save(fig, group + ".png")


def two_gases(path):
    with open(path, "rb") as stream:
        data = tomllib.load(stream)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    for ax, matrix, title, cmap, limits in [
        (axes[0], np.array(data["covariance"]) * 1000, "Posterior covariance  (×10⁻³)", "RdBu", (-2, 2)),
        (axes[1], np.array(data["kernel"]), "Averaging kernel", "BuGn", (0, 1)),
    ]:
        ax.imshow(matrix, cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set_title(title, pad=14, weight="bold", fontsize=12)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.3f}".replace("-", "−"), ha="center", va="center",
                    fontsize=15, color="white" if abs(value) > 0.55 * limits[1] else INK)
        ax.set_xticks([0, 1], ["CO₂", "CH₄"])
        ax.set_yticks([0, 1], ["CO₂", "CH₄"])
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
    save(fig, "two-gases.png")


if __name__ == "__main__":
    spectrum("spectroscopy/result.nc", "co2", "CO₂ absorption in a two-layer atmosphere",
             "Synthetic spectrum   /   no added noise", 1e9, "(×10⁻⁹)")
    spectrum("oco2/result_cpu.nc", "w758", "Fitting a measured OCO-2 spectrum",
             "Orbit 58704a   ·   Frame 5305   ·   Footprint 4", 1e3, "(×10⁻³)")
    two_gases(sys.argv[1])
