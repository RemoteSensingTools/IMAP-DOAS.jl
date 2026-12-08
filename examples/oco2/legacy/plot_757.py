"""Plot measured radiance and the two residual series for a matched sounding."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_sounding(spectrum_file, sounding_id, output, nominal_nm=None):
    spectra = np.genfromtxt(spectrum_file, delimiter=",", names=True, dtype=None, encoding=None)
    sounding = spectra[spectra["sounding_id"] == sounding_id]
    if not sounding.size or not np.any(sounding["common"]):
        raise ValueError(f"no common detectors for sounding {sounding_id}")
    wavelength = sounding["wavelength_nm"]
    used = sounding["used"].astype(bool)
    common = sounding["common"].astype(bool)
    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(9.2, 6), height_ratios=(1.55, 1), layout="constrained"
    )
    window = f" · {nominal_nm} nm window" if nominal_nm is not None else ""
    fig.suptitle(f"OCO-2 orbit 58704a{window} · sounding {sounding_id}", x=0.04, ha="left", weight="bold")
    top.errorbar(wavelength[used], sounding["measured_mw"][used], yerr=sounding["noise_mw"][used],
                 fmt=".", color="#222222", elinewidth=0.65, capsize=0, label="L1B measurement ±1σ", zorder=3)
    top.plot(wavelength, sounding["modeled_mw"], color="#005f87", lw=1.5, label=f"IMAP-DOAS.jl · {used.sum()} detectors")
    top.plot(wavelength[common], sounding["idp_modeled_mw"][common], color="#b93f32", lw=1.2,
             linestyle="--", label="Official B11.2 IDP")
    top.set_ylabel("Spectral radiance\n(mW m$^{-2}$ sr$^{-1}$ nm$^{-1}$)")
    top.legend(loc="best", frameon=False, fontsize=9, ncols=2)
    noise = sounding["noise_mw"]
    bottom.fill_between(wavelength, -noise, noise, color="#d9e3ec", label="±1σ L1B noise")
    bottom.axhline(0, color="#8b959f", lw=0.7)
    bottom.plot(wavelength, sounding["julia_residual_mw"], ".-", color="#005f87", lw=1,
                markersize=3, label="L1B − IMAP-DOAS.jl")
    bottom.plot(wavelength[common], sounding["idp_residual_mw"][common], ".--", color="#b93f32", lw=1,
                markersize=3, label="L1B − IDP")
    bottom.set_ylabel("Radiance residual\n(mW m$^{-2}$ sr$^{-1}$ nm$^{-1}$)")
    bottom.set_xlabel("Calibrated detector wavelength (nm)")
    bottom.legend(loc="best", frameon=False, fontsize=9, ncols=3)
    for axis in (top, bottom):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="#d9e1e7", linewidth=0.5, alpha=0.7)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=185)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectrum_file", type=Path)
    parser.add_argument("sounding_id", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nominal-nm", type=int)
    args = parser.parse_args()
    plot_sounding(args.spectrum_file, args.sounding_id, args.output, args.nominal_nm)
