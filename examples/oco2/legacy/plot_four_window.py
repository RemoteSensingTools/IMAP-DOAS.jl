"""Plot native spectral fits and their radiance residuals on the same sounding."""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # examples/imapdoas_product.py
from imapdoas_product import Product  # noqa: E402


WINDOWS = {
    "fluorescence_757nm": "IDP 757 nm fluorescence window",
    "fluorescence_771nm": "IDP 771 nm fluorescence window",
    "weak_co2_band": "Weak CO₂",
    "strong_co2_band": "Strong CO₂",
    "w758": "758 nm radiance window",
    "w770": "770 nm radiance window",
}


def window_panels(product, index):
    """Split joint native fits at their windows' detector blocks and retain each radiance scale."""
    panels = []
    for group in product.fit_groups:
        fit = product.fit(index, group)
        if fit is None:
            continue
        if "radiance" not in fit:
            raise ValueError(f"{product.path} keeps no spectra (product.spectra = \"all\")")
        starts, sizes = fit.static("window_pixel_start"), fit["window_channel_count"].astype(int)
        for name, start, size, scale in zip(fit.static("windows"), starts, sizes, fit["radiance_scale_photons"]):
            if np.isfinite(scale):
                panels.append((name, fit, slice(start, start+size), scale))
    order = {name: i for i, name in enumerate(WINDOWS)}
    return sorted(panels, key=lambda panel: (order.get(panel[0],len(order)), panel[0]))


def plot_fit(product, sounding_id, destination):
    # L1B measures one polarization. For photons per μm to mW per nm,
    # the two unit-prefix conversions cancel, leaving the photon energy.
    h, c = 6.62607015e-34, 299792458
    with Product(product) as file:
        positions = np.flatnonzero(file["sounding_id"] == sounding_id)
        if len(positions) != 1:
            raise ValueError(f"sounding {sounding_id} absent or ambiguous")
        windows = window_panels(file, positions.item())
        if not windows:
            raise ValueError(f"sounding {sounding_id} has no native spectral fits")
        columns = min(2,len(windows))
        rows = (len(windows)+columns-1)//columns
        fig = plt.figure(figsize=(6*columns, 4.3*rows+0.2), constrained_layout=True)
        panels = fig.add_gridspec(rows, columns)
        for i, (window, fit, channels, scale) in enumerate(windows):
            wave, mask = fit["detector_nm"][channels], fit["mask"][channels].astype(bool)
            factor = scale * h*c / (wave * 1e-9)
            obs = np.where(mask,fit["radiance"][channels] * factor,np.nan)
            pred = np.where(mask,fit["modeled"][channels] * factor,np.nan)
            nominal = "noise_sigma_nominal" in fit and np.any(np.isfinite(fit["noise_sigma_nominal"][channels]))
            sigma = fit["noise_sigma_nominal" if nominal else "noise_sigma"][channels]
            noise = np.where(mask,sigma*factor,np.nan)
            axes = panels[i//columns, i%columns].subgridspec(2, 1, height_ratios=(2.25, 1), hspace=0.04)
            top = fig.add_subplot(axes[0])
            lower = fig.add_subplot(axes[1], sharex=top)
            top.plot(wave, pred, color="#bd4c20", lw=1.3, label="Model")
            top.plot(wave, obs, ".", color="#142c4a", ms=2.9, label="L1B")
            status = fit.status
            title = WINDOWS.get(window, window)
            if status != "converged":
                title = f"{title} ({status})"
            top.set_title(title, loc="left", weight="bold")
            top.set_ylabel("Radiance")
            top.tick_params(labelbottom=False)
            lower.fill_between(wave, -noise, noise, color="#c8dfeb", label="±1σ L1B noise" if nominal else "±1σ fit noise")
            lower.axhline(0, color="#637078", lw=0.65)
            lower.plot(wave, obs-pred, color="#142c4a", lw=0.8, marker=".", ms=2)
            lower.set(xlabel="Wavelength (nm)", ylabel="L1B − model")
            if i == 0:
                top.legend(loc="best", ncol=2, fontsize=8)
                lower.legend(loc="best", fontsize=8)
            for ax in (top, lower):
                ax.ticklabel_format(axis="x",useOffset=False)
                ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"OCO sounding {sounding_id}  ·  Single-polarization radiance (mW m⁻² sr⁻¹ nm⁻¹)", fontsize=13)
    fig.savefig(destination.with_suffix(".png"), dpi=175)
    fig.savefig(destination.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("product",type=Path)
    cli.add_argument("sounding_id",type=int)
    cli.add_argument("destination",type=Path,help="file stem for PNG and PDF")
    args = cli.parse_args()
    plot_fit(args.product,args.sounding_id,args.destination)
