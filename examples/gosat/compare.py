#!/usr/bin/env python3
"""Validate the prepared GOSAT fixture against ACOS L1B and upstream L2."""
import argparse
import csv
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # examples/imapdoas_product.py
from imapdoas_product import Product  # noqa: E402

RADIANCE = "SoundingSpectra/radiance_o2"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def as_text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def check_coadd(expected_folder, raw, sounding, frame, pixels):
    path = expected_folder / f"l2_{sounding}.h5"
    with h5py.File(path) as upstream:
        check(int(upstream["RetrievalHeader/sounding_id_reference"][0]) == sounding,
              f"Upstream product has the wrong sounding ID: {path}")
        spectra = upstream["SpectralParameters"]
        if "sample_indexes" not in spectra:
            return 0
        selected = (spectra["wavenumber"][0] > 12800) & (spectra["wavenumber"][0] < 13300)
        native = spectra["sample_indexes"][0][selected]
        y = spectra["measured_radiance"][0][selected]
        targets = np.isin(native, pixels)
        check(np.array_equal(np.sort(native[targets]), np.sort(pixels)), "Upstream L2 lacks some selected A-band pixels")
        raw_pair = np.asarray(raw[RADIANCE][frame], dtype=np.float64)
        check(np.array_equal(raw_pair[:, native[targets] - 1].mean(axis=0), y[targets]),
              f"Upstream coadd disagrees with ACOS calibrated P/S radiances for {sounding}")
        return int(targets.sum())


def check_ils(static, window):
    """Recreate the ACOS table interpolation and trapezoid weights for three pixels."""
    fields = static["Instrument/ILS/ILS_1"]
    nodes, deltas, responses = (fields[key][:] for key in ("wavenumber", "delta_lambda", "response"))
    fine = 1e7 / window["wavelength_nm"][:]
    centers = 1e7 / window["detector_nm"][:]
    response = window["response"]
    starts, row, weights = (response[key][:] for key in ("colptr", "rowval", "nzval"))
    check((weights < 0).any(), "Prepared GOSAT ILS lost its signed sidelobes")
    row_weights = np.bincount(row, weights=weights, minlength=centers.size + 1)[1:]
    check(np.max(abs(row_weights - 1)) < 2e-13, "Prepared GOSAT ILS does not preserve a constant spectrum")
    columns = np.repeat(np.arange(fine.size), np.diff(starts))
    for index in (0, centers.size // 2, centers.size - 1):
        center = centers[index]
        upper = np.searchsorted(nodes, center)
        fraction = (center - nodes[upper - 1]) / (nodes[upper] - nodes[upper - 1])
        selected = row == index + 1
        local = fine[columns[selected]]
        rel = local - center
        check(abs(rel[0] - 20) < 0.00501 and abs(rel[-1] + 20) < 0.00501,
              "ACOS kernel support differs from ±20 cm⁻¹")
        # Calculate the standard trapezoid normalization independently in the
        # original wavenumber coordinate, preserving the negative ILS lobes.
        lo = np.interp(rel, deltas[upper - 1], responses[upper - 1])
        hi = np.interp(rel, deltas[upper], responses[upper])
        expected = (1 - fraction) * lo + fraction * hi
        spacing = abs(np.diff(local))
        expected *= np.r_[spacing[0], spacing[:-1] + spacing[1:], spacing[-1]] / 2
        expected /= expected.sum()
        check(np.max(abs(expected - weights[selected])) < 1e-11,
              "Prepared GOSAT ILS weights disagree with native wavenumber quadrature")


def retrieve_records(raw, static, staged, fitted, expected_folder):
    """Check each fit of the product `fitted` (`Product`, spectra kept) against L1B, the scene and upstream L2.

    The product stores spectra in Float32; radiances, noise and residuals are compared at that precision."""
    ids = raw["SoundingHeader/sounding_id"][:]
    pairs = np.full((ids.size, 2), False)
    records, spectra = [], {}
    checked_coadd = {}
    for row in range(len(fitted)):
        sounding, frame = int(fitted["sounding_id"][row]), int(fitted["frame"][row])
        i = frame - 1
        check(sounding == int(ids[i]) and not pairs[i].any(), "Duplicate or out-of-order GOSAT sounding")
        entry = staged[f"soundings/{sounding}"]
        for p, polarization in enumerate(("P", "S")):
            window_id = f"a_band_{polarization.lower()}"
            pairs[i, p] = True
            window = entry[f"windows/{window_id}"]
            fit = fitted.fit(row, window_id)
            check(fit is not None, f"No {window_id} fit for GOSAT sounding {sounding}")
            pixels = window["acos_detector_pixel"][:]
            check(np.array_equal(pixels, np.arange(627, 556, -1)), "Unexpected ACOS detector selection")
            check(polarization == as_text(window.attrs["polarization"]), "Prepared polarization label disagrees with ACOS slot")
            coefficients = raw["SoundingHeader/wavenumber_coefficients"][i, 0, p]
            centers = np.polynomial.polynomial.polyval(pixels, coefficients)
            check(np.max(abs(1e7 / fit.pixels("detector_nm") - centers)) < 3e-12, "Wrong calibrated detector wavenumber")
            check(np.array_equal(fit.pixels("detector_pixel"), raw[RADIANCE].shape[-1] + 1 - pixels), "Wrong wavelength-ordered pixel IDs")
            # Read the full band once because h5py requires increasing fancy indices.
            measured = raw[RADIANCE][i, p][pixels - 1].astype(np.float64)
            gain = raw["SoundingHeader/gain_swir"][i, p].decode().strip()
            field = {"H": "highgain", "M": "medgain"}[gain]
            cnv = raw[f"InstrumentHeader/cnv_coef_{field}_o2"][i, p][pixels - 1].astype(np.float64)
            sigma = cnv * float(raw["SoundingSpectra/noise_o2_l1b"][i, p])
            check(np.array_equal(fit.pixels("radiance"), measured.astype(np.float32))
                  and np.array_equal(window["noise_sigma"][:], sigma)
                  and np.array_equal(fit.pixels("noise_sigma"), sigma.astype(np.float32)),
                  "Prepared/fit radiance or native nominal noise differs from L1B")
            usable = fit.pixels("mask").astype(bool)
            check(usable.all(), "Expected finite positive noise for every selected source sample")
            mode = fit.pixels("modeled").astype(np.float64)
            residual = (measured - mode) / sigma
            stored = fit.pixels("residual").astype(np.float64)
            check(np.all(abs(measured - mode - stored) <= np.finfo(np.float32).eps * (abs(mode) + abs(stored))),
                  "IMAP residual does not reproduce measured minus modeled radiance")
            if not records:
                check_ils(static, window)
            if sounding not in checked_coadd:
                checked_coadd[sounding] = check_coadd(expected_folder, raw, sounding, i, pixels)
            coefficients = dict(zip(fit.names, fit.state))
            units = as_text(window.attrs["radiance_units"])
            records.append({"sounding_id": sounding, "polarization": polarization, "detectors": len(pixels),
                            "status": fit.status, "reduced_chi2": float(fit["chi2"]),
                            "rms_sigma": float(np.sqrt(np.mean(residual**2))),
                            "oxygen_scale": coefficients[f"oxygen_{polarization.lower()}"],
                            "shift_pm": coefficients[f"shift_{polarization.lower()}"],
                            "apparent_emission": coefficients[f"{window_id}.sif"], "radiance_units": units,
                            "surface_pressure_hpa": float(window["pressure_edges_hpa"][-1]),
                            "upstream_coadd_pixels": checked_coadd[sounding]})
            spectra[(sounding, polarization)] = (centers, measured, mode, residual, sigma, pixels,
                                                  fit.pixels("detector_pixel"), units)
    check(pairs.all(), "GOSAT fixture must include both polarizations for all five soundings")
    return records, spectra, sum(checked_coadd.values())


def plot_example(folder, records, spectra):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = sorted({row["sounding_id"] for row in records})
    groups = [g for g in groups if all(r["status"] == "converged" for r in records if r["sounding_id"] == g)] or groups
    group = groups[len(groups)//2]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6), sharex="col", height_ratios=[1.5, 1])
    fig.suptitle(f"GOSAT TANSO-FTS A-band red wing · sounding {group}")
    for j, polarization in enumerate(("P", "S")):
        wn, measured, modeled, residual, *_ = spectra[(group, polarization)]
        top, bottom = axes[:, j]
        top.set_title(f"{polarization} polarization · 71 native samples")
        top.plot(wn, measured * 1e7, color="#272727", label="ACOS L1B")
        top.plot(wn, modeled * 1e7, color="#0570a3", linestyle="--", label="IMAP-DOAS")
        bottom.axhline(0, color="#696969", linewidth=0.65)
        bottom.axhspan(-1, 1, color="#d4e1e6", label="±1 ACOS nominal σ")
        bottom.plot(wn, residual, color="#0570a3")
        bottom.set_xlabel("Calibrated wavenumber (cm$^{-1}$)")
    axes[0, 0].set_ylabel("Radiance ($10^{-7}$ W cm$^{-2}$ sr$^{-1}$ (cm$^{-1}$)$^{-1}$)")
    axes[1, 0].set_ylabel("Residual / nominal σ")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"gosat_ps_fit.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("l1b", "static", "scene", "fit", "expected", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    with h5py.File(args.l1b) as raw, h5py.File(args.static) as static, h5py.File(args.scene) as staged, Product(args.fit) as fitted:
        records, spectra, coadd = retrieve_records(raw, static, staged, fitted, args.expected)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "fits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (args.output / "spectra.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("sounding_id", "polarization", "acos_detector_pixel", "imap_detector_pixel",
                         "wavenumber_cm-1", "measured", "modeled", "noise_sigma", "residual_sigma", "radiance_units"))
        for (sounding, polarization), (wn, measured, model, residual, noise, raw, mapped, units) in spectra.items():
            for values in zip(raw, mapped, wn, measured, model, noise, residual):
                writer.writerow((sounding, polarization, *values, units))
    sounding = plot_example(args.output, records, spectra)
    print(f"Verified {len(records)} P/S fits, {sum(r['detectors'] for r in records)} L1B pixels and {coadd} upstream Level 2 coadd pixels")
    print(f"Representative sounding {sounding}")


if __name__ == "__main__":
    main()
