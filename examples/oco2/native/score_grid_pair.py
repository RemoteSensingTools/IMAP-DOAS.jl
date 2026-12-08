"""Score raw OCO-2 SIF sensitivity between matched mixed and fine grid products."""

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd

from check_mixed_grid import FINGERPRINTS, WINDOWS, as_text, attributes, non_grid_settings, require, tomllib
from grid_convergence import same, sample


PAIRED_METRICS = (
    "sif_delta_sigma", "sif_delta_equiv_unpol_mw", "spectral_rms_noise", "chi2_delta",
    "shift_delta_pm", "pressure_delta_hpa", "h2o_log_scale_delta",
)


def quality_policy(configuration, window):
    settings = configuration.get("retrieval", {})
    common = settings.get("common", {})
    band = settings.get("windows", {}).get(window[1:], {})
    rules = {**common, **band}
    return (rules.get("min_continuum_radiance", 1e19), rules.get("shift_chain_chi2_max", 5.0),
            0.95 * rules.get("shift_bound_pm", 5.0))


def decisions(scene, fit, window, sources, maximum_signal, policy):
    ready = as_text(scene.attrs["status"]) == "ready" and fit is not None
    if not ready:
        return "missing", False, False, None
    status = as_text(fit.attrs["status"])
    product = fit[f"sif_products/{window}"]
    usable = bool(product["usable"][()])
    scale = fit["radiance_scale_photons"][0]
    shift = fit["state"][fit["names"].asstr()[:].tolist().index("shift" + window[1:])]
    chi2 = fit["chi2"][()]
    min_signal, max_chi2, shift_margin = policy
    screened = any(scene.attrs.get(k, 0) for k in ("is_fire", "potassium_candidate", "potassium_ambiguous"))
    gate = bool(usable and status == "converged" and not screened and min_signal <= scale <= maximum_signal
                and np.isfinite(chi2) and chi2 <= max_chi2 and abs(shift) < shift_margin)
    trace = fit["prior_trace"][:]
    sequence = (bool(fit.attrs["previous_frame_prior"]), tuple(sources[trace["sequence_status"] - 1]),
                tuple(trace["previous_sounding_id"]), tuple(trace["previous_frame"]), tuple(trace["warm_started"]))
    return status, usable, gate, sequence


def score(candidate, fine, configuration, *, oxygen_table=False):
    if oxygen_table:
        return score_oxygen_tables(candidate, fine, configuration)
    attributes(candidate, fine, ("oco_settings_toml", "sequence_checkpoint_sha256"))
    settings = [tomllib.loads(as_text(f.attrs["oco_settings_toml"])) for f in (candidate, fine)]
    require(non_grid_settings(settings[0]) == non_grid_settings(settings[1]), "non-grid OCO settings differ")
    require(not settings[1].get("window_grid_step_nm"), "fine control must use a uniform grid")
    reference_pm = 1000 * settings[1]["grid_step_nm"]
    recipe = tomllib.loads(as_text(candidate.attrs["recipe_toml"]))
    overrides = settings[0].get("window_grid_step_nm", {})
    steps = {w: 1000 * overrides.get(w, settings[0]["grid_step_nm"]) for w in WINDOWS}
    require(all(step >= reference_pm for step in steps.values()), "fine control uses a coarser window grid")
    return score_matched(candidate, fine, configuration, recipe, steps, dict.fromkeys(WINDOWS, reference_pm))


def score_oxygen_tables(candidate, reference, configuration):
    """Allow the oxygen LUT and the w770 integration step to vary in a matched experiment."""
    attributes(candidate, reference, ("oco_settings_toml", "sequence_checkpoint_sha256", "recipe_path",
                                      "recipe_sha256", "recipe_toml", "spectroscopy_O2_sha256"))
    configs, recipes, steps = [], [], []
    for product in (candidate, reference):
        require(FINGERPRINTS | {"spectroscopy_O2_sha256"} <= set(product.attrs), "missing input or software fingerprint")
        config = tomllib.loads(as_text(product.attrs["oco_settings_toml"]))
        step = config.get("window_grid_step_nm", {})
        require(set(step) <= set(WINDOWS), "unexpected window in integration grid")
        steps.append({w: 1000 * step.get(w, config["grid_step_nm"]) for w in WINDOWS})
        configs.append(non_grid_settings(config))
        recipe = tomllib.loads(as_text(product.attrs["recipe_toml"]))
        del recipe["spectroscopy"]["O2"]["file"]
        recipes.append(recipe)
    require(configs[0] == configs[1] and steps[0]["w758"] == steps[1]["w758"],
            "OCO settings differ outside the w770 grid")
    require(recipes[0] == recipes[1], "science recipes differ outside the O2 LUT")
    return score_matched(candidate, reference, configuration, recipes[0], *steps)


def score_matched(candidate, fine, configuration, recipe, steps, reference_steps):
    ids = candidate["prior_audit/sounding_ids"][:]
    same(candidate, fine, "prior_audit/sounding_ids")
    require(len(np.unique(ids)) == len(ids) and all(len(f["soundings"]) == len(ids) for f in (candidate, fine)),
            "sounding inventory does not match the unique ID list")
    sources = [f["prior_audit/sources"][:] for f in (candidate, fine)]
    with h5py.File(as_text(candidate.attrs["l1b"])) as l1b:
        maximum_signal = np.asarray(l1b["Metadata/MaxMS"][()]).flat[0]
    require(np.isfinite(maximum_signal) and maximum_signal > 0, "invalid measured L1B maximum signal")

    policies = {w: quality_policy(configuration, w) for w in WINDOWS}
    rows = []
    for slot, sid in enumerate(ids, 1):
        scenes = [f[f"soundings/{slot}"] for f in (candidate, fine)]
        a, b = (s.attrs for s in scenes)
        require(a["sounding_id"] == b["sounding_id"] == sid and all(a[k] == b[k] for k in ("frame", "footprint")),
                f"slot {slot}: sounding ID or geometry differs")
        for window in WINDOWS:
            fits = [s.get(f"{window}/1") for s in scenes]
            mixed, reference = (decisions(scene, fit, window, labels, maximum_signal, policies[window])
                                for scene, fit, labels in zip(scenes, fits, sources))
            mixed_status, mixed_usable, mixed_gate, mixed_walk = mixed
            fine_status, fine_usable, fine_gate, fine_walk = reference
            row = dict(window=window, step_pm=steps[window], fine_pm=reference_steps[window], sounding_id=int(sid),
                       frame=int(a["frame"]), footprint=int(a["footprint"]), scene_status_changed=a["status"] != b["status"],
                       mixed_status=mixed_status, fine_status=fine_status, status_changed=mixed_status != fine_status,
                       mixed_usable=mixed_usable, fine_usable=fine_usable, usable_changed=mixed_usable != fine_usable,
                       mixed_gate=mixed_gate, fine_gate=fine_gate, gate_changed=mixed_gate != fine_gate,
                       walk_changed=mixed_walk is not None and fine_walk is not None and mixed_walk != fine_walk)
            fit, ref = fits
            if fit is not None and ref is not None:
                for key in ("detector_nm", "detector_pixel", "mask", "radiance", "noise_sigma", "names",
                            "fit_space", "radiance_scale_photons", "surface_pressure_hpa"):
                    same(fit, ref, key)
            if mixed_status == fine_status == "converged" and mixed_usable and fine_usable:
                values = sample(fit, ref, window)
                ancillary = "pressure_delta_hpa" if window == "w770" else "h2o_log_scale_delta"
                values[ancillary] = values.pop("ancillary_delta")
                amplitude_delta = values["sif"] - ref[f"sif_products/{window}/amplitude"][()]
                reference_nm = recipe["windows"][window]["reference_nm"]
                photon_energy = 6.62607015e-34 * 299792458 / (reference_nm * 1e-9)
                values["sif_delta_equiv_unpol_mw"] = amplitude_delta * ref["radiance_scale_photons"][0] * 2 * photon_energy
                row.update(values)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(pairs):
    output = []
    for win, band in pairs.groupby("window"):
        base = dict(window=win, step_pm=band.step_pm.iloc[0], fine_pm=band.fine_pm.iloc[0], slots=len(band),
                    mixed_ready=(band.mixed_status != "missing").sum(), fine_ready=(band.fine_status != "missing").sum(),
                    mixed_converged=(band.mixed_status == "converged").sum(), fine_converged=(band.fine_status == "converged").sum())
        for key in ("scene_status_changed", "status_changed", "mixed_usable", "fine_usable", "usable_changed",
                    "walk_changed", "mixed_gate", "fine_gate", "gate_changed"):
            base[key] = band[key].sum()
        for cohort, group in (("converged_usable", band), ("both_gates", band[band.mixed_gate & band.fine_gate])):
            for metric in PAIRED_METRICS:
                if metric not in group:
                    continue
                values = group[metric].dropna()
                if not values.empty:
                    output.append(dict(base, cohort=cohort, metric=metric, paired=len(values),
                                       mean=values.mean(), median=values.median(), p95_abs=values.abs().quantile(0.95),
                                       max_abs=values.abs().max()))
        if not any(row["window"] == win for row in output):
            output.append(dict(base, cohort="converged_usable", paired=0))
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument("--configuration", type=Path, help="mission quality policy TOML (default production thresholds)")
    parser.add_argument("--oxygen-table", action="store_true", help="allow the O2 LUT and w770 grid to differ")
    parser.add_argument("--soundings", type=Path, help="write individual sounding pairs as TSV")
    args = parser.parse_args()
    settings = tomllib.loads(args.configuration.read_text()) if args.configuration else {}
    with h5py.File(args.mixed) as a, h5py.File(args.fine) as b:
        pairs = score(a, b, settings, oxygen_table=args.oxygen_table)
    summarize(pairs).to_csv(sys.stdout, sep="\t", index=False, float_format="%.9g")
    if args.soundings:
        pairs.to_csv(args.soundings, sep="\t", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
