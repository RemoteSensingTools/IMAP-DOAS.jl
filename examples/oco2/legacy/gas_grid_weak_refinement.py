"""Check a weak-only refinement on the clear-land IDs from a four-window grid sweep."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from compare_ratios import check, one, write_csv, CM2_TO_M2
from gas_grid_sensitivity import fixed_inputs, tomllib


def read_weak(path):
    with h5py.File(path) as file:
        controls = fixed_inputs(file)
        frames = controls["oco_settings_toml"].pop("frames")
        steps = tomllib.loads(file.attrs["oco_settings_toml"].decode())["window_grid_step_nm"]
        records = {}
        for index, sid in enumerate(file["prior_audit/sounding_ids"][:], 1):
            scene = file[f"soundings/{index}"]
            check(int(scene.attrs["sounding_id"]) == sid and sid not in records, f"unmatched ID {sid} in {path}")
            record = {"frame": int(scene.attrs["frame"]), "footprint": int(scene.attrs["footprint"]), "status": "no_fit"}
            fit = scene.get("weak_co2_band/1")
            if fit is not None:
                record.update(status=fit.attrs["status"].decode())
                for field in ("detector_pixel", "detector_nm", "mask", "state", "covariance", "modeled", "residual"):
                    record[field] = fit[field][:]
                column = fit["columns/weak_co2_band.CO2"]
                record["column"] = CM2_TO_M2 * one(column, "vertical_column")
                record["sigma"] = CM2_TO_M2 * one(column, "vertical_column_sigma")
            records[int(sid)] = record
    return records, frames, controls, steps


def compare(selected, idp, output, baseline, control, fine, coarser):
    with selected.open(newline="") as file:
        cohort = {int(row["sounding_id"]): (int(row["frame"]), int(row["footprint"])) for row in csv.DictReader(file)}
    full, _, inputs, base_steps = read_weak(baseline)
    same, frames, same_inputs, same_steps = read_weak(control)
    finer, fine_frames, fine_inputs, fine_steps = read_weak(fine)
    check(inputs == same_inputs == fine_inputs and base_steps == same_steps, "control source or grid differs")
    check(set(frames) == set(fine_frames) == {i for i, _ in cohort.values()}, "follow-up frames differ from selection")
    check(finer.keys() == same.keys() == {sid for sid, row in full.items() if row["frame"] in frames},
          "follow-up has a different set of footprints or IDs")
    check(all(fine_steps[k] == v for k, v in base_steps.items() if k != "weak_co2_band")
          and fine_steps["weak_co2_band"] * 2 == base_steps["weak_co2_band"], "expected a weak-only grid halving")

    for sid in same:
        a, b = full[sid], same[sid]
        check(a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=True) if k != "status"
              else a[k] == b[k] for k in a), f"subset 0.125 pm control differs for {sid}")
        x = finer[sid]
        check((a["frame"], a["footprint"]) == (x["frame"], x["footprint"]), f"frame mapping differs for {sid}")
        for k in ("detector_pixel", "detector_nm", "mask"):
            check((k in x) == (k in a) and (k not in a or np.array_equal(a[k], x[k])), f"{k} differs for {sid}")

    trials = {fine_steps["weak_co2_band"]*1000: finer, base_steps["weak_co2_band"]*1000: same}
    for path in coarser:
        data, _, physics, steps = read_weak(path)
        check(physics == inputs and data.keys() == full.keys(), f"unmatched coarser run {path}")
        trials[1000*steps["weak_co2_band"]] = data
    with h5py.File(idp) as official:
        group = official["DOASCO2"]
        ids = official["SoundingGeometry/sounding_id"][:]
        dry = group["dry_air_column_apriori_idp"][:]
        archived = group["co2_column_weak_band_idp"][:]
    details, summary = [], []
    for sid, (frame, fp) in cohort.items():
        check(ids[frame-1, fp-1] == sid, f"IDP ID mismatch for {sid}")
        if not all(data[sid]["status"] == "converged" for data in trials.values()):
            continue
        scale = 1e6 / float(dry[frame-1, fp-1])
        ref = finer[sid]
        for step, data in sorted(trials.items()):
            row = data[sid]
            check(all(np.array_equal(row[k], ref[k]) for k in ("detector_pixel", "detector_nm", "mask")),
                  f"changed weak-band detector map or mask for {sid} at {step} pm")
            delta = row["column"] - ref["column"]
            details.append(dict(step_pm=step, sounding_id=sid, frame=frame, footprint=fp,
                                native_minus_idp_ppm=scale*(row["column"]-float(archived[frame-1, fp-1])),
                                delta_from_finest_ppm=scale*delta, reference_posterior_sigma_ppm=scale*ref["sigma"],
                                delta_in_finest_posterior_sigma=delta/ref["sigma"] if ref["sigma"]>0 else np.nan))
    for step, data in sorted(trials.items()):
        rows = [r for r in details if r["step_pm"] == step]
        check(rows, "no common successful weak fits")
        delta = np.array([r["delta_from_finest_ppm"] for r in rows])
        sigma_delta = np.array([r["delta_in_finest_posterior_sigma"] for r in rows])
        summary.append(dict(step_pm=step, common_pairs=len(rows), selected=len(cohort),
                            converged_selected=sum(data[s]["status"]=="converged" for s in cohort),
                            median_native_minus_idp_ppm=np.median([r["native_minus_idp_ppm"] for r in rows]),
                            median_delta_from_finest_ppm=np.median(delta), p95_abs_delta_ppm=np.quantile(abs(delta), .95),
                            max_abs_delta_ppm=max(abs(delta)), p95_abs_delta_reference_sigma=np.nanquantile(abs(sigma_delta), .95),
                            subset_records=len(same), subset_status_changes=sum(data[s]["status"]!=finer[s]["status"] for s in same)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"weak_grid_clear_land_pairs.csv", details)
    write_csv(output/"weak_grid_clear_land_summary.csv", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("selected", "idp", "output", "baseline", "control", "fine"):
        cli.add_argument(name, type=Path)
    cli.add_argument("coarser", type=Path, nargs="*")
    compare(**vars(cli.parse_args()))
