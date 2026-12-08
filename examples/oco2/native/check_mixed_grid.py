"""Verify the two independent native OCO SIF windows against uniform-grid controls."""

import argparse
import csv
from contextlib import ExitStack
from hashlib import sha256
import sys

import h5py
import numpy as np
try:
    import tomllib
except ImportError:
    import tomli as tomllib


WINDOWS = ("w758", "w770")
GRID_SETTINGS = ("grid_step_nm", "window_grid_step_nm")
SOURCE_FIELDS = {"mean_source", "sigma_source", "sequence_status", "initial_source"}
FINGERPRINTS = {
    "l1b_sha256", "met_sha256", "recipe_sha256", "imapdoas_source_sha256",
    "instrument_operator_source_sha256", "optimal_estimation_source_sha256",
    "atmospheric_absorption_source_sha256",
}
FIXED_INPUTS = {
    "detector_nm", "radiance", "noise_sigma", "noise_sigma_nominal", "radiance_scale_photons",
    "surface_pressure_hpa", "h2o_anchor_kg_m2", "effective_oxygen_pressure_upper_hpa",
    "spike_eof_score",
}
REQUIRED_FIT_FIELDS = {
    "detector_nm", "detector_pixel", "mask", "fit_space", "radiance", "noise_sigma",
    "radiance_scale_photons", "state", "covariance", "modeled", "residual", "prior_trace",
    "nonlinear_prior_mean", "nonlinear_prior_sigma", "nonlinear_initial",
}


def require(condition, location):
    if not condition:
        raise ValueError(location)


def equal(x, y, location):
    x, y = np.asarray(x), np.asarray(y)
    require(np.array_equal(x, y, equal_nan=x.dtype.kind == y.dtype.kind == "f"),
            f"{location} differs")


def attributes(a, b, exclude=()):
    keys = set(a.attrs) - set(exclude)
    require(keys == set(b.attrs) - set(exclude), f"{a.name}: attribute inventory differs")
    for key in sorted(keys):
        equal(a.attrs[key], b.attrs[key], f"{a.name} attribute {key}")


def non_grid_settings(config):
    return {k: v for k, v in config.items() if k not in GRID_SETTINGS}


def as_text(value):
    return value.decode() if isinstance(value, bytes) else value


def compare_settings(candidate, control, window):
    require(FINGERPRINTS <= set(candidate.attrs), "required native fingerprints are missing")
    attributes(candidate, control, ("oco_settings_toml", "sequence_checkpoint_sha256"))
    a, b = (tomllib.loads(as_text(f.attrs["oco_settings_toml"])) for f in (candidate, control))
    require(not b.get("window_grid_step_nm"), f"{window}: control must use a uniform grid")
    require(non_grid_settings(a) == non_grid_settings(b), f"{window}: non-grid OCO settings differ")
    step = a.get("window_grid_step_nm", {}).get(window, a["grid_step_nm"])
    require(step == b["grid_step_nm"],
            f"{window}: candidate uses {step:g} nm, control uses {b['grid_step_nm']:g} nm")
    return step


def floats(a, b, field, location, metrics, atol, rtol):
    require(np.array_equal(np.isfinite(a), np.isfinite(b)), f"{location}: finite mask differs")
    valid = np.isfinite(b)
    equal(a[~valid], b[~valid], f"{location} nonfinite values")
    d = np.abs(a[valid].astype(float) - b[valid].astype(float))
    row = metrics.setdefault(field, [0, 0.0, 0])
    row[0] += d.size
    row[1] = max(row[1], float(d.max(initial=0)))
    row[2] += int(np.count_nonzero(d > atol + rtol * np.abs(b[valid])))


def compare_fit(a, b, field, sources, record):
    attributes(a, b)
    require(set(a) == set(b), f"{a.name}: dataset or group inventory differs")
    for key in sorted(a):
        x, y = a[key], b[key]
        label = f"{field}/{key}".lstrip("/")
        require(isinstance(x, h5py.Group) == isinstance(y, h5py.Group),
                f"{x.name}: group/dataset type differs")
        if isinstance(x, h5py.Group):
            compare_fit(x, y, label, sources, record)
            continue
        attributes(x, y)
        require(x.shape == y.shape and x.dtype == y.dtype, f"{x.name}: dataset shape or type differs")
        u, v = np.asarray(x[()]), np.asarray(y[()])
        if key == "prior_trace":
            for name in u.dtype.names:
                if name in SOURCE_FIELDS:
                    equal(sources[0][u[name] - 1], sources[1][v[name] - 1], f"{x.name}/{name}")
                else:
                    equal(u[name], v[name], f"{x.name}/{name}")
        elif x.dtype.kind == "f" and key not in FIXED_INPUTS:
            record(u, v, label, x.name)
        else:
            equal(u, v, x.name)


def checkpoint(file, state_names):
    key = "sequence_checkpoint/toml"
    if key not in file:
        require("sequence_checkpoint_sha256" not in file.attrs, f"{file.filename}: missing checkpoint")
        return {}, [], {}
    payload = file[key][()]
    require(sha256(payload).hexdigest() == as_text(file.attrs["sequence_checkpoint_sha256"]),
            f"{file.filename}: invalid checkpoint fingerprint")
    data = tomllib.loads(payload.decode())
    data["bindings"]["oco_settings"] = non_grid_settings(data["bindings"]["oco_settings"])
    footprints = data.pop("footprints")
    values = {}
    for entry in footprints:
        states = entry["walking_states"]
        entry["walking_states"] = {k: v for k, v in states.items() if k in state_names}
        for name, state in entry["walking_states"].items():
            if state["accepted"]:
                values[entry["footprint"], name] = (state.pop("shift_sigma_pm"), state.pop("warm"))
    return data, footprints, values


def compare_window(candidate, control, window, atol, rtol):
    step = compare_settings(candidate, control, window)
    audits = [f["prior_audit"] for f in (candidate, control)]
    attributes(*audits)
    ids = audits[0]["sounding_ids"][:]
    equal(ids, audits[1]["sounding_ids"][:], "ordered sounding IDs")
    require(len(np.unique(ids)) == len(ids), "soundings contain duplicate IDs")
    require(all(len(f["soundings"]) == len(ids) for f in (candidate, control)),
            "sounding groups and ordered ID list have different lengths")
    sources = [g["sources"][:] if "sources" in g else np.array([]) for g in audits]
    recipe = tomllib.loads(as_text(candidate.attrs["recipe_toml"]))
    states = set(recipe["windows"][window]["states"])
    for other in set(WINDOWS) - {window}:
        require(states.isdisjoint(recipe["windows"][other]["states"]), "windows share retrieval states")

    metrics = {}

    def record(a, b, field, location):
        floats(np.asarray(a), np.asarray(b), field, location, metrics, atol, rtol)

    sif = f"sif_products/{window}"
    fields = REQUIRED_FIT_FIELDS | {f"{sif}/{k}" for k in ("amplitude", "sigma", "usable")}
    ready = 0
    for i, sid in enumerate(ids, 1):
        a, b = (f[f"soundings/{i}"] for f in (candidate, control))
        attributes(a, b)
        equal(a.attrs["sounding_id"], sid, f"{a.name} sounding ID")
        require({"status", "frame", "footprint"} <= set(a.attrs), f"{a.name}: sounding metadata missing")
        require((window in a) == (window in b), f"{a.name}/{window}: window readiness differs")
        if window not in a:
            continue
        for fit in (a[f"{window}/1"], b[f"{window}/1"]):
            require(all(k in fit for k in fields) and {"status", "previous_frame_prior"} <= set(fit.attrs),
                    f"{fit.name}: required fit fields missing")
        compare_fit(a[window], b[window], "", sources, record)
        ready += 1
    require(ready > 0, f"{window}: no fits to compare")

    (a, af, av), (b, bf, bv) = (checkpoint(f, states) for f in (candidate, control))
    require(a == b and af == bf and av.keys() == bv.keys(), f"{window}: checkpoint decisions differ")
    for key, (sigma, warm) in av.items():
        control_sigma, control_warm = bv[key]
        require(warm.keys() == control_warm.keys(), f"{window}: checkpoint states differ for {key}")
        record(sigma, control_sigma, "checkpoint/shift_sigma_pm", str(key))
        for name in sorted(warm):
            record(warm[name], control_warm[name], f"checkpoint/warm/{name}", str(key))

    return [(window, 1000 * step, len(ids), ready, field, count, f"{maximum:.9g}", failures)
            for field, (count, maximum, failures) in sorted(metrics.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixed", help="candidate retrieval HDF5")
    parser.add_argument("w758_control", help="uniform-grid HDF5 for the 758 nm window")
    parser.add_argument("w770_control", help="uniform-grid HDF5 for the 770 nm window")
    parser.add_argument("--atol", type=float, default=1e-10, help="absolute tolerance (default 1e-10)")
    parser.add_argument("--rtol", type=float, default=1e-8, help="relative tolerance (default 1e-8)")
    args = parser.parse_args()
    if not all(np.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("tolerances must be finite and nonnegative")
    try:
        with ExitStack() as stack:
            mixed = stack.enter_context(h5py.File(args.mixed))
            controls = [stack.enter_context(h5py.File(path)) for path in (args.w758_control, args.w770_control)]
            rows = [row for window, control in zip(WINDOWS, controls)
                    for row in compare_window(mixed, control, window, args.atol, args.rtol)]
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("window", "step_pm", "slots", "ready", "field", "finite_pairs", "max_abs_delta", "outside_tolerance"))
    writer.writerows(rows)
    return int(any(row[-1] for row in rows))


if __name__ == "__main__":
    sys.exit(main())
