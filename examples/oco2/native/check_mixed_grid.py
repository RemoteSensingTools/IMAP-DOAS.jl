"""Verify the two independent native OCO SIF windows against uniform-grid controls."""

import argparse
import csv
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
try:
    import tomllib
except ImportError:
    import tomli as tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # examples/imapdoas_product.py
from imapdoas_product import Product, text_list  # noqa: E402


WINDOWS = ("w758", "w770")
# The record of each acquisition slot, identical in matched runs.
SCENE_FIELDS = ("sounding_id", "frame", "footprint", "is_fire", "quality_flag", "status")
GRID_SETTINGS = ("grid_step_nm", "window_grid_step_nm")
# Attributes that differ between otherwise matched runs; the prior-audit labels are compared through their codes.
RUN_ATTRIBUTES = {"oco_settings_toml", "sequence_checkpoint_sha256", "sequence_checkpoint_toml", "date_created",
                  "prior_audit_sources"}
SOURCE_FIELDS = {"prior_mean_source", "prior_sigma_source", "prior_sequence_status", "prior_initial_source"}
TRACE_FIELDS = SOURCE_FIELDS | {"prior_base_mean", "prior_base_sigma", "prior_previous_frame",
                                "prior_previous_sounding_id", "prior_warm_started"}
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
# A product written with `[product] spectra = "all"` and `omit = []` holds all of these.
REQUIRED_FIT_FIELDS = {
    "detector_nm", "detector_pixel", "mask", "fit_space", "radiance", "noise_sigma",
    "radiance_scale_photons", "state", "covariance", "modeled", "residual", "prior_mean_source",
    "nonlinear_prior_mean", "nonlinear_prior_sigma", "nonlinear_initial", "sif_amplitude", "sif_sigma",
    "sif_usable", "status", "previous_frame_prior",
}


def require(condition, location):
    if not condition:
        raise ValueError(location)


def equal(x, y, location):
    x, y = np.asarray(x), np.asarray(y)
    require(np.array_equal(x, y, equal_nan=x.dtype.kind == y.dtype.kind == "f"),
            f"{location} differs")


def attributes(a, b, exclude=()):
    """Equal global attributes of two products (`Product`)."""
    keys = set(a.attrs) - set(exclude)
    require(keys == set(b.attrs) - set(exclude), f"{a.path.name}: attribute inventory differs")
    for key in sorted(keys):
        equal(a.attrs[key], b.attrs[key], f"{a.path.name} attribute {key}")


def variable_attributes(a, b, name):
    x, y = a.dataset[name], b.dataset[name]
    require(set(x.ncattrs()) == set(y.ncattrs()), f"{name}: attribute inventory differs")
    for key in x.ncattrs():
        equal(x.getncattr(key), y.getncattr(key), f"{name} attribute {key}")


def non_grid_settings(config):
    return {k: v for k, v in config.items() if k not in GRID_SETTINGS}


def as_text(value):
    return value.decode() if isinstance(value, bytes) else value


def compare_settings(candidate, control, window):
    require(FINGERPRINTS <= set(candidate.attrs), "required native fingerprints are missing")
    attributes(candidate, control, RUN_ATTRIBUTES)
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
    # A value stored in Float32 is resolved to one rounding step, whatever the requested tolerance.
    rtol = max(rtol, float(np.finfo(b.dtype).eps)) if b.dtype.kind == "f" else rtol
    row[2] += int(np.count_nonzero(d > atol + rtol * np.abs(b[valid])))


def source_labels(codes, sources):
    """Prior-audit codes (1-based into `prior_audit_sources`) as labels; other codes (fill) stay codes."""
    return np.array([sources[c - 1] if 1 <= c <= len(sources) else f"code {c}" for c in codes.ravel()])


def compare_fit(a, b, window, sources, record):
    """Compare every `<window>__*` variable of two products: exactly, or with `record` for computed floats."""
    prefix = f"{window}__"
    names = sorted(n for n in a.dataset.variables if n.startswith(prefix))
    require(names == sorted(n for n in b.dataset.variables if n.startswith(prefix)),
            f"{window}: variable inventory differs")
    require({prefix + k for k in REQUIRED_FIT_FIELDS} <= set(names), f"{window}: required fit fields missing")
    for name in names:
        variable_attributes(a, b, name)
        u, v = np.asarray(a[name]), np.asarray(b[name])
        require(u.shape == v.shape and u.dtype == v.dtype, f"{name}: variable shape or type differs")
        key = name[len(prefix):]
        if key in SOURCE_FIELDS:
            equal(source_labels(u, sources[0]), source_labels(v, sources[1]), name)
        elif u.dtype.kind == "f" and key not in FIXED_INPUTS and key not in TRACE_FIELDS:
            record(u, v, key, name)
        else:
            equal(u, v, name)


def checkpoint(product, state_names):
    if "sequence_checkpoint_toml" not in product.attrs:
        require("sequence_checkpoint_sha256" not in product.attrs, f"{product.path.name}: missing checkpoint")
        return {}, [], {}
    payload = product.attrs["sequence_checkpoint_toml"]
    require(sha256(payload.encode()).hexdigest() == product.attrs["sequence_checkpoint_sha256"],
            f"{product.path.name}: invalid checkpoint fingerprint")
    data = tomllib.loads(payload)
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
    ids = candidate["sounding_id"]
    equal(ids, control["sounding_id"], "ordered sounding IDs")
    require(len(np.unique(ids)) == len(ids), "soundings contain duplicate IDs")
    for name in SCENE_FIELDS:
        equal(candidate[name], control[name], name)
    sources = [text_list(f.attrs.get("prior_audit_sources", "")) for f in (candidate, control)]
    recipe = tomllib.loads(as_text(candidate.attrs["recipe_toml"]))
    states = set(recipe["windows"][window]["states"])
    for other in set(WINDOWS) - {window}:
        require(states.isdisjoint(recipe["windows"][other]["states"]), "windows share retrieval states")

    metrics = {}

    def record(a, b, field, location):
        floats(np.asarray(a), np.asarray(b), field, location, metrics, atol, rtol)

    require(window in candidate.fit_groups and window in control.fit_groups, f"{window}: no fit group")
    compare_fit(candidate, control, window, sources, record)
    ready = int(np.count_nonzero(candidate[f"{window}__fit_present"] == 1))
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
    parser.add_argument("mixed", help="candidate retrieval product (netCDF)")
    parser.add_argument("w758_control", help="uniform-grid product for the 758 nm window")
    parser.add_argument("w770_control", help="uniform-grid product for the 770 nm window")
    parser.add_argument("--atol", type=float, default=1e-10, help="absolute tolerance (default 1e-10)")
    parser.add_argument("--rtol", type=float, default=1e-8, help="relative tolerance (default 1e-8)")
    args = parser.parse_args()
    if not all(np.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("tolerances must be finite and nonnegative")
    try:
        with ExitStack() as stack:
            mixed = stack.enter_context(Product(args.mixed))
            controls = [stack.enter_context(Product(path)) for path in (args.w758_control, args.w770_control)]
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
