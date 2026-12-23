#!/usr/bin/env python3
"""Assemble a small native-input view from matching NASA OCO-3 O₂ subsets."""
import argparse
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

ID = "SoundingGeometry/sounding_id"
HEADER = tuple(f"InstrumentHeader/{k}" for k in (
    "dispersion_coef_samp", "bad_sample_list", "ils_delta_lambda", "ils_relative_response"))
OBSERVATION = ("SoundingMeasurements/radiance_o2", "InstrumentHeader/snr_coef", "Metadata/MaxMS", ID) + tuple(
    f"SoundingGeometry/sounding_{k}" for k in ("qual_flag", "solar_zenith", "zenith",
                                              "relative_velocity", "solar_relative_velocity"))
EXTRA = ("SoundingMeasurements/rad_continuum_o2",) + tuple(
    f"SoundingGeometry/sounding_{k}" for k in ("land_water_indicator", "land_fraction", "latitude", "longitude", "altitude"))
SATURATION = "InstrumentHeader/measureable_signal_max_observed"


def source_granule(file):
    history = file.attrs["history"].decode()
    return history.split("%3A", 1)[1].split(".h5.", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("header", "science", "supplement", "met", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with h5py.File(args.header) as header, h5py.File(args.science) as science, h5py.File(args.supplement) as extra, h5py.File(args.met) as met:
        ids = science[ID][:]
        if source_granule(header) != source_granule(science) or source_granule(science) != source_granule(extra):
            raise ValueError("L1B subsets reference different original granules")
        if not (np.array_equal(ids, extra[ID][:]) and np.array_equal(ids, met[ID][:])):
            raise ValueError("Science, supplementary and Met sounding IDs differ")
        if not any(np.array_equal(header[ID][0], row) for row in ids):
            raise ValueError("Calibration must include a sounding-ID row used by science")
        with h5py.File(args.output, "x") as output:
            for file, names in ((header, HEADER), (science, OBSERVATION), (extra, EXTRA)):
                for name in names:
                    original = file[name]
                    dataset = output.create_dataset(name, data=original[:])
                    for key in ("Units", "Description", "Shape", "Type", "_FillValue", "missing_value"):
                        if key in original.attrs:
                            dataset.attrs[key] = original.attrs[key]
            for file in (extra, header, science):
                if SATURATION in file:
                    output.create_dataset(SATURATION, data=file[SATURATION][:])
                    break
            output.attrs["original_granule"] = source_granule(science)
            for field in ("header", "science", "supplement", "met"):
                path = getattr(args, field)
                output.attrs[f"{field}_sha256"] = sha256(path.read_bytes()).hexdigest()
            print(f"{ids.size} exact paired ID slots in {args.output}")


if __name__ == "__main__":
    main()
