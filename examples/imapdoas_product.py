"""Read IMAP-DOAS columnar retrieval products (CDF-5 netCDF) in NumPy, row by row.

A product holds one variable per quantity with the `sounding` dimension first:
row `i` (0-based) is the i-th acquisition slot of the run, `sounding_id`,
`frame` and `footprint` identify it. A fit group (its windows joined by "+",
listed in the `fit_groups` attribute) stores `<group>__<field>` variables over
its declared states, windows and detector pixels; `<group>__fit_present` is 0
in a row without its fit. Labels are UInt8 codes into `flag_meanings`, 255 is
fill. The layout is described in docs/src/products.md.
"""
from pathlib import Path

import netCDF4
import numpy as np


def text_list(value):
    """A list attribute: CDF-5 stores it as one newline-separated text."""
    return value.split("\n") if isinstance(value, str) else list(value)


class Product:
    """A columnar product: its global attributes, and each variable read whole once."""

    def __init__(self, path):
        self.path = Path(path)
        self.dataset = netCDF4.Dataset(self.path)
        self.dataset.set_auto_mask(False)
        self.attrs = {key: self.dataset.getncattr(key) for key in self.dataset.ncattrs()}
        self.fit_groups = text_list(self.attrs["fit_groups"])
        self.values = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.dataset.close()

    def __contains__(self, name):
        return name in self.dataset.variables

    def __getitem__(self, name):
        """The whole variable `name` (`sounding` first); text as arrays of str."""
        if name not in self.values:
            values = self.dataset[name][:]
            self.values[name] = netCDF4.chartostring(values) if values.dtype.kind == "S" else values
        return self.values[name]

    def __len__(self):
        return len(self["sounding_id"])

    def meanings(self, name):
        """The labels of an enumeration (UInt8 codes 0, 1, … into `flag_meanings`)."""
        return self.dataset[name].flag_meanings.split()

    def label(self, name, row):
        """The meaning of the code of `name` in `row`, or None where it is fill."""
        meanings, code = self.meanings(name), int(self[name][row])
        return meanings[code] if code < len(meanings) else None

    def fit(self, row, group):
        """The fit of fit group `group` in `row`, or None where the row has none."""
        return Fit(self, row, group) if self[f"{group}__fit_present"][row] == 1 else None


class Fit:
    """The fit of one fit group in one row: `fit[field]` is the row's `<group>__<field>`."""

    def __init__(self, product, row, group):
        self.product, self.row, self.group = product, row, group

    def __contains__(self, field):
        return f"{self.group}__{field}" in self.product

    def __getitem__(self, field):
        return self.product[f"{self.group}__{field}"][self.row]

    def static(self, field):
        """A per-group variable without a `sounding` axis (state names, window IDs, …)."""
        return self.product[f"{self.group}__{field}"]

    def label(self, field):
        return self.product.label(f"{self.group}__{field}", self.row)

    @property
    def status(self):
        return self.label("status")

    @property
    def fitted(self):
        """Which declared states (`<group>__states`) this fit retrieved."""
        return self["state_fitted"] == 1

    @property
    def names(self):
        """The fitted states, in solver order."""
        return self.static("states")[self.fitted]

    @property
    def state(self):
        return self["state"][self.fitted]

    @property
    def covariance(self):
        """The full posterior covariance over the fitted states (Float32)."""
        stored = self["covariance"]
        if stored.ndim == 1:  # packed lower triangle in NumPy tril_indices order
            n = self.static("states").size
            full = np.zeros((n, n), stored.dtype)
            full[np.tril_indices(n)] = stored
            stored = full + np.tril(full, -1).T
        return stored[np.ix_(self.fitted, self.fitted)]

    @property
    def averaging_kernel(self):
        """A[i, j] = d x_hat_i / d x_j over the fitted states."""
        return self["averaging_kernel"][np.ix_(self.fitted, self.fitted)]

    @property
    def nonlinear(self):
        """Which declared nonlinear states (`<group>__nonlinear_states`) this fit retrieved."""
        return np.isin(self.static("nonlinear_states"), self.names)

    def window(self, field, window):
        """The value of per-window `field` for `window` (one of `<group>__windows`)."""
        return self[field][list(self.static("windows")).index(window)]

    def pixels(self, field):
        """Per-pixel `field` on the detectors of this fit, window after window."""
        start, count, values = self.static("window_pixel_start"), self["window_channel_count"], self[field]
        return np.concatenate([values[s:s + c] for s, c in zip(start, count)])
