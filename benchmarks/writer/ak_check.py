"""Independent check of the columnar averaging-kernel orientation:
A[s, i, j] = d x_hat_i / d x_j must equal I - S_hat Sa^-1 (diagonal prior,
Sa = diag(prior_sigma^2); infinite or absent prior sigma -> zero precision),
with S_hat unpacked from the NumPy tril_indices-packed covariance.
Usage: python3 -I ak_check.py PRODUCT.nc"""
import sys
import numpy as np
import netCDF4

ds = netCDF4.Dataset(sys.argv[1])
ds.set_auto_mask(False)
groups = sorted({v.split("__")[0] for v in ds.variables if v.endswith("__averaging_kernel")})
for g in groups:
    A = ds[g + "__averaging_kernel"][:]          # (sounding, i, j)
    packed = ds[g + "__covariance"][:]            # (sounding, pairs)
    psig = ds[g + "__prior_sigma"][:].astype(np.float64)   # (sounding, states)
    fitted = ds[g + "__state_fitted"][:] == 1
    accepted = ds[g + "__accepted"][:] == 1
    n = A.shape[1]
    il = np.tril_indices(n)
    worst, worst_transposed, rows = 0.0, 0.0, 0
    for s in np.nonzero(accepted)[0]:
        k = np.nonzero(fitted[s])[0]
        S = np.zeros((n, n))
        S[il] = packed[s]
        S = S + S.T - np.diag(np.diag(S))
        prec = np.where(np.isfinite(psig[s]) & (psig[s] > 0), 1.0 / psig[s] ** 2, 0.0)
        expect = np.eye(len(k)) - S[np.ix_(k, k)] * prec[k][None, :]
        got = A[s][np.ix_(k, k)].astype(np.float64)
        scale = max(1.0, np.abs(expect).max())
        worst = max(worst, np.abs(got - expect).max() / scale)
        worst_transposed = max(worst_transposed, np.abs(got.T - expect).max() / scale)
        rows += 1
    print(f"{g}: {rows} accepted rows, {n} states; max |A - (I - S Sa^-1)| = {worst:.2e}"
          f" (transposed reading: {worst_transposed:.2e})")
    print("  dims", ds[g + "__averaging_kernel"].dimensions, "comment:", getattr(ds[g + "__averaging_kernel"], "comment", ""))
