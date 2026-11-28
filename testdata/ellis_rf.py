"""Verify the shipped Ellis integral table. Run with --write to regenerate it (NumPy/SciPy)."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import elliprf


ROWS, COLS = 32, 8
TABLE = Path(__file__).resolve().parents[1] / "shaders" / "ellis_rf.f32"


def coefficients():
    # Interpolate the regular remainder on each cell at four points along each axis.
    nodes = np.array([0.0, 0.25, 0.75, 1.0])
    a = ((np.arange(ROWS)[:, None] + nodes) / ROWS)[:, None, :, None]
    t = ((np.arange(COLS)[:, None] + nodes) / COLS)[None, :, None, :]
    r = a**2
    x, y = (r * (1 + t))**2, (r * (1 - t))**2
    values = np.zeros_like(x)
    valid = np.broadcast_to(r > 0, x.shape)
    # log(2/r) captures the singularity at r=0. The remainder there tends to zero.
    values[valid] = elliprf(x[valid], y[valid], 1) + np.log(np.broadcast_to(r, x.shape)[valid] / 2)
    basis = np.linalg.inv(np.vander(nodes, 4, increasing=True))
    return np.einsum("ij,abjk,lk->abil", basis, values, basis).astype("<f4")


def verify(table):
    rng = np.random.default_rng(512)
    a, b = rng.random((2, 100_000))
    x = np.concatenate((a, 10**(-14 * a), 0 * a, 0 * a, [1, 1])).astype("float32")
    y = np.concatenate((b, 10**(-14 * b), b, 10**(-14 * b), [0, 1])).astype("float32")
    u, v = np.sqrt(x), np.sqrt(y)
    total = u + v
    row = np.sqrt(total / 2) * ROWS
    col = abs(u - v) / total * COLS
    i, j = np.minimum(row.astype(int), ROWS - 1), np.minimum(col.astype(int), COLS - 1)
    s, t = (row - i).astype("float32"), (col - j).astype("float32")
    c = table[i, j]
    weights = np.stack((np.ones_like(t), t, t*t, t*t*t), axis=1)
    inner = np.sum(c * weights[:, None, :], axis=2)
    approx = np.log(4 / total) + (((inner[:, 3]*s + inner[:, 2])*s + inner[:, 1])*s + inner[:, 0])
    truth = elliprf(x.astype("float64"), y.astype("float64"), 1)
    np.testing.assert_allclose(approx, truth, rtol=4e-7, atol=0)
    print(f"{len(x):,} integrals, peak relative error {np.max(abs(approx / truth - 1)):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    expected = coefficients()
    if args.write:
        verify(expected)
        expected.tofile(TABLE)
    else:
        stored = np.fromfile(TABLE, dtype="<f4").reshape(expected.shape)
        np.testing.assert_allclose(stored, expected, rtol=1e-6, atol=1e-12)
        verify(stored)
