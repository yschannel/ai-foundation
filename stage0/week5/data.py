"""Week 5: synthetic datasets (written by Claude; not part of the exercise).

All generators return float64 arrays and take a seed, so every run is reproducible.
Shapes: X (n, d), y (n,). No bias column is added here: that is add_bias's job.
"""
import numpy as np


def make_linear_data(n=100, w_true=(2.0, -3.0), b_true=4.0, noise=0.5, seed=0):
    """y = X @ w_true + b_true + Gaussian noise (std = noise).

    Returns X (n, d), y (n,), where d = len(w_true).
    """
    rng = np.random.default_rng(seed)
    w_true = np.asarray(w_true, dtype=np.float64)
    X = rng.uniform(-2.0, 2.0, size=(n, len(w_true)))
    y = X @ w_true + b_true + rng.normal(0.0, noise, size=n)
    return X, y


def make_blobs_2d(n=200, gap=2.0, seed=0):
    """Two 2-D Gaussian clouds: class 0 around (-gap/2, -gap/2), class 1 around (+gap/2, +gap/2).

    Returns X (n, 2), y (n,) with values 0.0 / 1.0 (half of each).
    """
    rng = np.random.default_rng(seed)
    half = n // 2
    c = gap / 2
    X0 = rng.normal(loc=(-c, -c), scale=1.0, size=(half, 2))
    X1 = rng.normal(loc=(c, c), scale=1.0, size=(n - half, 2))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(half), np.ones(n - half)])
    idx = rng.permutation(n)
    return X[idx], y[idx]
