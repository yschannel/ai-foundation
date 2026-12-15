"""Week 4: maximum likelihood estimation (MLE).

Session 2: Bernoulli MLE.
Function bodies marked TODO are yours to write. Keep everything vectorized
(no Python loops over samples or over candidate p's).
"""

import numpy as np


def bernoulli_log_likelihood(p, x):
    """Log-likelihood of Bernoulli parameter(s) p given 0/1 data x.

    l(p) = k * log(p) + (n - k) * log(1 - p),  k = number of 1s, n = len(x)

    Args:
        p: float, or 1D array of candidate p's, each strictly in (0, 1).
        x: 1D array of 0/1 observations, shape (n,).

    Returns:
        float if p is a scalar, otherwise an array with the same shape as p:
        the log-likelihood for each candidate p.
    """
    # TODO: compute k and n from x, then l(p). Use np.log (natural log).
    k = x.sum()
    n = len(x)

    return k * np.log(p) + (n - k) * np.log(1.0 - p)


def bernoulli_mle(x):
    """Closed-form MLE of the Bernoulli parameter: p_hat = k / n.

    Args:
        x: 1D array of 0/1 observations, shape (n,).

    Returns:
        float p_hat.
    """
    # TODO
    return x.mean()


def grid_search_argmax(values, grid):
    """Return the grid point where `values` is largest.

    Args:
        values: 1D array, values[i] = f(grid[i]).
        grid:   1D array of candidate points, same shape as values.

    Returns:
        float, the grid point with the largest value.
    """
    # TODO: one line. Hint: np.argmax.
    return grid[np.argmax(values)]


if __name__ == "__main__":
    # Demo: plot l(p) for 7 heads in 10 flips and mark the grid-search maximum.
    # Runs only after the three functions above are implemented.
    import matplotlib.pyplot as plt
    from pathlib import Path

    x = np.array([1] * 7 + [0] * 3)
    grid = np.linspace(0.001, 0.999, 999)
    ll = bernoulli_log_likelihood(grid, x)
    p_grid = grid_search_argmax(ll, grid)
    p_hat = bernoulli_mle(x)
    print(f"grid search: {p_grid:.3f}   closed form k/n: {p_hat:.3f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(grid, ll)
    ax.axvline(p_hat, linestyle="--", color="tab:orange", label=f"k/n = {p_hat:.2f}")
    ax.set_xlabel("p")
    ax.set_ylabel("log-likelihood l(p)")
    ax.set_ylim(ll.max() - 15, ll.max() + 1)
    ax.set_title("Bernoulli log-likelihood: 7 heads in 10 flips")
    ax.legend()
    out = Path(__file__).parent / "figures" / "bernoulli-log-likelihood.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
