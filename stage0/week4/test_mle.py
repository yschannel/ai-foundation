import numpy as np
import pytest

from mle import (bernoulli_log_likelihood, bernoulli_mle, grid_search_argmax,
                 gaussian_log_likelihood, gaussian_mle)


def coin(k, n):
    return np.array([1] * k + [0] * (n - k))


def test_log_likelihood_matches_hand_formula():
    x = coin(7, 10)
    expected = 7 * np.log(0.7) + 3 * np.log(0.3)
    assert np.isclose(bernoulli_log_likelihood(0.7, x), expected)


def test_log_likelihood_vectorized_over_p():
    x = coin(7, 10)
    grid = np.linspace(0.1, 0.9, 9)
    ll = bernoulli_log_likelihood(grid, x)
    assert ll.shape == grid.shape
    expected = np.array([bernoulli_log_likelihood(p, x) for p in grid])
    assert np.allclose(ll, expected)


def test_log_likelihood_order_does_not_matter():
    rng = np.random.default_rng(0)
    x = coin(7, 10)
    assert np.isclose(bernoulli_log_likelihood(0.4, x),
                      bernoulli_log_likelihood(0.4, rng.permutation(x)))


@pytest.mark.parametrize("k, n", [(7, 10), (2, 3), (6, 9), (0, 5), (5, 5)])
def test_mle_is_k_over_n(k, n):
    assert np.isclose(bernoulli_mle(coin(k, n)), k / n)


def test_grid_search_argmax_simple():
    grid = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.array([1.0, 5.0, 2.0, -1.0])
    assert grid_search_argmax(values, grid) == 1.0


def test_grid_search_agrees_with_closed_form():
    rng = np.random.default_rng(42)
    x = (rng.random(200) < 0.3).astype(int)
    grid = np.linspace(0.001, 0.999, 999)
    p_grid = grid_search_argmax(bernoulli_log_likelihood(grid, x), grid)
    assert abs(p_grid - bernoulli_mle(x)) <= 0.001 + 1e-12


def test_log_survives_where_product_underflows():
    x = coin(5000, 10000)
    direct = np.prod(np.where(x == 1, 0.5, 0.5))   # 0.5 ** 10000
    assert direct == 0.0                            # underflow
    ll = bernoulli_log_likelihood(0.5, x)
    assert np.isfinite(ll)
    assert np.isclose(ll, 10000 * np.log(0.5))


# ---------------------------------------------------------------------------
# Session 3: Gaussian MLE
# ---------------------------------------------------------------------------

def gaussian_pdf(x, mu, var):
    return np.exp(-(x - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def test_gaussian_ll_matches_sum_of_log_pdf():
    x = np.array([2.1, 3.4, 2.8, 4.0, 3.1, 2.5, 3.7, 2.9])
    expected = np.log(gaussian_pdf(x, 3.0, 0.5)).sum()
    assert np.isclose(gaussian_log_likelihood(3.0, 0.5, x), expected)


def test_gaussian_ll_vectorized_over_mu():
    x = np.array([2.1, 3.4, 2.8, 4.0, 3.1, 2.5, 3.7, 2.9])
    mus = np.linspace(1.0, 5.0, 9)
    ll = gaussian_log_likelihood(mus, 0.5, x)
    assert ll.shape == mus.shape
    expected = np.array([np.log(gaussian_pdf(x, m, 0.5)).sum() for m in mus])
    assert np.allclose(ll, expected)


def test_gaussian_mle_matches_numpy_ddof0():
    rng = np.random.default_rng(1)
    x = rng.normal(loc=172.0, scale=6.0, size=500)
    mu_hat, var_hat = gaussian_mle(x)
    assert np.isclose(mu_hat, np.mean(x))
    assert np.isclose(var_hat, np.var(x, ddof=0))
    assert not np.isclose(var_hat, np.var(x, ddof=1))


def test_grid_search_over_mu_finds_sample_mean():
    rng = np.random.default_rng(2)
    x = rng.normal(loc=3.0, scale=1.0, size=200)
    grid = np.linspace(2.0, 4.0, 2001)
    mu_grid = grid_search_argmax(gaussian_log_likelihood(grid, 1.0, x), grid)
    assert abs(mu_grid - gaussian_mle(x)[0]) <= 0.001 + 1e-12


def test_mle_beats_nearby_parameters():
    rng = np.random.default_rng(3)
    x = rng.normal(loc=-1.0, scale=2.0, size=300)
    mu_hat, var_hat = gaussian_mle(x)
    best = gaussian_log_likelihood(mu_hat, var_hat, x)
    for dmu, dvar in [(0.1, 0), (-0.1, 0), (0, 0.2), (0, -0.2), (0.1, 0.2)]:
        assert gaussian_log_likelihood(mu_hat + dmu, var_hat + dvar, x) < best


def test_mle_variance_is_biased_low_by_n_minus_1_over_n():
    rng = np.random.default_rng(4)
    n, trials, true_var = 5, 20000, 4.0
    samples = rng.normal(0.0, np.sqrt(true_var), size=(trials, n))
    var_hats = np.array([gaussian_mle(row)[1] for row in samples])
    assert np.isclose(var_hats.mean(), (n - 1) / n * true_var, rtol=0.03)


# ---------------------------------------------------------------------------
# Session 4: cross-entropy = negative log-likelihood
# ---------------------------------------------------------------------------

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "week3"))
from grads import logistic_loss  # noqa: E402
from mle import logistic_nll, sigmoid  # noqa: E402


def make_logistic_data(n=50, d=3, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y = (rng.random(n) < sigmoid(X @ w)).astype(float)
    return w, X, y


def test_nll_single_sample_by_hand():
    X = np.array([[1.0, 2.0]])
    w = np.array([0.5, -0.25])          # x.w = 0, so p = 0.5
    assert np.isclose(logistic_nll(w, X, np.array([1.0])), np.log(2))
    assert np.isclose(logistic_nll(w, X, np.array([0.0])), np.log(2))


def test_nll_equals_week3_cross_entropy():
    w, X, y = make_logistic_data()
    assert np.isclose(logistic_nll(w, X, y), logistic_loss(w, X, y))


def test_nll_is_scalar_and_positive():
    w, X, y = make_logistic_data()
    out = logistic_nll(w, X, y)
    assert np.ndim(out) == 0
    assert out > 0


def test_nll_does_not_scale_with_n():
    w, X, y = make_logistic_data(n=40)
    X2, y2 = np.vstack([X] * 10), np.concatenate([y] * 10)   # same data x10
    assert np.isclose(logistic_nll(w, X, y), logistic_nll(w, X2, y2))
