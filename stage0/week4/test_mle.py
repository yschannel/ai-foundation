import numpy as np
import pytest

from mle import bernoulli_log_likelihood, bernoulli_mle, grid_search_argmax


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
