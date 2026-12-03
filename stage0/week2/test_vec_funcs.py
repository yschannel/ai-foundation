"""Tests for week 2. Order in each group: shape -> values -> compare with loop.

Run in week2:
    ..\\week1\\.venv\\Scripts\\python.exe -m pytest -q
Run one group only:
    ..\\week1\\.venv\\Scripts\\python.exe -m pytest -q -k "softmax and not rows"
"""

import numpy as np
import pytest

from vec_funcs import (
    cross_entropy,
    cross_entropy_loop,
    dist_matrix,
    dist_matrix_expanded,
    dist_matrix_loop,
    softmax,
    softmax_loop,
    softmax_rows,
    softmax_rows_loop,
)

# Hand-checked reference values (from the session 1 note).
SM_123 = np.array([0.09003057, 0.24472847, 0.66524096])           # softmax([1, 2, 3])
SM_M505 = np.array([4.50940412e-05, 6.69254912e-03, 9.93262357e-01])  # softmax([-5, 0, 5])
SM_2M1H = np.array([0.78559703, 0.03911257, 0.17529039])          # softmax([2, -1, 0.5])


# ---------------------------------------------------------------------------
# 1-D softmax
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [softmax, softmax_loop])
class TestSoftmax1D:
    def test_shape_is_1d(self, fn):
        out = fn(np.array([1.0, 2.0, 3.0]))
        assert out.shape == (3,)  # (k,), NOT (1, k)

    def test_hand_example(self, fn):
        assert np.allclose(fn(np.array([1.0, 2.0, 3.0])), SM_123)
        assert np.allclose(fn(np.array([2.0, -1.0, 0.5])), SM_2M1H)

    def test_sums_to_one(self, fn):
        out = fn(np.array([0.3, -2.0, 4.0, 1.5]))
        assert np.isclose(out.sum(), 1.0)

    def test_int_input_gives_float(self, fn):
        out = fn(np.array([1, 2, 3]))
        assert out.dtype == np.float64
        assert np.allclose(out, SM_123)

    def test_equal_logits_equal_probs(self, fn):
        assert np.allclose(fn(np.zeros(4)), np.full(4, 0.25))

    def test_ln2_difference(self, fn):
        out = fn(np.array([5.0, 5.0 + np.log(2.0)]))
        assert np.allclose(out, [1 / 3, 2 / 3])

    def test_large_logits_no_overflow(self, fn):
        out = fn(np.array([1000.0, 1001.0, 1002.0]))
        assert np.isfinite(out).all()
        assert np.allclose(out, SM_123)

    def test_very_negative_logits(self, fn):
        out = fn(np.array([-1000.0, -1001.0, -1002.0]))
        assert np.isfinite(out).all()
        assert np.allclose(out, SM_123[::-1])

    def test_underflow_to_exact_zero(self, fn):
        out = fn(np.array([0.0, -1000.0]))
        assert np.isfinite(out).all()
        assert np.allclose(out, [1.0, 0.0])

    def test_shift_invariance(self, fn):
        z = np.array([0.7, -1.2, 2.5])
        assert np.allclose(fn(z), fn(z + 37.0))

    def test_input_not_modified(self, fn):
        z = np.array([1.0, 2.0, 3.0])
        z_copy = z.copy()
        fn(z)
        assert np.array_equal(z, z_copy)


def test_softmax_matches_loop_random():
    rng = np.random.default_rng(0)
    for _ in range(20):
        z = rng.normal(scale=10.0, size=7)
        assert np.allclose(softmax(z), softmax_loop(z))


# ---------------------------------------------------------------------------
# Row-wise softmax
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [softmax_rows, softmax_rows_loop])
class TestSoftmaxRows:
    def test_shape(self, fn):
        out = fn(np.zeros((4, 3)))
        assert out.shape == (4, 3)

    def test_each_row_sums_to_one(self, fn):
        x = np.array([[0.3, -2.0, 4.0], [10.0, 0.0, -10.0]])
        out = fn(x)
        assert np.allclose(out.sum(axis=1), np.ones(2))

    def test_square_rows_on_different_scales(self, fn):
        # Square on purpose: a missing keepdims will NOT raise an error here.
        # Row 1 is huge: a global max would underflow rows 0 and 2.
        x = np.array([
            [1.0, 2.0, 3.0],
            [1000.0, 1001.0, 1002.0],
            [-5.0, 0.0, 5.0],
        ])
        out = fn(x)
        assert np.isfinite(out).all()
        assert np.allclose(out[0], SM_123)
        assert np.allclose(out[1], SM_123)
        assert np.allclose(out[2], SM_M505)

    def test_rows_are_independent(self, fn):
        # Adding a different constant to each row changes nothing.
        x = np.array([[0.5, 1.5, -1.0], [2.0, 2.0, 3.0]])
        shifts = np.array([[100.0], [-50.0]])  # (2, 1)
        assert np.allclose(fn(x), fn(x + shifts))

    def test_single_row_matches_1d(self, fn):
        x = np.array([[2.0, -1.0, 0.5]])  # (1, 3)
        out = fn(x)
        assert out.shape == (1, 3)
        assert np.allclose(out[0], SM_2M1H)

    def test_input_not_modified(self, fn):
        x = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, -4.0]])
        x_copy = x.copy()
        fn(x)
        assert np.array_equal(x, x_copy)


def test_rows_match_loop_random():
    rng = np.random.default_rng(1)
    for shape in [(5, 4), (4, 4), (1, 6), (8, 2)]:
        x = rng.normal(scale=20.0, size=shape)
        assert np.allclose(softmax_rows(x), softmax_rows_loop(x))


# ---------------------------------------------------------------------------
# Cross-entropy
# ---------------------------------------------------------------------------

# Hand example from session 3:
#   p = [[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], y = [[1, 0, 0], [0, 1, 0]]
# TODO: hand-calculate the batch-average loss FIRST, then put the number here
# (about 8 significant digits). The test below is skipped until you do.
CE_HAND = 0.78032387

P_HAND = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
Y_HAND = np.array([[1, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize("fn", [cross_entropy_loop, cross_entropy])
class TestCrossEntropy:
    def test_returns_scalar(self, fn):
        out = fn(P_HAND, Y_HAND)
        assert np.ndim(out) == 0  # one number for the whole batch, not (n,)

    def test_hand_example(self, fn):
        if CE_HAND is None:
            pytest.skip("fill CE_HAND after the hand calculation")
        assert np.isclose(fn(P_HAND, Y_HAND), CE_HAND)

    def test_perfect_prediction_is_zero(self, fn):
        y = np.array([[0, 1, 0], [1, 0, 0]])
        assert np.isclose(fn(y.astype(float), y), 0.0, atol=1e-9)

    def test_uniform_prediction_is_log_k(self, fn):
        k = 4
        p = np.full((3, k), 1 / k)
        y = np.eye(k)[[0, 2, 3]]
        assert np.isclose(fn(p, y), np.log(k))

    def test_mean_not_sum(self, fn):
        # Repeating the batch must not change the average loss.
        doubled_p = np.vstack([P_HAND, P_HAND])
        doubled_y = np.vstack([Y_HAND, Y_HAND])
        assert np.isclose(fn(doubled_p, doubled_y), fn(P_HAND, Y_HAND))

    def test_zero_prob_on_wrong_class(self, fn):
        # p is 0 where y is 0. The loss only depends on the true class: ln 2.
        p = np.array([[0.5, 0.5, 0.0]])
        y = np.array([[1, 0, 0]])
        out = fn(p, y)
        assert np.isfinite(out)
        assert np.isclose(out, np.log(2.0))

    def test_zero_prob_on_true_class(self, fn):
        # p is 0 where y is 1: the loss is huge, but must stay finite.
        p = np.array([[0.0, 1.0, 0.0]])
        y = np.array([[1, 0, 0]])
        out = fn(p, y)
        assert np.isfinite(out)
        assert out > 10.0

    def test_input_not_modified(self, fn):
        p = np.array([[0.0, 0.4, 0.6], [0.2, 0.8, 0.0]])
        y = np.array([[0, 1, 0], [1, 0, 0]])
        p_copy, y_copy = p.copy(), y.copy()
        fn(p, y)
        assert np.array_equal(p, p_copy)
        assert np.array_equal(y, y_copy)


def test_cross_entropy_matches_loop_random():
    rng = np.random.default_rng(2)
    for n, k in [(5, 3), (4, 4), (1, 6), (10, 2)]:
        logits = rng.normal(scale=3.0, size=(n, k))
        p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        y = np.eye(k)[rng.integers(0, k, size=n)]
        assert np.allclose(cross_entropy(p, y), cross_entropy_loop(p, y))


# ---------------------------------------------------------------------------
# Distance matrix
# ---------------------------------------------------------------------------

# Hand-checked: points (0, 0), (3, 4), (1, 1) (session 4 note).
X_HAND = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
D_HAND = np.array([
    [0.0,          5.0,           np.sqrt(2.0)],
    [5.0,          0.0,           np.sqrt(13.0)],
    [np.sqrt(2.0), np.sqrt(13.0), 0.0],
])


@pytest.mark.parametrize("fn", [dist_matrix, dist_matrix_loop, dist_matrix_expanded])
class TestDistMatrix:
    def test_shape(self, fn):
        out = fn(np.zeros((4, 3)))
        assert out.shape == (4, 4)  # (n, n), NOT (n, n, d) or (n, d)

    def test_hand_example(self, fn):
        assert np.allclose(fn(X_HAND), D_HAND)

    def test_diagonal_zero_and_symmetric(self, fn):
        X = np.random.default_rng(3).normal(size=(6, 4))
        D = fn(X)
        assert np.allclose(np.diag(D), 0.0)
        assert np.allclose(D, D.T)

    def test_non_negative(self, fn):
        X = np.random.default_rng(4).normal(size=(6, 4))
        assert np.all(fn(X) >= 0)

    def test_single_point(self, fn):
        out = fn(np.array([[1.0, 2.0, 3.0]]))
        assert out.shape == (1, 1)
        assert np.allclose(out, 0.0)

    def test_1d_points(self, fn):
        # d = 1: distance is just |a - b|
        X = np.array([[1.0], [4.0], [-2.0]])
        expected = np.abs(X - X.T)
        assert np.allclose(fn(X), expected)

    def test_does_not_modify_input(self, fn):
        X = X_HAND.copy()
        fn(X)
        assert np.array_equal(X, X_HAND)


def test_dist_matrix_matches_loop_random():
    rng = np.random.default_rng(5)
    for n, d in [(5, 2), (7, 3), (1, 4), (10, 1)]:
        X = rng.normal(scale=3.0, size=(n, d))
        assert np.allclose(dist_matrix(X), dist_matrix_loop(X))


# ---------------------------------------------------------------------------
# Session 4b: formula B (expanded form)
# ---------------------------------------------------------------------------

def test_expanded_matches_broadcast_random():
    rng = np.random.default_rng(6)
    for n, d in [(5, 2), (7, 3), (1, 4), (10, 1), (50, 8)]:
        X = rng.normal(scale=3.0, size=(n, d))
        # atol=1e-6: formula B is NOT exact near 0. On the diagonal the three
        # terms cancel to ~1e-15 instead of 0, and sqrt(1e-15) ~ 3e-8 > the
        # default atol (1e-8). See the 12-03 note.
        assert np.allclose(dist_matrix_expanded(X), dist_matrix(X), atol=1e-6)


def test_expanded_no_nan_from_rounding():
    # Large coordinates + duplicate points: ||a||^2 + ||b||^2 - 2a.b
    # can round to a tiny negative number. sqrt of that is nan.
    rng = np.random.default_rng(7)
    base = rng.normal(loc=1e4, scale=1.0, size=(20, 5))
    X = np.vstack([base, base])          # every point appears twice
    D = dist_matrix_expanded(X)
    assert not np.any(np.isnan(D))
    assert np.all(D >= 0)
    # Coordinates ~1e4 -> squared norms ~5e8, so float64 rounding in the
    # squares is ~1e-7, and sqrt turns that into ~5e-4 for duplicate points.
    # This is the accuracy price of formula B; 1e-2 is a realistic bound.
    assert np.allclose(D, dist_matrix(X), atol=1e-2)

