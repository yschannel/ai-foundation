import numpy as np

from grads import (numerical_grad, mse_loss, mse_grad, sigmoid,
                   logistic_loss, logistic_grad, rel_error)


def test_shape_and_dtype():
    w = np.array([1.0, -2.0, 3.0])
    g = numerical_grad(lambda v: np.sum(v ** 2), w)
    assert g.shape == w.shape
    assert g.dtype == np.float64


def test_squared_norm():
    # f(w) = ||w||^2, gradient is 2w (exact for central differences)
    rng = np.random.default_rng(0)
    w = rng.normal(size=5)
    g = numerical_grad(lambda v: np.sum(v ** 2), w)
    assert np.allclose(g, 2 * w)


def test_hand_example():
    # f(w) = w1^2 + 3 w1 w2 at (1, 2): gradient (8, 3), worked out by hand on 12-10
    w = np.array([1.0, 2.0])
    g = numerical_grad(lambda v: v[0] ** 2 + 3 * v[0] * v[1], w)
    assert np.allclose(g, [8.0, 3.0], rtol=1e-9, atol=1e-9)


def test_non_quadratic():
    # f(w) = sum(sin(w)), gradient is cos(w); not exact, but very close
    rng = np.random.default_rng(1)
    w = rng.normal(size=4)
    g = numerical_grad(lambda v: np.sum(np.sin(v)), w)
    assert np.allclose(g, np.cos(w), atol=1e-8)


def test_does_not_modify_w():
    w = np.array([0.5, -1.5, 2.0])
    w_before = w.copy()
    numerical_grad(lambda v: np.sum(v ** 3), w)
    assert np.array_equal(w, w_before)


def test_int_input():
    w = np.array([1, 2])
    g = numerical_grad(lambda v: np.sum(v ** 2), w)
    assert np.allclose(g, [2.0, 4.0])
    assert np.array_equal(w, [1, 2])

# ---------------------------------------------------------------------------
# Session 5
# ---------------------------------------------------------------------------

def make_data(n=10, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y_reg = rng.normal(size=n)
    y_cls = (rng.random(n) < 0.5).astype(np.float64)
    return X, w, y_reg, y_cls


# --- rel_error ---

def test_rel_error_identical_is_zero():
    g = np.array([1.0, -2.0, 3.0])
    assert rel_error(g, g.copy()) == 0.0


def test_rel_error_q1_q2():
    # Q1: g_a = 10 g  ->  9/11 ;  Q2: g_a = g / 2  ->  1/3
    g = np.array([0.3, -1.2, 2.5])
    assert np.isclose(rel_error(10 * g, g), 9 / 11)
    assert np.isclose(rel_error(g / 2, g), 1 / 3)


def test_rel_error_both_zero_is_not_nan():
    z = np.zeros(3)
    r = rel_error(z, z)
    assert not np.isnan(r)
    assert r == 0.0


# --- shapes and simple values ---

def test_shapes():
    X, w, y_reg, y_cls = make_data()
    assert np.ndim(mse_loss(w, X, y_reg)) == 0
    assert np.ndim(logistic_loss(w, X, y_cls)) == 0
    assert mse_grad(w, X, y_reg).shape == w.shape
    assert logistic_grad(w, X, y_cls).shape == w.shape
    z = np.array([[0.0, 1.0], [-1.0, 2.0]])
    assert sigmoid(z).shape == z.shape


def test_simple_values():
    # perfect fit -> MSE 0;  w = 0 -> p = 0.5 everywhere -> loss = log 2
    X, w, _, y_cls = make_data()
    assert np.isclose(mse_loss(w, X, X @ w), 0.0)
    assert np.isclose(logistic_loss(np.zeros(3), X, y_cls), np.log(2))
    assert np.isclose(sigmoid(np.array(0.0)), 0.5)


# --- gradient check: the point of this session ---

def test_gradcheck_mse():
    X, w, y_reg, _ = make_data()
    g_a = mse_grad(w, X, y_reg)
    g_n = numerical_grad(lambda v: mse_loss(v, X, y_reg), w)
    assert rel_error(g_a, g_n) < 1e-7


def test_gradcheck_logistic():
    X, w, _, y_cls = make_data()
    g_a = logistic_grad(w, X, y_cls)
    g_n = numerical_grad(lambda v: logistic_loss(v, X, y_cls), w)
    assert rel_error(g_a, g_n) < 1e-7


def test_gradcheck_catches_missing_1_over_n():
    # a buggy gradient (forgot 1/n, n = 10) must be caught
    X, w, y_reg, _ = make_data(n=10)
    buggy = 10 * mse_grad(w, X, y_reg)
    g_n = numerical_grad(lambda v: mse_loss(v, X, y_reg), w)
    assert rel_error(buggy, g_n) > 1e-2
