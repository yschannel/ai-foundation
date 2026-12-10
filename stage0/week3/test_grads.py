import numpy as np

from grads import numerical_grad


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