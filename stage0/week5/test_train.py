import numpy as np
import pytest

from data import make_blobs_2d, make_linear_data
from train import (accuracy, add_bias, grad_check, gradient_descent,
                   logistic_grad, logistic_loss, mse_grad, mse_loss,
                   normal_equation, predict, predict_proba)


# ---------------------------------------------------------------- session 1

def test_add_bias_shape_and_ones():
    X = np.arange(6.0).reshape(3, 2)
    Xb = add_bias(X)
    assert Xb.shape == (3, 3)
    assert np.array_equal(Xb[:, :2], X)
    assert np.all(Xb[:, -1] == 1.0)


def test_normal_equation_exact_without_noise():
    X, y = make_linear_data(n=50, w_true=(2.0, -3.0), b_true=4.0, noise=0.0)
    w = normal_equation(add_bias(X), y)
    assert w.shape == (3,)
    assert np.allclose(w, [2.0, -3.0, 4.0])


def test_normal_equation_zeroes_the_gradient():
    X, y = make_linear_data(n=80, noise=0.5, seed=1)
    Xb = add_bias(X)
    w = normal_equation(Xb, y)
    assert np.allclose(mse_grad(w, Xb, y), 0.0, atol=1e-10)


def test_normal_equation_matches_lstsq():
    X, y = make_linear_data(n=80, noise=0.5, seed=2)
    Xb = add_bias(X)
    ref, *_ = np.linalg.lstsq(Xb, y, rcond=None)     # reference only
    assert np.allclose(normal_equation(Xb, y), ref)


# ---------------------------------------------------------------- session 2

def test_gd_returns_shapes_and_does_not_modify_w0():
    X, y = make_linear_data(n=30, seed=3)
    Xb = add_bias(X)
    w0 = np.zeros(3)
    w, losses = gradient_descent(lambda w: mse_loss(w, Xb, y),
                                 lambda w: mse_grad(w, Xb, y), w0, 0.1, 20)
    assert w.shape == (3,)
    assert losses.shape == (21,)
    assert np.all(w0 == 0.0)
    assert np.isclose(losses[0], mse_loss(w0, Xb, y))
    assert np.isclose(losses[-1], mse_loss(w, Xb, y))


def test_gd_one_step_by_hand():
    Xb = np.array([[1.0, 1.0], [2.0, 1.0]])
    y = np.array([1.0, 2.0])
    w0 = np.zeros(2)
    w, _ = gradient_descent(lambda w: mse_loss(w, Xb, y),
                            lambda w: mse_grad(w, Xb, y), w0, 0.1, 1)
    assert np.allclose(w, w0 - 0.1 * mse_grad(w0, Xb, y))


def test_gd_converges_to_normal_equation():
    X, y = make_linear_data(n=100, noise=0.5, seed=4)
    Xb = add_bias(X)
    w, losses = gradient_descent(lambda w: mse_loss(w, Xb, y),
                                 lambda w: mse_grad(w, Xb, y), np.zeros(3), 0.1, 2000)
    assert np.allclose(w, normal_equation(Xb, y), atol=1e-6)
    assert np.all(np.diff(losses) <= 1e-12)           # never goes up at this lr


# ---------------------------------------------------------------- session 3

def test_predict_proba_and_predict():
    X = np.array([[0.0, 0.0], [10.0, 0.0], [-10.0, 0.0]])
    w = np.array([1.0, 5.0])
    p = predict_proba(w, X)
    assert p.shape == (3,)
    assert np.isclose(p[0], 0.5)
    assert np.array_equal(predict(w, X)[1:], [1.0, 0.0])


def test_accuracy():
    assert accuracy(np.array([1.0, 0.0, 1.0, 1.0]), np.array([1.0, 0.0, 0.0, 1.0])) == 0.75


def test_logistic_regression_learns_blobs():
    X, y = make_blobs_2d(n=200, gap=3.0, seed=5)
    Xb = add_bias(X)
    w, losses = gradient_descent(lambda w: logistic_loss(w, Xb, y),
                                 lambda w: logistic_grad(w, Xb, y), np.zeros(3), 0.5, 500)
    assert losses[-1] < losses[0] * 0.5
    assert accuracy(predict(w, Xb), y) > 0.9


# ---------------------------------------------------------------- session 4

@pytest.mark.parametrize("which", ["mse", "logistic"])
def test_grad_check_small_for_correct_gradient(which):
    rng = np.random.default_rng(6)
    if which == "mse":
        X, y = make_linear_data(n=40, seed=6)
        loss, grad = mse_loss, mse_grad
    else:
        X, y = make_blobs_2d(n=40, seed=6)
        loss, grad = logistic_loss, logistic_grad
    Xb = add_bias(X)
    w = rng.normal(size=3)
    assert grad_check(lambda w: loss(w, Xb, y), lambda w: grad(w, Xb, y), w) < 1e-6


def test_grad_check_catches_a_wrong_gradient():
    X, y = make_linear_data(n=40, seed=7)
    Xb = add_bias(X)
    wrong = lambda w: 0.5 * mse_grad(w, Xb, y)          # forgot the factor 2
    w = np.ones(3)
    assert grad_check(lambda w: mse_loss(w, Xb, y), wrong, w) > 1e-2
