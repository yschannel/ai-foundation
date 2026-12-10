"""Week 3: gradients and gradient checking.

Session 4 (2026-12-10): numerical_grad.
Session 5 adds the losses, their analytic gradients, and rel_error.
"""
import numpy as np


def numerical_grad(f, w, eps=1e-5):
    """Gradient of a scalar function f at w, by central differences.

    For each component i:
        grad[i] = (f(w + eps * e_i) - f(w - eps * e_i)) / (2 * eps)
    where e_i is 1 at position i and 0 elsewhere.

    Args:
        f: function taking an array of shape (d,) and returning a scalar.
        w: point to evaluate at, shape (d,). Must NOT be modified.
        eps: step size (1e-5 works well for float64).

    Returns:
        grad: array of shape (d,), dtype float64.

    A loop over the d components is fine here.
    """

    w = np.array(w, dtype=np.float64)
    grad = np.zeros_like(w)
    for i in range(len(w)):
        old = w[i]
        w[i] = old + eps
        a = f(w)
        w[i] = old - eps
        b = f(w)
        w[i] = old
        grad[i] = (a - b) / (2 * eps)
    return grad

# ---------------------------------------------------------------------------
# Session 5: losses, analytic gradients, rel_error
# Shapes: X (n, d), w (d,), y (n,)
# ---------------------------------------------------------------------------

def mse_loss(w, X, y):
    """L(w) = (1/n) * ||Xw - y||^2. Returns a scalar (float)."""
    # TODO
    return (1 / X.shape[0]) * ((X @ w - y) ** 2).sum()


def mse_grad(w, X, y):
    """Analytic gradient of mse_loss w.r.t. w (session 2 result). Returns (d,)."""
    # TODO
    return (2 / X.shape[0]) * X.T @ (X @ w - y)


def sigmoid(z):
    """Elementwise 1 / (1 + exp(-z)). Same shape as z."""
    # TODO
    return (1 / (1 + np.exp(-z)))


def logistic_loss(w, X, y, eps=1e-12):
    """Binary cross-entropy with p = sigmoid(Xw), y in {0, 1}:

        L(w) = -(1/n) * sum(y * log(p) + (1 - y) * log(1 - p))

    Clip p into [eps, 1 - eps] before taking log. Returns a scalar (float).
    """
    # TODO
    p = (sigmoid(X @ w)).clip(eps, 1 - eps)
    return - (1 / X.shape[0]) * (y * np.log(p) + (1 - y) * np.log(1 - p)).sum()


def logistic_grad(w, X, y):
    """Analytic gradient of logistic_loss w.r.t. w (session 3 result). Returns (d,)."""
    # TODO
    p = sigmoid(X @ w)
    return (1 / X.shape[0]) * X.T @ (p - y)

def rel_error(g_a, g_n, tiny=1e-12):
    """Relative error between two gradients:

        ||g_a - g_n|| / max(||g_a|| + ||g_n||, tiny)

    Returns a scalar (float).
    """
    # TODO
    return np.linalg.norm(g_a - g_n) / np.maximum(np.linalg.norm(g_a) + np.linalg.norm(g_n), tiny)
