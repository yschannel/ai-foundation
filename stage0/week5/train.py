"""Week 5: linear and logistic regression from scratch.

Reuses week 3's losses and gradients (grads.py) instead of rewriting them.
Function bodies marked TODO are yours. Shapes: X (n, d), w (d,), y (n,).

Session 1: add_bias, normal_equation.
Session 2: gradient_descent.
Session 3: predict_proba, predict, accuracy.
Session 4: grad_check.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "week3"))
from grads import (logistic_grad, logistic_loss, mse_grad, mse_loss,  # noqa: E402,F401
                   numerical_grad, rel_error, sigmoid)


# ---------------------------------------------------------------------------
# Session 1: bias trick + normal equation
# ---------------------------------------------------------------------------

def add_bias(X):
    """Append a column of ones, so that X_b @ w includes an intercept.

    X: (n, d)  ->  X_b: (n, d + 1), last column all ones.
    The last entry of w then plays the role of b.
    """
    # TODO: one line. Hint: np.hstack or np.column_stack, np.ones.
    return np.hstack((X, np.ones((X.shape[0], 1))))


def normal_equation(X, y):
    """Closed-form least squares: the w that makes mse_grad(w, X, y) = 0.

    Derive it yourself first: set (2/n) Xᵀ(Xw − y) = 0 and solve for w.
    X: (n, d) (already with bias column if you want an intercept), y: (n,).
    Returns w: (d,).

    Use np.linalg.solve, NOT np.linalg.inv (think about why).
    """
    # TODO
    A = X.T @ X
    b = X.T @ y
    return np.linalg.solve(A, b)


# ---------------------------------------------------------------------------
# Session 2: gradient descent (shared by linear and logistic regression)
# ---------------------------------------------------------------------------

def gradient_descent(loss_fn, grad_fn, w0, lr, n_steps):
    """Plain (full-batch) gradient descent.

    loss_fn(w) -> float, grad_fn(w) -> (d,). Both already have X, y baked in,
    e.g. loss_fn = lambda w: mse_loss(w, X, y).

    Args:
        w0: initial weights, shape (d,). Must NOT be modified.
        lr: learning rate.
        n_steps: number of updates.

    Returns:
        w: final weights, shape (d,).
        losses: array of shape (n_steps + 1,): losses[0] = loss_fn(w0),
                losses[k] = loss after k updates.
    """
    # TODO: copy w0, record the loss, then repeat: w = w - lr * grad.
    w = w0.copy()
    losses = []
    losses.append(loss_fn(w))
    for i in range(n_steps):
        w -= lr * grad_fn(w)
        losses.append(loss_fn(w))
    
    return w, np.array(losses)


# ---------------------------------------------------------------------------
# Session 3: logistic regression predictions
# ---------------------------------------------------------------------------

def predict_proba(w, X):
    """P(y = 1 | x; w) for every row. Returns (n,)."""
    # TODO: one line.
    return sigmoid(X @ w)


def predict(w, X, threshold=0.5):
    """Hard labels 0.0 / 1.0. Returns (n,) float array."""
    # TODO
    return (predict_proba(w, X) >= threshold).astype(float)


def accuracy(y_pred, y):
    """Fraction of correct predictions, a float in [0, 1]."""
    # TODO
    return np.mean(y_pred == y)


# ---------------------------------------------------------------------------
# Session 4: gradient check inside training
# ---------------------------------------------------------------------------

def grad_check(loss_fn, grad_fn, w):
    """Relative error between the analytic gradient and numerical_grad at w.

    Reuse week 3's numerical_grad and rel_error. Returns a float.
    """
    # TODO: one or two lines.
    return rel_error(grad_fn(w), numerical_grad(loss_fn, w))
