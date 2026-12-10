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