# Gradient Check: Verifying the MSE and Logistic Regression Gradients

- Date: 2026-12-10 (late night, after midnight; same study day as Session 4)
- Time spent: 1 h
- Stage: Stage 0 / Week 3 / Session 5: relative error, implementing the losses and analytic gradients, gradient-checking them with `numerical_grad`, breaking a coefficient on purpose, oral self-check. **Week 3 done.**
- Code: `grads.py` (`mse_loss`, `mse_grad`, `sigmoid`, `logistic_loss`, `logistic_grad`, `rel_error`), `test_grads.py` (14 tests, all pass)
- Key lesson: **compare gradients by relative error, not by difference** — and the *value* of the relative error often tells you which bug you have.

## 1. Why relative error?

A gradient check asks: is my analytic gradient `g_a` close to the numerical one `g_n`?
Looking at `||g_a - g_n||` alone is meaningless without scale:

- gradients around 1000, difference 0.001 → practically identical
- gradients around 0.001, difference 0.001 → 100 % off, clearly wrong

So divide by the size of the gradients:

```
rel = ||g_a - g_n|| / max(||g_a|| + ||g_n||, tiny)
```

- The denominator uses **both** norms: we don't yet know which one is "the truth".
- `max(..., tiny)`: at a minimum of the loss both gradients are ~0, and 0/0 = nan.
- Rule of thumb (CS231n): ~1e-7 or smaller is good; above 1e-2 the gradient is almost surely wrong.
- In deep learning: this is how you verify a hand-written backward pass. PyTorch's `torch.autograd.gradcheck` does the same comparison, and also wants float64.

## 2. The value of the error hints at the bug

If the bug just scales the gradient, `g_a = k · g` and `g_n ≈ g`, then `rel = |k − 1| / (|k| + 1)`.
Predicted on paper first, then confirmed:

| bug | k | rel |
| --- | --- | --- |
| forgot 1/n (n = 10) | 10 | (n−1)/(n+1) = 9/11 ≈ 0.82 |
| forgot the 2 in MSE | 1/2 | 1/3 |
| extra factor 2 | 2 | 1/3 |
| sign flipped | −1 | exactly 1 (any negative k gives 1) |

Experiment: removed the 2 from `mse_grad` → `test_gradcheck_mse` failed with **rel = 0.33333333333583**. The printed arrays showed `g_a` was exactly half of `g_n`. The leftover ~2.5e-12 is the numerical gradient's own error.

A sign flip is the nastiest in practice: gradient descent then walks **uphill** and the loss grows.

![Relative error vs scale factor](figures/rel-error-vs-scale.png)

## 3. Implementation

```python
def mse_loss(w, X, y):
    return (1 / X.shape[0]) * ((X @ w - y) ** 2).sum()

def mse_grad(w, X, y):
    return (2 / X.shape[0]) * X.T @ (X @ w - y)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logistic_loss(w, X, y, eps=1e-12):
    p = sigmoid(X @ w).clip(eps, 1 - eps)
    return -(1 / X.shape[0]) * (y * np.log(p) + (1 - y) * np.log(1 - p)).sum()

def logistic_grad(w, X, y):
    p = sigmoid(X @ w)
    return (1 / X.shape[0]) * X.T @ (p - y)

def rel_error(g_a, g_n, tiny=1e-12):
    return np.linalg.norm(g_a - g_n) / np.maximum(
        np.linalg.norm(g_a) + np.linalg.norm(g_n), tiny)
```

Checking: `numerical_grad(lambda v: mse_loss(v, X, y), w)`.
`lambda v: ...` defines a one-argument function on the spot, with `X` and `y` fixed. `numerical_grad` receives the **function** (not a scalar); the scalar only appears when it calls `f(w)` inside.

Tests: rel_error (identical → 0; Q1 9/11 and Q2 1/3; both zero → 0, not nan), shapes, simple values (perfect fit → MSE 0; w = 0 → logistic loss = log 2), gradient check for both losses (rel < 1e-7), and a gradient missing 1/n must be caught.

## 4. Why clip p before log?

`np.log(0) = -inf`. Then:
- y = 1, p = 0 → loss = +inf
- y = 0, p = 0 → `0 * (-inf)` = **nan**, and nan poisons the whole sum

sigmoid never reaches 0 or 1 mathematically, but in float64 `1 + exp(-z)` rounds to 1 once z > ~37, so p == 1.0 and `log(1 - p)` = log 0. Same role as `EPS` in Week 2's cross-entropy.

## 5. Syntax learned (the bracket rule)

**Attributes: no brackets. Methods: `()`. Indexing: `[]`.**

| wrote | should be | error |
| --- | --- | --- |
| `X.len` | `len(X)` or `X.shape[0]` | AttributeError (no such attribute) |
| `X.shape(0)` | `X.shape[0]` | `'tuple' object is not callable` |
| `(...).sum` | `(...).sum()` | gives the method itself, not the sum |
| `.clip[eps, 1 - eps]` | `.clip(eps, 1 - eps)` | `... is not subscriptable` |

Also: `(r ** 2)` is elementwise, still `(n,)` — `||r||²` needs the sum (or `r @ r`, or `np.mean(r ** 2)` for the whole MSE). `X.T` is an attribute. `np.exp` is already elementwise, so `sigmoid` needs no loop (a loop would break on 2-D or 0-d input).

## 6. Oral self-check (Week 3)

- **Why does the gradient of the loss w.r.t. w have w's shape?** L is a scalar; the gradient holds one partial derivative `∂L/∂w_i` per component of w, so it has the same number of entries, arranged the same way. Also needed for `w -= lr * grad`.
- **Relative error is large — what to check, in what order?**
  1. Is the checker trustworthy? float64? sensible eps (not too big / too small)? `numerical_grad` tested on a known function, `w[i]` restored?
  2. Analytic side: missing coefficient (2, 1/n), flipped sign, wrong transpose, wrong derivation.
  3. Do loss and grad describe the same function (mean vs sum)?
  Use the value: 1/3 → factor 2; (n−1)/(n+1) → factor n; exactly 1 → sign.
- My first answer only named the analytic side (missing coefficient, wrong formula) and forgot that the checker itself can be wrong.

## Next

Week 4: probability and maximum likelihood (planned start 12-12). Bernoulli MLE, Gaussian MLE, and why minimizing cross-entropy = maximum likelihood — the loss we just gradient-checked.
