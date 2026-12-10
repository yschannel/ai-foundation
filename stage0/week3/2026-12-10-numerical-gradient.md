# Numerical Gradient: Checking Hand-Derived Gradients

- Date: 2026-12-10
- Time spent: 1 h (30 min concepts on the phone, 30 min code)
- Stage: Stage 0 / Week 3 / Session 4: why we need a numerical gradient, forward / backward / central differences, extending to vectors, choosing ε, implementing `numerical_grad` with tests
- Code: `grads.py` (`numerical_grad`), `test_grads.py` (6 tests, all pass)
- Key lesson: **the numerical gradient is a checker, not a training tool.** Training uses the analytic gradient (fast); the numerical one only verifies it (slow but hard to get wrong).

## 1. Why do we need it?

Sessions 2–3 derived two gradients by hand: `(2/n) X^T (Xw - y)` and `(1/n) X^T (σ(Xw) - y)`. How do we know they are right? A missing 1/n, an extra 2, a misplaced transpose or a flipped sign usually raises **no error**: shapes still match, training still runs, the loss just behaves oddly. That is the hardest kind of bug.

So we need a slow but "can't-really-be-wrong" way to compute the gradient and compare. Same idea as Week 2: the loop version checks the vectorized version.

| | analytic gradient | numerical gradient |
| --- | --- | --- |
| how | the formula you derived | nudge w, see how f changes |
| cost | one matrix product | 2d evaluations of f |
| risk | derivation / code can be wrong | almost nothing to get wrong |
| used for | training | checking |

Why not train with it? A big model has billions of parameters: billions of loss evaluations per step. Later uses: Week 5 (debug a loss that won't go down), Stage 1 (check my own backprop in micrograd), PyTorch `torch.autograd.gradcheck`.

## 2. Difference quotients (already known from calculus)

A computer cannot take the limit in `f'(x) = lim (f(x+ε) - f(x)) / ε`, so it uses a small ε. This is the slope of a secant line.

- forward: `(f(x+ε) - f(x)) / ε` — only looks to the right
- backward: `(f(x) - f(x-ε)) / ε` — only looks to the left
- **central**: `(f(x+ε) - f(x-ε)) / (2ε)` — looks both ways, much more accurate

Car analogy: speed at t = 3 s. Forward = distance from 3.0 to 3.1 s; central = distance from 2.9 to 3.1 s. If the car is speeding up, forward is too high; central averages "slower before" and "faster after".

![Forward vs central difference](figures/forward-vs-central.png)

Worked by hand:

| f, point, ε | true | backward | forward | central |
| --- | --- | --- | --- | --- |
| x², x = 3, ε = 0.1 | 6 | — | 6.1 | 6.0 (exact) |
| x³, x = 2, ε = 0.1 | 12 | 11.41 | 12.61 | 12.01 |

- Central is exact for quadratics (special case), and ~60x more accurate here for x³.
- Central = average of forward and backward: (11.41 + 12.61) / 2 = 12.01. The errors (−0.59, +0.61) nearly cancel.
- (Why exactly, via Taylor expansion: the even-order terms cancel. Not needed for now.)

## 3. From one variable to a gradient

To get `∂f/∂w_i`: move **only** `w_i` by ±ε, keep all other components fixed, feed the **whole vector** to f. Loop over i; the result has the same shape as w.

Hand example: `f(w) = w1² + 3 w1 w2` at `w = (1, 2)`, ε = 0.1
- ∂/∂w1: f(1.1, 2) = 7.81, f(0.9, 2) = 6.21 → 1.6 / 0.2 = **8**
- ∂/∂w2: f(1, 2.1) = 7.3, f(1, 1.9) = 6.7 → 0.6 / 0.2 = **3**
- analytic: `(2 w1 + 3 w2, 3 w1) = (8, 3)` ✓ (exact again, because f is quadratic)

## 4. Choosing ε

- ε too big → secant ≠ tangent (**truncation error**)
- ε too small → **rounding error**: float64 has ~16 significant digits. `1.0 + 1e-20 == 1.0` is True, so the numerator becomes 0. Even before that, `f(w+ε)` and `f(w-ε)` are nearly equal, the subtraction cancels the leading digits, and dividing by a tiny 2ε blows up what's left.
- For central differences in float64 the sweet spot is about 1e-5 to 1e-6 → default `eps=1e-5`. float32 (~7 digits) can't go this small, so gradient checks use float64.

## 5. Implementation

```python
def numerical_grad(f, w, eps=1e-5):
    w = np.array(w, dtype=np.float64)   # float64 + always a copy
    grad = np.zeros_like(w)
    for i in range(len(w)):
        old = w[i]
        w[i] = old + eps
        a = f(w)
        w[i] = old - eps
        b = f(w)
        w[i] = old                      # restore!
        grad[i] = (a - b) / (2 * eps)
    return grad
```

Tests: shape/dtype; `||w||²` → 2w; the hand example (8, 3) with `rtol=atol=1e-9`; `sum(sin w)` → cos w; w not modified; integer input `[1, 2]` → `[2., 4.]`.

Syntax learned:
- `np.zeros_like(a)` needs the reference array: zeros with a's shape **and dtype**.
- NumPy arrays have **no `append`** (that's a list). Pre-allocate, then fill by index: `grad[i] = ...`.
- `np.asarray(w, dtype=np.float64)` does **not** copy if w is already float64; `np.array(...)` always copies.
- `np.allclose(a, b, rtol, atol)` checks `|a - b| <= atol + rtol * |b|`; defaults are rtol 1e-5, atol 1e-8.

## 6. Tests passing ≠ code correct

My second version forgot `w[i] = old`, so every later component was evaluated at a shifted point. **All 5 tests still passed**:
- `||w||²` and `sin`: each partial depends only on its own component, so the shift is invisible.
- hand example: `∂f/∂w2 = 3 w1` saw `w1 = 1 - 1e-5`, giving 2.99997 (error 3e-5); the default tolerance is 1e-8 + 1e-5 × 3 ≈ 3e-5, so it just squeaked through.

Fix: a strict tolerance (`rtol=atol=1e-9`) on a function where the components interact. Verified: with the bug the test fails with exactly 2.99997; without it, it passes. A test only catches the bugs it was designed to see — the same problem tomorrow's gradient check has to deal with.

## 7. Mistakes to remember

- First draft: `np.zeros_like()` with no argument, `.append` on an array, and `f(wi ± eps)` (passing one number instead of the whole vector).
- Wrote "sum" for the central difference; it's a **difference**: `f(w₊) - f(w₋)`.
- Integer input would silently break: grad truncated, and `+= eps` on an int array does nothing.
- Forgot to restore `w[i]` (see §6).

## 8. For the Session 5 self-check (say it without notes)

- Why do we need a numerical gradient if we already derived the gradient by hand? Why not train with it?
- Why is central better than forward? (one sentence)
- Why can't ε be 1e-20? Why float64?

## Next

Session 5 (12-11): background first (why a wrong gradient is the hardest bug), then `rel_error`, check the MSE and logistic regression gradients, break a formula on purpose (drop 1/n, wrong transpose) and see if the check catches it, oral self-check, Week 3 wrap-up.
