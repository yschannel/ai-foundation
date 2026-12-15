# Bernoulli MLE: Log, Derive, Verify

- Date: 2026-12-15
- Time spent: 45 min
- Stage: Stage 0 / Week 4 / Session 2: why take the log, Bernoulli MLE derivation, max vs min, code (`mle.py`), the p̂ = 0 edge case
- Code: `mle.py`, `test_mle.py` (11 passed)
- Handwritten derivation: `derivations/2026-12-15-bernoulli-mle.jpg`
- Key lesson: **p̂ = k / n**, and the log is there for two reasons: products become sums (easy derivative) and tiny numbers stop underflowing.

## 1. Warm-up: checking last session's prediction

| Expression | My prediction | Result | Why |
| --- | --- | --- | --- |
| `0.5 ** 1000` | 0 | `9.33e-302` ✗ | 2⁻¹⁰⁰⁰ ≈ 10⁻³⁰¹, still above the float64 floor |
| `0.5 ** 10000` | 0 | `0.0` ✓ | 2⁻¹⁰⁰⁰⁰ ≈ 10⁻³⁰¹⁰, far below → **underflow** |
| `np.log(0.5) * 10000` | – | `-6931.47` | an ordinary number, no problem |

float64 limits (no need to memorize, just look them up):

```python
np.finfo(np.float64).tiny                # 2.2e-308, smallest normal number
np.finfo(np.float64).smallest_subnormal  # 5e-324, below this → 0
```

Quick conversion: 2⁻ᵐ ≈ 10^(−0.301·m).

If the likelihood underflows to 0 for every candidate p, we can no longer compare them. The log turns the product into a sum of ordinary negative numbers. Since log is increasing, **argmax L = argmax log L**: the log never moves p̂.

## 2. Derivation: 7 heads in 10 flips

1. `L(p) = p⁷ (1 − p)³` (dropping C(10, 7): a constant factor does not move the maximum)
2. `ℓ(p) = 7 ln p + 3 ln(1 − p)` (the base of the log doesn't matter for argmax; use ln)
3. `ℓ'(p) = 7/p − 3/(1 − p) = 0` → `7(1 − p) = 3p` → **p̂ = 0.7**
4. General: `ℓ(p) = k ln p + (n − k) ln(1 − p)` → `k(1 − p) = (n − k)p` → **p̂ = k / n**

I first wrote k/10 for step 4: generalize n too, not only k.

Without the log, step 3 needs the product rule plus the chain rule on (1 − p)³. With it, each term is differentiated on its own. That is the **derivative** reason for the log; Section 1 is the **numerical** reason.

## 3. Is the stationary point a maximum?

My first answer ("the function is monotonically increasing") mixed up two things:

- **log** is increasing → taking the log doesn't change where the maximum is.
- **ℓ(p)** is *not* monotonic. A monotonic function has no interior point with ℓ' = 0. It goes up, then down.

Two valid arguments:

1. **Ends:** ℓ → −∞ as p → 0 and as p → 1, and there is only one stationary point → it must be the peak.
2. **Second derivative:** `ℓ''(p) = −k/p² − (n − k)/(1 − p)² < 0` everywhere on (0, 1) → concave → the stationary point is the global max.

![Bernoulli log-likelihood](figures/bernoulli-log-likelihood.png)

One peak at k/n, both ends falling to −∞, an upside-down bowl. The right end drops faster: the data has 3 tails, and as p → 1 "seeing any tails" becomes nearly impossible.

### Terminology trap: convex vs concave

My Chinese textbook (同济) uses 凸 for f'' ≤ 0. **ML uses the opposite (English) convention**, and I'll use that from now on:

| ML term | f'' | Shape | Example |
| --- | --- | --- | --- |
| convex (凸) | ≥ 0 | bowl opening up | x², the NLL −ℓ(p) |
| concave (凹) | ≤ 0 | bowl upside down | ℓ(p) |

**In deep learning:** we don't maximize ℓ, we minimize the **negative log-likelihood (NLL)** as the loss (same thing, "smaller is better").

- Convex loss → one valley → gradient descent reaches the global optimum. Bernoulli NLL is convex; so is **logistic regression's NLL** (Session 4), so my Week 5 logistic regression will converge to the optimum with a sensible learning rate.
- Neural network losses are **not** convex: many valleys and saddle points, gradient descent only finds a good-enough point. Stage 1.

## 4. Code

```python
def bernoulli_log_likelihood(p, x):
    k = x.sum()
    n = len(x)
    return k * np.log(p) + (n - k) * np.log(1.0 - p)

def bernoulli_mle(x):
    return x.mean()

def grid_search_argmax(values, grid):
    return grid[np.argmax(values)]
```

- p is vectorized for free: k and n are scalars, `np.log(p)` is elementwise, so 999 candidates are scored in one call.
- Result: grid search 0.700 = closed form 0.700 ✓

Mistakes on the way:

| Mistake | Fix / lesson |
| --- | --- |
| `for i in x: k += i` (loop over samples, copied twice) | `x.sum()`; k/n is just `x.mean()` |
| `values[np.argmax(grid)]`: roles of the two arrays swapped, returned a *score* (−414) instead of a p | Step 1: find the **position** of the max in `values`. Step 2: use it to index `grid` |
| `values[np.argmax(-grid)]`: passed the simple test by coincidence | Don't patch code to fit a test; understand what the function should return |

Environment note: the week1 venv was made by `uv` and has no pip. Install with
`uv pip install --python .\.venv\Scripts\python.exe --cache-dir .uv-cache <pkg>` from `week1`.

## 5. Edge case: k = 0 → nan

```python
x = np.zeros(5)
bernoulli_log_likelihood(bernoulli_mle(x), x)   # nan, with two warnings
```

```
ℓ = 0 · log(0) + 5 · log(1)
  = 0 · (−∞)   + 0           ← "divide by zero" (log 0 = −inf), then "invalid value" (0 · −inf = nan)
  = nan
```

Mathematically `L(0) = 0⁰ · 1⁵ = 1`, so ℓ = 0 (the largest possible value), using the convention 0 · log 0 = 0. Floating point doesn't know the convention. p = 0 is also outside the function's contract (p strictly in (0, 1)).

| Level | Problem |
| --- | --- |
| Statistics | p̂ = 0, "this coin never lands heads": overfitting from too little data (like HHH last session) |
| Numerics | log(0) at the boundary breaks the computation |

**In deep learning**, a predicted probability of exactly 0 or 1 puts log(0) into the cross-entropy, one nan poisons the gradients, and training dies. Fixes:

1. Clip: `np.clip(p, eps, 1 - eps)`
2. Compute the loss from **logits** in one numerically stable formula (same idea as subtracting the max in Week 2's softmax); PyTorch's `BCEWithLogitsLoss` / `CrossEntropyLoss` do this
3. Add a prior / smoothing (statistical fix, Session 5)

I skipped writing predictions twice this session. Predict first, then run.

## Self-check

1. Give two reasons for taking the log. Why doesn't it change p̂?
2. Derive p̂ for k heads in n flips. How do you know it's a maximum (two ways)?
3. In ML, is the NLL convex or concave? Why does that matter for gradient descent?
4. Why does `bernoulli_log_likelihood(0.0, np.zeros(5))` give nan, and how do real training frameworks avoid it?
