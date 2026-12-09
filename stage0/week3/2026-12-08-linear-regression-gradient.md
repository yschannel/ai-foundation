# Linear Regression: Deriving the MSE Gradient

- Date: 2026-12-08
- Time spent: 1 h 40 min
- Stage: Stage 0 / Week 3 / Session 2: MSE gradient with shapes, where `X^T` comes from, hand-checked small examples, re-derive `σ'(t)`
- Handwritten work: `derivations/2026-12-08-mse-gradient.jpg` (example 2 reproduction)
- Result: derived `∇L = (2/n) * X^T (Xw - y)` step by step with guidance; reproduced it on a new example (n = 2, d = 3) with the right gradient `[1, 1, 3]`. Mistakes: wrote L as a vector, mixed up the names L / ∂L/∂w / ∂r/∂w (see §5).
- Key lesson: **gradient entry j = (column j of X) · r**. Matrix-vector products dot *rows*, so we transpose: row j of `X^T` = column j of `X`.

## 1. Setup and shapes

`L(w) = (1/n) * ||Xw - y||^2`, with `X (n, d)`, `w (d,)`, `y (n,)`. Let the residual `r = Xw - y`, `(n,)`.

Ask of every symbol: **is it one number, n numbers, or d numbers?**

| symbol | meaning (house-price example) | shape |
| --- | --- | --- |
| `X` | data table: row = one house (sample), column = one feature | `(n, d)` |
| `y` | true prices | `(n,)` |
| `w` | one weight per feature: "price change per unit of this feature" | `(d,)` |
| `Xw` | predicted price of each house | `(n,)` |
| `r` | error of each house; `r_i > 0` = over-predicted | `(n,)` |
| `L` | average squared error: **one scalar** | `()` |

In training, **X and y are constants; w1, ..., wd are separate unknowns**. `L(w1, ..., wd)` is just a multivariable function; for `∂L/∂w2`, treat every other `wk` as a constant. (My confusion today: I read `w1, w2` as "w taking the value 1 or 2". The subscripts name *different* weights.)

## 2. Derivation (chain rule through r)

1. `∂L/∂r_i = (2/n) * r_i`, so `∂L/∂r = (2/n) * r`, shape `(n,)`.
2. `r_i = X_i1*w1 + ... + X_id*wd - y_i`, so `∂r_i/∂w_j = X_ij`. Together `∂r/∂w = X`, `(n, d)`.
3. `w_j` affects **every** `r_i`, so sum over all paths:
   `∂L/∂w_j = Σ_i (∂L/∂r_i)(∂r_i/∂w_j) = (2/n) * Σ_i X_ij * r_i`.
4. With j fixed and i varying, `X_ij` walks down **column j**: `X[:, j]`, shape `(n,)` (not `(n, 1)`; an integer index drops the axis). So the sum is `X[:, j] · r`.
5. To get all d dot products at once, we need a matrix whose **row j** is column j of X: that is `X^T`, `(d, n)`.

```
∇L = (2/n) * X^T (Xw - y)        (d, n) @ (n,) -> (d,)  same shape as w
```

Shape matching `(d,)` is a good *check*; the *reason* for the transpose is step 4-5.

![Forward and backward pass with shapes](figures/mse-forward-backward.png)

## 3. Meaning: error × feature

`∂L/∂w_j = (2/n) * Σ_i r_i * X_ij`: for each sample, multiply its error by its value of feature j, then add up.
If the samples with large feature j are over-predicted (`r > 0`), the sum is positive, so `w <- w - lr * grad` lowers `w_j`. Samples with zero error contribute nothing.

![Gradient entry j = column j of X dotted with r (example 2)](figures/xt-r-column-dot.png)

## 4. Worked examples

**Example 1** (`X = [[1, 2], [3, 1]]`, `y = [5, 4]`, `w = [1, 1]`, n = 2):
`Xw = [3, 4]`, `r = [-2, 0]`, `L = 2`, gradient `[-2, -4]` (both weights should increase; w2 more, because house 1 has the larger feature-2 value).
Brute force, without expanding the squares — use `(u^2)' = 2u * u'`:
- `L = 1/2 * [(w1 + 2w2 - 5)^2 + (3w1 + w2 - 4)^2]`
- `∂L/∂w1 = (w1 + 2w2 - 5)*1 + (3w1 + w2 - 4)*3 = -2` ✓
- `∂L/∂w2 = (w1 + 2w2 - 5)*2 + (3w1 + w2 - 4)*1 = -4` ✓
- The brackets are `r1, r2`; the coefficients are column j of X. Brute force = the matrix formula.

**Example 2, my reproduction** (`X = [[1, 0, 2], [0, 1, 1]]`, `y = [2, 1]`, `w = [1, 1, 1]`, n = 2, d = 3):
- `Xw = [3, 2]`, `r = [1, 1]`, **`L = 1/2 * (1 + 1) = 1`**
- `∇L = X^T r = [1, 1, 3]`; brute force: `r1 = w1 + 2w3 - 2`, `r2 = w2 + w3 - 1`, e.g. `∂L/∂w3 = 2*r1 + r2 = 3` ✓
- Update direction `-∇L = [-1, -1, -3]`: both samples are over-predicted, so all weights go down; feature 3 has the largest values (2 and 1) in both samples, so `w3` goes down most.

## 5. Mistakes to remember

- **L is a scalar.** I first wrote `L = [1/2, 1/2]` (forgot to sum). The loss answers one question, "how bad is the model overall", and only a scalar has a gradient shaped like `w`.
- **Name things correctly.** `X` is `∂r/∂w`, not `∂L/∂w`; `[1, 1, 3]` is `∂L/∂w`, not `L`.
- "The gradient is positive so decrease w" is the rule, not the reason; the reason is in the data (error × feature).
- Show intermediate expressions (e.g. `∂L/∂w3 = 2r1 + r2`), not only final numbers.

## 6. σ'(t)

`σ(t) = 1 / (1 + e^-t)`, `σ'(t) = e^-t / (1 + e^-t)^2 = σ(t)(1 - σ(t))`.
Let `s = σ(t) ∈ (0, 1)`: `s(1 - s)` is max at `s = 1/2`, i.e. `e^-t = 1`, **t = 0**, max value **0.25**.
Links to yesterday: at most 0.25 per sigmoid layer -> vanishing gradient.

## Next

Session 3 (12-09): logistic regression — derive the cross-entropy gradient `(1/n) * X^T (σ(Xw) - y)`; why does the `σ'` term cancel? Then 3Blue1Brown Part 3 (backprop intuition).
Optional (not done today): set `∇L = 0` to get the normal equation; `grads.py` with `mse_loss` / `mse_grad`.
