# Bias Trick and the Normal Equation

- Date: 2026-12-21
- Time spent: 1 h
- Stage: Stage 0 / Week 5 / Session 1: why a bias is needed, the bias trick (`add_bias`), deriving the normal equation, invertibility of XᵀX, `solve` vs `inv`, floating-point error
- Code: `train.py` (`add_bias`, `normal_equation`), `test_train.py` (4 session-1 tests pass)
- Key lesson: **at the bottom of the MSE bowl the gradient is 0; because that gradient is *linear* in w, "gradient = 0" is a linear system we can solve in one step.**

## 1. Why a bias?

With ŷ = Xw, putting x = 0 always gives ŷ = 0: the line **must pass through the origin**. w can only change the slope, not shift the line up or down. Real data often has a base value (y = wx + b, e.g. a taxi's starting fare).

![bias vs no bias](figures/bias-vs-no-bias.png)

Forced through the origin, the best line is y ≈ 1.07x (true slope 0.5): it misses low on the left and high on the right. This is a **model limitation**, not something more data or training can fix.

## 2. The bias trick

b = b × 1, so treat b as the weight of a feature that is always 1:

- X (n, d) → X_b (n, d + 1), last column all ones; w (d,) → (d + 1,)
- One sample: [x₁, x₂, 1] · [w₁, w₂, w₃] = w₁x₁ + w₂x₂ + w₃ → **w₃ is the bias**
- The model is still ŷ = X_b w, so week 3's `mse_loss` / `mse_grad` work unchanged.
- Why 1 and not another constant c? A column of 0 adds nothing. Any c ≠ 0 works (the weight becomes b/c), but a large c makes that feature's scale (and its gradient) much bigger, which makes the learning rate hard to tune (session 4). 1 is the natural choice.

```python
np.hstack((X, np.ones((X.shape[0], 1))))
```

Pitfalls I hit:
- `np.ones((n, 1))`: the shape is **one tuple**. `np.ones(n, 1)` is wrong (the 2nd argument is dtype).
- `np.hstack((A, B))`: takes **one sequence** of arrays, not two arguments. Same for `vstack`, `concatenate`, `column_stack`.
- `np.ones(n)` has shape (n,) (1-D); stacking it with a 2-D X raises `ValueError`. It must be (n, 1).

## 3. Deriving the normal equation

Two ways to find the bottom of the bowl:
- **Walk down**: gradient descent (session 2).
- **Solve directly**: the minimum satisfies ∇L = 0 (like setting f'(w) = 2(w − 3) = 0 for f(w) = (w − 3)²).

$$\nabla L = \frac{2}{n}X^\top(Xw - y) = 0 \;\Rightarrow\; X^\top X\,w = X^\top y$$

- 2/n can be dropped: it is a nonzero constant (multiply both sides by n/2).
- Form Aw = b with A = XᵀX (d × d), b = Xᵀy (d,). **A depends only on d, not on n.**
- If XᵀX is invertible: w = (XᵀX)⁻¹Xᵀy.
- Link to week 4: MSE = MLE under Gaussian noise, so this w is also the **maximum-likelihood** solution.

**Why linear regression can be solved directly but neural networks cannot** (my first answer was off: it has nothing to do with continuous vs discrete data, and cross-entropy is a choice of loss, a separate question):
- MSE is **quadratic** in w → its gradient is **linear** in w → "gradient = 0" is a linear system.
- Neural networks contain nonlinear functions (sigmoid, ReLU): the gradient is no longer linear in w, "gradient = 0" can't be solved in closed form, and the loss is not a single bowl. So we iterate (gradient descent).
- Even logistic regression (linear model + sigmoid) has **no** normal equation (session 3).

## 4. When is XᵀX not invertible?

**XᵀX is invertible ⇔ the columns of X are linearly independent (full column rank).**

(My first answer "X = 0" is only an extreme special case, not the condition.)

Not invertible when some column is a linear combination of others, e.g.:
- redundant features: height in cm and height in m; a feature that is the sum of others
- fewer samples than features (n < d)
- a feature that is constant across all samples (proportional to the bias column)

Intuition: if two columns carry the same information, the weight can be split between them in infinitely many ways that give the same predictions → no unique w.

## 5. `solve` vs `inv`

Aw = b is just a system of linear equations. Small example:

```
2w₁ + 1w₂ = 5          A = [[2, 1], [1, 3]],  b = [5, 10]
1w₁ + 3w₂ = 10    →    w = [1, 3]
```

- `np.linalg.inv(A)`: computes A⁻¹ (the matrix "reciprocal", A⁻¹A = I), then `inv(A) @ b`. A detour.
- `np.linalg.solve(A, b)`: eliminates directly (LU decomposition = Gaussian elimination), no inverse.
- Analogy: 1/3 ≈ 0.33333333, × 6 ≈ 1.99999998 vs directly 6 ÷ 3 = 2.
- `inv` is slower (~2–3×) and adds more rounding error; when A is **nearly** singular, that error blows up. Rule: **don't form an inverse explicitly if you only need to solve.**
- `solve` is not exact either; both have floating-point error, `solve` just has less.
- "Not invertible" for matrices ≈ "a = 0" for numbers (no reciprocal).

## 6. Floating-point error

My experiment: `inv(A) @ A` gave `[[1.0, -5.55e-17], [0.0, 1.0]]`, not exactly I.

- Floats store finitely many digits; every operation can lose a little precision.
- So noise-free data gives w **very close to** (2, −3, 4), not bit-for-bit equal (my prediction ✓).
- **Never compare floats with `==`**; use `np.allclose` (or week 3's `rel_error`).

## 7. Oral self-check (my answers, refined)

1. Why add a column of 1? So the line no longer has to pass through the origin; b becomes the last entry of w and the model/loss/gradient stay ŷ = Xw.
2. Where does the normal equation come from? The loss has a minimum where the gradient is 0; for linear regression that equation is a linear system, solvable by formula. With nonlinearities it isn't, so we iterate (gradient descent).
3. Why `solve` not `inv`? `inv` takes an extra step, so it's slower and accumulates more rounding error, which gets much worse when the matrix is nearly singular.

## Next

Session 2: `gradient_descent`, compare with the normal equation, loss curve.
