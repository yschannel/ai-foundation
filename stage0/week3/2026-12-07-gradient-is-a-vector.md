# Gradient Is a Vector + The Training Loop Big Picture

- Date: 2026-12-07
- Time spent: ~1 h
- Stage: Stage 0 / Week 3 / Session 1: warm-up, Parr & Howard (up to the Jacobian), gradients of `a·w` and `w·w`, how gradients are used in training
- Result: warm-up 2/3 fully right (Q1 conclusion right, "why" missing); Q0 Jacobian right with imprecise wording; Q1/Q2 gradients written wrong at first (see §3); Q3 explained by Claude, to be re-explained in my own words at Session 5.
- Key lesson: in training, **data X, y are constants and w is the variable**, so the loss is a function `L(w): R^d -> R`, and its gradient has one entry per parameter.

## 1. Warm-up (Week 2 self-check)

1. **Shift invariance.** `exp(z_i + c) = e^c * exp(z_i)`; the factor `e^c` cancels between numerator and denominator. Subtracting the max keeps every exponent <= 0, so `exp` cannot overflow. (I only said "because it is shift invariant" — that restates the claim; the *why* is the cancellation.)
2. **Distance-matrix shapes.** A: `X[:, None, :] - Y[None, :, :]` -> `(n, m, d)`. B: `(n, 1) + (1, m) - 2 * (n, m)` -> `(n, m)`. ✓
3. **Row normalization without `keepdims`.** `X.sum(axis=1)` is `(n,)` and acts like `(1, n)`.
   - n != k: error. ✓
   - n == k: no error, `X[i, j]` is divided by the sum of **row j**. Not "column normalization" (that would divide by the column sum). Silent bug.

## 2. Reading: Parr & Howard, up to the Jacobian

Sections: Introduction (skim) -> Scalar derivative rules (skim) -> Vector calculus and partial derivatives (careful) -> Matrix calculus (stop at the Jacobian definition, before "Generalization of the Jacobian").

Vocabulary:

| word | meaning |
| --- | --- |
| calculus | 微积分; *matrix calculus* = derivatives w.r.t. vectors/matrices |
| practitioner | 从业者, someone who actually builds models |
| activation | a neuron's output, e.g. `max(0, w·x + b)` (ReLU); *activation function* = the outer function |
| partial derivative | 偏导数, vary one variable, hold the rest constant |
| with respect to (w.r.t.) | 对……(求导) |
| derivative | 导数 (also: finance derivative, derived word — not used here) |

- **Gradient**: for `f: R^n -> R`, stack all partials: `∇f = [∂f/∂x1, ..., ∂f/∂xn]`. The article writes it as a **horizontal** vector (numerator layout); in NumPy `(n,)` has no orientation, so this is only notation.
- **Jacobian (Q0)**: for `f: R^n -> R^m`, shape `(m, n)`; row i = gradient of the **scalar output component** `f_i` (not "the i-th vector"). When m = 1 there is only **one output function**, so the Jacobian is one row `(1, n)` = the gradient.

## 3. Hand derivations (`w`, `a` are `(d,)`)

My first answers were `grad = f(a_i w_i')` and `grad = 2f(ww')` — wrong form: the gradient is the *result* of differentiating f, not "f of something", and `'` is easy to confuse with transpose.

**Q1.** `f = a1*w1 + ... + ad*wd`
- `df/dwi = ai` (only the i-th term contains `wi`)
- `grad = [a1, ..., ad] = a`, shape `(d,)`

**Q2.** `f = w1^2 + ... + wd^2`
- `df/dwi = 2*wi`
- `grad = 2w`, shape `(d,)`
- d = 2 check: `f = w1^2 + w2^2`, grad = `[2w1, 2w2] = 2w` ✓

Same shape as the 1-D rules: `(ax)' = a`, `(x^2)' = 2x`.

**Q3. Why does the gradient of the loss have the same shape as `w`?**
`L: R^d -> R` (d parameters in, one scalar out). The gradient has one partial per parameter, so d entries, the same shape as `w`. Entry i = how much L changes if only `wi` moves a little. Practical reason: the update `w - lr * grad` is element-wise, so the shapes must match. (To restate in my own words at Session 5.)

## 4. How gradients are used in deep learning

```
data (X, y) -> model f(X; w) -> prediction y_hat -> loss L (one number)
      ^                                                   |
      └──── update w <- w - lr * ∇L  <──── gradient ∇L ───┘
```

1. **Data**: `X (n, d)`, one row per **sample**, columns are **features**; `y (n,)` are **labels/targets**.
2. **Model**: a function with **parameters** `w` (learned by gradients). **Hyperparameters** (learning rate, epochs) are set by hand. Linear regression: `y_hat = X @ w`, `(n, d) @ (d,) -> (n,)`.
3. **Loss**: per-sample error, then **average** -> one scalar.
   - Regression, MSE: `L = (1/n) * sum((y_hat - y)^2)`.
     Example: `X = [[1, 2], [3, 1]]`, `y = [5, 4]`, `w = [1, 1]` -> `y_hat = [3, 4]`, error `[-2, 0]`, `L = 4/2 = 2`.
   - Classification, cross-entropy (Week 2): `L = -(1/n) * sum(log p[i, y_i])`.
   - **Shift in viewpoint**: X and y are fixed; **w is the variable**, so think `L(w)`.
   - One scalar so that "better/worse" can be compared and the gradient is defined; the average keeps L independent of n.
   - Why squares / `-log`? Both come from **maximum likelihood** (Week 4).
4. **Gradient descent**: `w <- w - lr * ∇L`; step against the gradient (direction of steepest increase).
   Example: `L = ||w||^2`, `w = (3, -1)`, `lr = 0.1` -> grad `(6, -2)` -> `w = (2.4, -0.8)`, L: 10 -> 6.4.
5. **Training loop**: **epoch** = one pass over the data; **mini-batch** = a small chunk per step (SGD); **forward** = inputs -> loss.
6. **Backpropagation**: in a network, `w -> z = Xw -> activation -> ... -> L`; the gradient is the chain rule applied layer by layer, backwards. PyTorch autograd automates this.
7. **After training**: **inference** = forward only with fixed w; **train/test split**; **overfitting** = low train loss, high test loss.

| week | which part of the picture |
| --- | --- |
| 3 | steps 4 and 6: derive and check gradients |
| 4 | step 3: where the loss comes from (MLE) |
| 5-6 | step 5: the whole loop from scratch (linear + logistic regression) |

## Next

Session 2 (12-08): linear regression — derive the MSE gradient with shapes; where does `X^T` come from? Re-derive `σ'(t)`.
