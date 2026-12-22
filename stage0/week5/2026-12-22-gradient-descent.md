# Gradient Descent

- Date: 2026-12-22
- Time spent: 30 min
- Stage: Stage 0 / Week 5 / Session 2: why gradient descent, the update rule by hand, `gradient_descent`, comparison with the normal equation, the noise floor
- Code: `train.py` (`gradient_descent`), `test_train.py` (3 session-2 tests pass), `experiments.py linear`
- Key lesson: **when "gradient = 0" can't be solved by a formula, walk downhill: w ← w − lr · ∇L(w). Step length = lr × |gradient|, so steps shrink by themselves near the bottom.**

## 1. Why not always use the normal equation?

- It only works because the MSE gradient is linear in w. Logistic regression has σ(Xw) inside, so there is no general closed form; neural networks neither.
- XᵀX is d × d, and solving costs about O(d³): too expensive when d is large.

## 2. Two steps by hand

L(w) = (w − 3)², L'(w) = 2(w − 3), w₀ = 0, lr = 0.1:

| step | w | gradient | loss |
| --- | --- | --- | --- |
| 0 | 0 | −6 | 9 |
| 1 | 0.6 | −4.8 | 5.76 |
| 2 | 1.08 | −3.84 | 3.6864 |

- The minus sign flips the uphill direction: negative gradient → w increases.
- Steps get smaller (0.6, then 0.48) although lr is fixed, because the gradient shrinks.
- The distance to 3 is multiplied by 0.8 every step (3 → 2.4 → 1.92), so mathematically w never equals 3 exactly, but gets very close very fast.

## 3. Code

```python
w = w0.copy()
losses = [loss_fn(w)]
for i in range(n_steps):
    w -= lr * grad_fn(w)
    losses.append(loss_fn(w))
return w, np.array(losses)
```

- `loss_fn = lambda w: mse_loss(w, X, y)` fixes X and y, so the same function can train any model.
- `losses` has n_steps + 1 entries: the extra one is the loss before any update.

Pitfalls I hit:
- `for i in n_steps`: an int is not iterable. Use `range(n_steps)`.
- A Python list has no `.shape`; convert with `np.array(losses)`.
- `w = w0` does not copy, it gives the same array a second name. With the in-place `-=`, `w0` would change too. Hence `w0.copy()`.

## 4. Experiment

![GD vs normal equation](figures/linear-gd-vs-normal.png)

100 points, y = 2x₁ − 3x₂ + 4 + ε, ε ~ N(0, 0.5²), lr = 0.1, 200 steps.

- Both methods give w = (1.9913, −2.9849, 3.9285).
- The loss falls from 36.4 and is almost flat after about 25 steps.
- My prediction: fast then slow ✓; not reaching 0 ✓; stopping at 0.5 ✗. MSE averages **squared** errors, so the floor is about σ² = 0.25 (variance), not σ = 0.5.
- The actual floor is 0.307: this sample of 100 noise values happens to be larger than average.

Two different gaps:

| gap | cause | how to shrink it |
| --- | --- | --- |
| GD vs normal equation | not enough steps / unsuitable lr | more steps, better lr |
| normal equation vs true parameters | noise in the data | more data |

## 5. Oral self-check (my answers, refined)

1. **Why learn GD if we have the normal equation?** The normal equation is only for linear regression; models such as logistic regression need an iterative method. Also, solving a d × d system is expensive when d is large.
2. **Why do they agree, and when not?** Both look for the minimum of the same loss, and the MSE bowl has a single lowest point. They differ if lr is unsuitable or there are too few steps. Noise is *not* a reason: both use the same noisy data. (If XᵀX is not invertible there are infinitely many minima, and the normal equation can't pick one.)
3. **Why is the trained loss (0.307) lower than the loss of the true parameters (0.312)?** Training minimizes the loss on *these* 100 points, so no other w can score lower on them, not even the true one. The trained w bends slightly to fit this sample's noise. Lower training loss ≠ closer to the truth: this is the seed of **overfitting**.

## Next

Session 3: logistic regression with the same `gradient_descent`, decision boundary.
